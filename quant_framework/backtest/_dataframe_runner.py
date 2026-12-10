"""Unified execution engine — single code path for backtest AND live trading.

Resolves the critical architecture problem where Python event loop and Rust
kernels use different cost models, signal logic, and risk checks.

Design principles:
  1. ONE TRUTH: Single cost model (DynamicFillSimulator) for all paths
  2. SIGNAL ≠ EXECUTION: Strategies output alpha signals, engine handles execution
  3. ALL RISK CHECKS: Every bar runs through PreTradeRiskManager (18 checks)
  4. BACKTEST = LIVE: Same _execute_bar() for both modes

Usage:
    engine = UnifiedEngine(config)
    result = engine.run(data_dict, strategy)
    # OR for live trading:
    step_result = engine.step(signal_dict, current_prices, bar_data)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .fill_simulator import CostModelFillSimulator, _compute_market_impact, exit_reference_price
from .portfolio import PortfolioTracker
from .portfolio_construction import PortfolioConstructor
from .protocols import BarData, Fill, Order, OrderSide, OrderStatus, OrderType

logger = logging.getLogger(__name__)


def _utc_timestamps(df: pd.DataFrame) -> Optional[pd.DatetimeIndex]:
    if "date" in df.columns:
        return pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return None


def _align_on_timestamps(
    data_dict: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], List[Any]]:
    """Inner-join symbols on UTC timestamps (``date`` column or DatetimeIndex).

    Returns the aligned frames (RangeIndex, original columns) and the bar
    dates.  Frames without timestamps are used row by row and must then all
    have the same length.
    """
    stamps = {sym: _utc_timestamps(df) for sym, df in data_dict.items()}
    if any(ts is None for ts in stamps.values()):
        lengths = {len(df) for df in data_dict.values()}
        if len(lengths) > 1:
            raise ValueError(
                "Multi-symbol data without a 'date' column or DatetimeIndex cannot be "
                "aligned by timestamp; the frames must have equal lengths"
            )
        return dict(data_dict), list(range(lengths.pop()))
    if len(data_dict) == 1:
        return dict(data_dict), list(next(iter(stamps.values())))

    common: Optional[pd.DatetimeIndex] = None
    for ts in stamps.values():
        common = ts.unique() if common is None else common.intersection(ts.unique())
    common = common.sort_values()
    if len(common) == 0:
        raise ValueError("No common timestamps across symbols")

    aligned = {}
    for sym, df in data_dict.items():
        ts = stamps[sym]
        keep = ~ts.duplicated(keep="last")
        frame = df.loc[keep].copy()
        frame.index = ts[keep]
        frame = frame.sort_index().reindex(common).reset_index(drop=True)
        frame.attrs = {**df.attrs, "symbol": sym}
        aligned[sym] = frame
    return aligned, list(common)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class UnifiedResult:
    """Result from UnifiedEngine.run()."""

    portfolio_values: np.ndarray
    daily_returns: np.ndarray
    cumulative_returns: np.ndarray
    dates: List[Any]
    trades: List[Dict[str, Any]]
    final_value: float
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown: float
    n_trades: int
    total_cost: float
    risk_breaches: int
    signals_generated: int
    signals_blocked: int

    # Per-bar detail arrays (optional, for analysis)
    cost_series: Optional[np.ndarray] = None
    turnover_series: Optional[np.ndarray] = None
    signal_series: Optional[np.ndarray] = None

    def summary(self) -> Dict[str, Any]:
        return {
            "final_value": self.final_value,
            "total_return_pct": self.total_return_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "n_trades": self.n_trades,
            "total_cost": self.total_cost,
            "risk_breaches": self.risk_breaches,
            "signals_generated": self.signals_generated,
            "signals_blocked": self.signals_blocked,
        }


# ---------------------------------------------------------------------------
# Unified Engine
# ---------------------------------------------------------------------------

class UnifiedEngine:
    """Single execution engine for backtest and live trading.

    Eliminates the dual-path problem by using ONE cost model, ONE risk
    framework, and ONE position sizing logic for all strategies.

    Key differences from BacktestEngine:
      - Uses DynamicFillSimulator (Almgren-Chriss) as default cost model
      - Runs PreTradeRiskManager checks on every bar (not just signal bars)
      - Position sizing is done by the engine, not the strategy
      - DrawdownCheck peak is updated every bar
      - Supports both single-symbol and multi-symbol backtests
    """

    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        risk_checks: Optional[List[Any]] = None,
        portfolio_method: Optional[str] = None,
        portfolio_rebalance_freq: str = "monthly",
        portfolio_max_weight: float = 0.40,
        portfolio_lookback: int = 60,
    ):
        self._config = config or BacktestConfig.crypto()
        self._risk_checks = risk_checks
        self._risk_breaches = 0
        self._portfolio_method = portfolio_method
        self._portfolio_rebalance_freq = portfolio_rebalance_freq
        self._portfolio_max_weight = portfolio_max_weight
        self._portfolio_lookback = portfolio_lookback

    def run(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        strategy: Any,
        initial_capital: float = 1_000_000.0,
    ) -> UnifiedResult:
        """Run a full backtest using the unified execution path.

        Args:
            data: Single DataFrame or Dict[symbol, DataFrame] with OHLCV columns.
            strategy: Any object with on_bar() or on_bar_fast() method.
            initial_capital: Starting capital.

        Returns:
            UnifiedResult with full performance metrics.
        """
        # Normalize to multi-symbol format
        if isinstance(data, pd.DataFrame):
            symbol = getattr(data, 'attrs', {}).get('symbol', 'ASSET')
            if not symbol or symbol == 'ASSET':
                symbol = 'ASSET'
            data_dict = {symbol: data}
        else:
            data_dict = data

        if not data_dict:
            raise ValueError("No data provided")

        data_dict, dates_list = _align_on_timestamps(data_dict)
        symbols = list(data_dict.keys())
        n_symbols = len(symbols)
        n_bars = len(dates_list)
        if n_bars < 2:
            raise ValueError("Insufficient data (need >= 2 bars)")

        # Initialize portfolio tracker
        portfolio = PortfolioTracker(initial_capital, n_bars, self._config)

        # Pre-extract arrays for fast access
        arrays_by_symbol = self._prepare_arrays(data_dict)

        # Initialize fill simulator
        fill_sim = CostModelFillSimulator(self._config)

        # Initialize portfolio constructor (optional)
        pc: Optional[PortfolioConstructor] = None
        if self._portfolio_method and n_symbols > 1:
            pc = PortfolioConstructor(
                method=self._portfolio_method,
                rebalance_freq=self._portfolio_rebalance_freq,
                max_weight=self._portfolio_max_weight,
                lookback_bars=self._portfolio_lookback,
            )
            # Pre-compute returns matrix for portfolio construction
            close_matrix = np.column_stack([
                arrays_by_symbol[sym]['close'] for sym in symbols
            ])
            returns_matrix = np.diff(close_matrix, axis=0) / np.maximum(close_matrix[:-1], 1e-10)
            # Pad first row with zeros
            returns_matrix = np.vstack([np.zeros((1, n_symbols)), returns_matrix])
            pc_weights = np.ones(n_symbols) / n_symbols  # Start equal weight

        # Track metrics
        burn_in = max(getattr(strategy, 'min_lookback', 1), 1)
        cost_series = np.zeros(n_bars, dtype=np.float64)
        signal_count = 0
        blocked_count = 0
        use_next_open = self._config.market_fill_mode == "next_open"

        # Pending signals for next-open execution
        pending_signals: List[Dict[str, Any]] = []

        # Build full-series BarData objects (used by portfolio.process_bar_costs)
        full_bar_data: Dict[str, BarData] = {}
        for sym in symbols:
            arrs = arrays_by_symbol[sym]
            full_bar_data[sym] = BarData(
                open=arrs.get('open', arrs['close']),
                high=arrs.get('high', arrs['close']),
                low=arrs.get('low', arrs['close']),
                close=arrs['close'],
                volume=arrs.get('volume', np.zeros(n_bars)),
                rolling_vol=arrs.get('rolling_vol', np.full(n_bars, 0.02)),
            )

        for i in range(n_bars):
            current_date = dates_list[i]
            current_prices = {}

            for sym in symbols:
                current_prices[sym] = float(arrays_by_symbol[sym]['close'][i])

            # --- Step 1: Execute pending signals (next-open mode) ---
            # Fills at the open only know the open and the previous bars.
            if use_next_open and pending_signals and i > 0:
                open_prices = {
                    sym: float(arrays_by_symbol[sym].get('open', arrays_by_symbol[sym]['close'])[i])
                    for sym in symbols
                }
                for sig in pending_signals:
                    sym = sig.get('symbol', symbols[0])
                    if sym not in arrays_by_symbol:
                        continue
                    bd = self._bar_at(arrays_by_symbol[sym], i, i - 1)
                    exec_price = bd.open  # Execute at open

                    # Risk check
                    risk_ok = self._check_risk(
                        sig, portfolio, open_prices, initial_capital
                    )
                    if not risk_ok:
                        blocked_count += 1
                        self._risk_breaches += 1
                        continue

                    # Execute fill
                    fill = self._execute_fill(
                        sig, exec_price, bd, fill_sim, portfolio,
                        bar_index=i, date=current_date,
                    )
                    if fill is not None:
                        portfolio.apply_fill(fill)
                        self._sync_strategy_state(strategy, portfolio, current_prices)
                        bar_cost = fill.commission + abs(fill.exec_price - exec_price) * fill.exec_shares
                        cost_series[i] += bar_cost

                pending_signals = []

            # --- Step 2: Mark-to-market at close prices ---
            portfolio.mark_to_market(current_prices)

            # --- Step 3: Process bar costs (funding, borrow, stops) ---
            auto_closes = portfolio.process_bar_costs(
                current_prices, i, current_date, full_bar_data
            )

            # Execute auto-close signals at their trigger level (or the open on a gap)
            for ac_sig in auto_closes:
                sym = ac_sig.get('symbol')
                if sym and sym in arrays_by_symbol:
                    bd = self._bar_at(arrays_by_symbol[sym], i, max(i - 1, 0))
                    ac_fill = self._execute_fill(
                        ac_sig, exit_reference_price(ac_sig, bd.close, self._config),
                        bd, fill_sim, portfolio, bar_index=i, date=current_date,
                        is_liquidation=(ac_sig.get('reason') == 'liquidation'),
                    )
                    if ac_fill is not None:
                        portfolio.apply_fill(ac_fill)
                        portfolio.mark_to_market(current_prices)

            # --- Step 4: Record bar ---
            portfolio.record_bar(i, current_date)

            # --- Step 5: Update risk check state (every bar, not just signal bars) ---
            self._update_risk_state(portfolio.portfolio_value)

            # --- Step 5: Skip signal generation during burn-in ---
            if i < burn_in:
                continue

            # --- Step 5b: Sync strategy state before signal generation ---
            self._sync_strategy_state(strategy, portfolio, current_prices)

            # --- Step 6: Generate signals ---
            signals = self._get_signals(
                strategy, data_dict, arrays_by_symbol, symbols,
                i, current_date, current_prices
            )

            if not signals:
                continue

            signal_count += len(signals)

            # --- Step 6b: Portfolio construction (multi-symbol only) ---
            if pc is not None and pc.should_rebalance(i, current_date):
                # Compute portfolio weights from returns up to current bar
                try:
                    pc_weights = pc.compute_weights(returns_matrix[:i+1], i)
                except Exception:
                    pass  # Keep previous weights on failure

            # --- Step 7: Process signals ---
            for sig in signals:
                action = sig.get('action', 'hold')
                if action == 'hold':
                    continue

                sym = sig.get('symbol', symbols[0])

                # Auto-size if no shares specified
                if not sig.get('shares') and action in ('buy', 'sell'):
                    weight = None
                    if pc is not None and sym in arrays_by_symbol:
                        fraction = (self._config.default_position_fraction
                                    if self._config.auto_position_sizing
                                    else self._config.position_fraction)
                        weight = float(pc_weights[symbols.index(sym)]) * fraction
                    sig = self._auto_size({**sig, 'symbol': sym}, portfolio, current_prices, weight)

                if use_next_open:
                    # Queue for next bar execution
                    pending_signals.append(sig)
                else:
                    # Execute immediately at close
                    if sym in arrays_by_symbol:
                        bd = self._bar_at(arrays_by_symbol[sym], i, i)
                        risk_ok = self._check_risk(
                            sig, portfolio, current_prices, initial_capital
                        )
                        if not risk_ok:
                            blocked_count += 1
                            self._risk_breaches += 1
                            continue

                        fill = self._execute_fill(
                            sig, bd.close, bd, fill_sim, portfolio,
                            bar_index=i, date=current_date,
                        )
                        if fill is not None:
                            portfolio.apply_fill(fill)
                            self._sync_strategy_state(strategy, portfolio, current_prices)

        # --- Build result ---
        return self._build_result(
            portfolio, n_bars, initial_capital,
            cost_series, signal_count, blocked_count,
            dates_list
        )

    # ------------------------------------------------------------------
    # Live trading interface
    # ------------------------------------------------------------------

    def step(
        self,
        signal: Dict[str, Any],
        current_prices: Dict[str, float],
        bar_data: Dict[str, BarData],
        portfolio: PortfolioTracker,
        fill_sim: CostModelFillSimulator,
        initial_capital: float = 1_000_000.0,
    ) -> Optional[Fill]:
        """Execute a single bar step — same logic as backtest.

        This is the live trading entry point. The caller (TradingRunner)
        provides market data and portfolio state; this method applies the
        same execution logic used in backtesting.

        Returns:
            Fill object if trade executed, None if blocked/skipped.
        """
        action = signal.get('action', 'hold')
        if action == 'hold':
            return None

        sym = signal.get('symbol', '')
        if not sym or sym not in bar_data:
            return None

        # Auto-size if needed
        if not signal.get('shares') and action in ('buy', 'sell'):
            signal = self._auto_size(signal, portfolio, current_prices)

        # Risk check
        if not self._check_risk(signal, portfolio, current_prices, initial_capital):
            self._risk_breaches += 1
            return None

        bd = bar_data[sym]
        exec_price = bd.open if self._config.market_fill_mode == "next_open" else bd.close

        return self._execute_fill(signal, exec_price, bd, fill_sim, portfolio)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sync_strategy_state(
        self,
        strategy: Any,
        portfolio: PortfolioTracker,
        current_prices: Dict[str, float],
    ) -> None:
        """Keep strategy's internal state in sync with portfolio tracker.

        Strategies like MA/RSI use self.positions and self.can_buy() to
        decide signals. Without syncing, the strategy thinks it has no
        position and generates duplicate buy signals.
        """
        if hasattr(strategy, 'positions'):
            strategy.positions = dict(portfolio._positions)
        if hasattr(strategy, 'cash'):
            strategy.cash = portfolio._cash
        if hasattr(strategy, 'portfolio_value'):
            strategy.portfolio_value = portfolio._portfolio_value

    def _prepare_arrays(
        self, data_dict: Dict[str, pd.DataFrame]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Extract contiguous float64 arrays from DataFrames."""
        result = {}
        for sym, df in data_dict.items():
            arrs: Dict[str, np.ndarray] = {}
            for col in ('close', 'open', 'high', 'low', 'volume'):
                if col in df.columns:
                    arrs[col] = np.ascontiguousarray(df[col].values, dtype=np.float64)

            # Pre-compute rolling volatility
            if 'close' in arrs:
                close = arrs['close']
                n = len(close)
                vol = np.full(n, 0.02, dtype=np.float64)
                if n > 2:
                    ret = np.diff(close) / np.maximum(close[:-1], 1e-10)
                    window = min(20, max(2, n - 1))
                    for j in range(window, n):
                        segment = ret[j - window:j]
                        vol[j] = float(np.std(segment, ddof=1)) if len(segment) > 1 else 0.02
                arrs['rolling_vol'] = vol

            arrs['symbol'] = sym  # type: ignore
            result[sym] = arrs
        return result

    @staticmethod
    def _bar_at(arrs: Dict[str, np.ndarray], i: int, info_index: int) -> BarData:
        """Bar ``i`` prices; volume and rolling vol as of bar ``info_index``."""
        close = arrs['close']
        volume = arrs.get('volume')
        return BarData(
            open=float(arrs.get('open', close)[i]),
            high=float(arrs.get('high', close)[i]),
            low=float(arrs.get('low', close)[i]),
            close=float(close[i]),
            volume=float(volume[info_index]) if volume is not None else 0.0,
            rolling_vol=float(arrs['rolling_vol'][info_index]),
        )

    def _get_signals(
        self,
        strategy: Any,
        data_dict: Dict[str, pd.DataFrame],
        arrays_by_symbol: Dict[str, Dict[str, np.ndarray]],
        symbols: List[str],
        i: int,
        current_date: Any,
        current_prices: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """Generate signals from strategy, trying fast path first.

        Without a fast path, a multi-symbol run calls ``on_bar`` once with a
        ``Dict[symbol, DataFrame]`` of histories (the BaseStrategy contract,
        as in BacktestEngine's DataManager mode), so cross-asset strategies
        see the whole universe.
        """
        signals: List[Dict[str, Any]] = []

        # Try multi-symbol fast path
        if len(symbols) > 1 and hasattr(strategy, 'on_bar_fast_multi'):
            result = strategy.on_bar_fast_multi(
                arrays_by_symbol, i, current_date, current_prices
            )
            if result is not None:
                return self._normalize_signals(result)

        # Try single-symbol fast path
        slow = False
        for sym in symbols:
            result = None
            if hasattr(strategy, 'on_bar_fast'):
                arrs_with_sym = dict(arrays_by_symbol[sym])
                arrs_with_sym['symbol'] = sym
                result = strategy.on_bar_fast(arrs_with_sym, i, current_date, current_prices)
            if result is None:
                slow = True
            else:
                signals.extend(self._normalize_signals(result, default_symbol=sym))

        if not slow:
            return signals
        if len(symbols) == 1:
            sym = symbols[0]
            result = strategy.on_bar(data_dict[sym].iloc[:i + 1], current_date, current_prices)
            return signals + self._normalize_signals(result, default_symbol=sym)
        history = {sym: data_dict[sym].iloc[:i + 1] for sym in symbols}
        result = strategy.on_bar(history, current_date, current_prices)
        return signals + self._normalize_signals(result)

    def _normalize_signals(
        self, raw: Union[None, Dict, List[Dict]], default_symbol: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Normalize strategy output to list of signal dicts."""
        if raw is None:
            return []
        if isinstance(raw, dict):
            raw = [raw]
        out = [s for s in raw if isinstance(s, dict) and s.get('action') not in (None, 'hold')]
        if default_symbol is not None:
            out = [s if s.get('symbol') else {**s, 'symbol': default_symbol} for s in out]
        return out

    def _auto_size(
        self,
        signal: Dict[str, Any],
        portfolio: PortfolioTracker,
        current_prices: Dict[str, float],
        weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute position size — single source of truth (engine, not strategy).

        Delegates to ``PortfolioTracker.size_signal`` (shared with
        BacktestEngine); ``weight`` overrides the configured position fraction.
        """
        sym = signal.get('symbol', '')
        action = signal.get('action', '')
        if action not in ('buy', 'sell'):
            return signal
        result = dict(signal)
        result['shares'] = portfolio.size_signal(action, sym, current_prices.get(sym, 0.0), weight)
        return result

    def _check_risk(
        self,
        signal: Dict[str, Any],
        portfolio: PortfolioTracker,
        current_prices: Dict[str, float],
        initial_capital: float,
    ) -> bool:
        """Run pre-trade risk checks. Returns True if trade allowed."""
        if not self._risk_checks:
            # If no explicit checks, use config-level basic checks
            if self._config.use_pretrade_risk:
                return self._basic_risk_check(signal, portfolio, current_prices)
            return True

        for check in self._risk_checks:
            result = check.check(
                signal,
                nav=portfolio.portfolio_value,
                positions=dict(portfolio._positions),
                current_prices=current_prices,
                cash=portfolio._cash,
            )
            if not result.passed and result.severity == "CRITICAL":
                logger.debug(f"Risk blocked: {result.rule} — {result.details}")
                return False
        return True

    def _basic_risk_check(
        self,
        signal: Dict[str, Any],
        portfolio: PortfolioTracker,
        current_prices: Dict[str, float],
    ) -> bool:
        """Basic config-level risk checks (no external risk manager)."""
        cfg = self._config
        sym = signal.get('symbol', '')
        shares = float(signal.get('shares', 0))
        price = current_prices.get(sym, 0.0)
        notional = shares * price

        # Fat finger check
        nav = portfolio.portfolio_value
        if nav > 0 and notional > nav * 0.50:
            return False

        # Leverage check
        if nav > 0:
            gross = sum(
                abs(qty * current_prices.get(s, 0))
                for s, qty in portfolio._positions.items()
            )
            if (gross + notional) / nav > cfg.risk_max_leverage:
                return False

        return True

    def _update_risk_state(self, nav: float) -> None:
        """Update stateful risk checks every bar (not just signal bars)."""
        if not self._risk_checks:
            return
        for check in self._risk_checks:
            # DrawdownCheck needs peak update
            if hasattr(check, '_peak_nav'):
                if nav > check._peak_nav:
                    check._peak_nav = nav

    def _execute_fill(
        self,
        signal: Dict[str, Any],
        exec_price: float,
        bar_data: BarData,
        fill_sim: CostModelFillSimulator,
        portfolio: PortfolioTracker,
        bar_index: int = 0,
        date: Any = None,
        is_liquidation: bool = False,
    ) -> Optional[Fill]:
        """Execute a fill using the unified cost model.

        ``date`` defaults to the wall clock (live ``step``); backtests pass the
        bar's timestamp.
        """
        sym = signal.get('symbol', '')
        action = signal.get('action', '')
        shares = float(signal.get('shares', 0))

        if shares <= 0 or exec_price <= 0:
            return None

        side = OrderSide.BUY if action == 'buy' else OrderSide.SELL

        # Check affordability
        if side == OrderSide.BUY:
            cost = exec_price * shares
            if cost > portfolio._cash * 1.05:  # 5% tolerance for rounding
                return None
        elif side == OrderSide.SELL:
            pos = portfolio._positions.get(sym, 0)
            if pos <= 0 and not self._config.allow_short:
                return None

        # Apply market impact + slippage via fill simulator
        # bar_data fields can be scalar (single bar) or array
        vol = float(bar_data.volume) if np.isscalar(bar_data.volume) else float(bar_data.volume)
        rvol = float(bar_data.rolling_vol) if np.isscalar(bar_data.rolling_vol) else float(bar_data.rolling_vol)
        impact_price = _compute_market_impact(
            exec_price, side, shares,
            vol, rvol,
            self._config,
        )

        if side == OrderSide.BUY:
            fill_price = self._config.fill_price_buy(impact_price)
        else:
            fill_price = self._config.fill_price_sell(impact_price)

        if is_liquidation:
            penalty = self._config.liquidation_penalty_bps / 10_000.0
            fill_price *= (1.0 + penalty) if side == OrderSide.BUY else (1.0 - penalty)

        commission = (self._config.commission_buy(fill_price * shares)
                      if side == OrderSide.BUY
                      else self._config.commission_sell(fill_price * shares))

        if date is None:
            date = pd.Timestamp.now()
        reason = signal.get('reason')
        order_id = (f"auto_{reason}_{bar_index}_{sym}" if reason
                    else f"unified_{sym}_{action}_{bar_index}")

        # Build fill object
        order = Order(
            order_id=order_id,
            side=side,
            symbol=sym,
            shares=int(shares) if not self._config.allow_fractional_shares else shares,
            order_type=OrderType.MARKET,
            submitted_bar=bar_index,
            submitted_date=date,
        )
        order.status = OrderStatus.FILLED

        return Fill(
            order=order,
            exec_price=fill_price,
            exec_shares=shares,
            commission=commission,
            bar_index=bar_index,
            date=date,
        )

    def _build_result(
        self,
        portfolio: PortfolioTracker,
        n_bars: int,
        initial_capital: float,
        cost_series: np.ndarray,
        signal_count: int,
        blocked_count: int,
        dates_list: List[Any],
    ) -> UnifiedResult:
        """Build final result from portfolio state."""
        pv = portfolio._portfolio_values[:n_bars]
        dr = portfolio._daily_returns[:n_bars]
        cr = portfolio._cumulative_returns[:n_bars]

        # Compute Sharpe over every bar: flat bars are part of the return series
        valid_returns = dr[np.isfinite(dr)]
        sd = float(np.std(valid_returns, ddof=1)) if len(valid_returns) > 1 else 0.0
        if sd > 1e-15:
            sharpe = float(np.mean(valid_returns) / sd * np.sqrt(self._config.bars_per_year))
        else:
            sharpe = 0.0

        # Compute max drawdown
        if len(pv) > 0 and pv[0] > 0:
            peak = np.maximum.accumulate(pv)
            dd = (peak - pv) / np.maximum(peak, 1e-10)
            max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
        else:
            max_dd = 0.0

        final_val = float(pv[-1]) if len(pv) > 0 else initial_capital
        total_ret = (final_val / initial_capital - 1.0) * 100.0

        return UnifiedResult(
            portfolio_values=pv,
            daily_returns=dr,
            cumulative_returns=cr,
            dates=dates_list[:n_bars],
            trades=portfolio._trades,
            final_value=final_val,
            total_return_pct=total_ret,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            n_trades=len(portfolio._trades),
            total_cost=float(np.sum(cost_series)),
            risk_breaches=self._risk_breaches,
            signals_generated=signal_count,
            signals_blocked=blocked_count,
            cost_series=cost_series,
        )

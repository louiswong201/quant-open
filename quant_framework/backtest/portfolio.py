"""
Portfolio tracker: positions, cash, equity curve, trade journal.

Supports:
  - Long AND short positions (negative shares = short)
  - Fractional shares (float positions when config allows)
  - Leverage-aware margin accounting
  - Per-bar funding/borrow cost deduction
  - Stop-loss / take-profit / trailing-stop enforcement
  - Liquidation checks

The tracker is the SINGLE source of truth for cash and positions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .protocols import Fill, OrderSide

PositionQty = Union[int, float]


def _bar_value(bar: Any, field: str, bar_index: int) -> Optional[float]:
    if bar is None or not hasattr(bar, field):
        return None
    value = float(getattr(bar, field)[bar_index])
    return value if value > 0 and np.isfinite(value) else None


def _leveraged_pnl(qty: PositionQty, entry: float, px: float, lev: float) -> float:
    if qty > 0:
        return (px / entry - 1.0) * lev if entry > 0 else 0.0
    return (entry / px - 1.0) * lev if px > 0 else 0.0


def _price_at_pnl(qty: PositionQty, entry: float, pnl: float, lev: float) -> float:
    """Price at which ``_leveraged_pnl`` equals ``pnl`` (inf if unreachable)."""
    move = 1.0 + pnl / lev
    if qty > 0:
        return entry * move
    return entry / move if move > 0 else float("inf")


def _close_signal(
    sym: str,
    qty: PositionQty,
    reason: str,
    level: float,
    open_px: Optional[float],
    fallback: float,
    adverse: bool = True,
) -> Dict[str, Any]:
    """Auto-close order at ``level``, or at the open if the bar gapped past it.

    Stops (``adverse``) fill at the worse of open and level; take-profits at
    the better of the two.
    """
    price = fallback
    if open_px is not None and 0 < level < float("inf"):
        take_higher = (qty > 0) != adverse
        price = max(open_px, level) if take_higher else min(open_px, level)
    return {
        "action": "sell" if qty > 0 else "buy",
        "symbol": sym,
        "shares": abs(qty),
        "reason": reason,
        "price": price,
    }


class PortfolioTracker:
    """Tracks portfolio state through the backtest lifecycle.

    Owns: cash, positions (long+short), equity curve arrays, trade journal.
    Handles: funding costs, stop-loss, liquidation.
    Does NOT own: order management or fill simulation.
    """

    def __init__(
        self,
        initial_capital: float,
        n_bars: int,
        config: Optional[BacktestConfig] = None,
    ) -> None:
        self._initial_capital = initial_capital
        self._cash = initial_capital
        self._positions: Dict[str, PositionQty] = {}
        self._entry_prices: Dict[str, float] = {}
        self._high_water: Dict[str, float] = {}
        self._portfolio_value = initial_capital

        self._portfolio_values = np.empty(n_bars, dtype=np.float64)
        self._cumulative_returns = np.empty(n_bars, dtype=np.float64)
        self._daily_returns = np.empty(n_bars, dtype=np.float64)
        self._cash_arr = np.empty(n_bars, dtype=np.float64)
        self._dates_arr: List[Any] = [None] * n_bars

        self._trades: List[Dict[str, Any]] = []

        self._config = config or BacktestConfig()
        self._liquidated = False
        self._total_funding_paid = 0.0
        self._total_borrow_paid = 0.0

    # -----------------------------------------------------------------
    # Fill execution
    # -----------------------------------------------------------------

    def apply_fill(self, fill: Fill) -> None:
        """Update positions and cash after a fill. Supports long + short."""
        sym = fill.order.symbol
        shares = fill.exec_shares if self._config.allow_fractional_shares else int(fill.exec_shares)

        if fill.order.side == OrderSide.BUY:
            cost = fill.exec_price * shares + fill.commission
            self._cash -= cost
            old_pos = self._positions.get(sym, 0)
            new_pos = old_pos + shares

            if old_pos <= 0 and new_pos > 0:
                self._entry_prices[sym] = fill.exec_price
                self._high_water[sym] = fill.exec_price
            elif old_pos > 0 and new_pos > 0:
                old_entry = self._entry_prices.get(sym, fill.exec_price)
                if abs(new_pos) > 1e-10:
                    self._entry_prices[sym] = (
                        (old_entry * old_pos + fill.exec_price * shares) / new_pos
                    )
                else:
                    self._entry_prices[sym] = fill.exec_price
        else:
            revenue = fill.exec_price * shares - fill.commission
            self._cash += revenue
            old_pos = self._positions.get(sym, 0)
            new_pos = old_pos - shares

            if old_pos >= 0 and new_pos < 0:
                self._entry_prices[sym] = fill.exec_price
                self._high_water[sym] = fill.exec_price
            elif old_pos < 0 and new_pos < 0:
                old_entry = self._entry_prices.get(sym, fill.exec_price)
                if abs(new_pos) > 1e-10:
                    self._entry_prices[sym] = (
                        (old_entry * abs(old_pos) + fill.exec_price * shares) / abs(new_pos)
                    )
                else:
                    self._entry_prices[sym] = fill.exec_price

        if new_pos == 0:
            self._positions.pop(sym, None)
            self._entry_prices.pop(sym, None)
            self._high_water.pop(sym, None)
        else:
            self._positions[sym] = new_pos

        self._trades.append({
            "date": fill.date,
            "action": "buy" if fill.order.side == OrderSide.BUY else "sell",
            "symbol": sym,
            "price": fill.exec_price,
            "shares": shares,
            "commission": fill.commission,
            "order_id": fill.order.order_id,
            "order_type": fill.order.order_type.name.lower(),
        })

    # -----------------------------------------------------------------
    # Mark-to-market
    # -----------------------------------------------------------------

    def mark_to_market(self, prices: Dict[str, float]) -> float:
        """Revalue portfolio at current market prices.

        Long: value = qty * px
        Short: cash already includes sale proceeds (entry * |qty|), so the
        short liability is |qty| * px. Net contribution = qty * px (qty < 0).
        Total portfolio = cash + sum(qty * px).

        Optimised: accumulator avoids dict.items() overhead for small portfolios;
        the Python-level sum is ~2x faster than building numpy arrays for <50
        positions (typical for most strategies).
        """
        positions_value = sum(
            qty * prices.get(sym, 0.0)
            for sym, qty in self._positions.items()
        )
        self._portfolio_value = self._cash + positions_value
        return self._portfolio_value

    # -----------------------------------------------------------------
    # Per-bar funding, borrow, stop-loss, liquidation
    # -----------------------------------------------------------------

    def funding_rate_at(self, bar_index: int) -> float:
        """Funding charged on position notional at ``bar_index``.

        Binance settles every 8h (3x a day).  Intraday bars pay at every
        settlement bar, longer bars accrue every bar; either way a position
        held for a day pays ``daily_funding_rate`` (plus the leverage
        surcharge when ``funding_leverage_scaling`` is on).
        """
        cfg = self._config
        daily = cfg.daily_funding_cost()
        if daily <= 0:
            return 0.0
        if cfg.funding_leverage_scaling and cfg.leverage > 1.0:
            # Same surcharge as kernel_common.scale_funding_for_leverage; the
            # leverage factor itself is already in the notional.
            daily *= 1.0 + 0.02 * cfg.leverage
        bpd = cfg.bars_per_day
        if bpd <= 0:
            return daily
        if bpd >= 3:
            bars_per_settlement = max(1, int(round(bpd / 3)))
            return daily * bars_per_settlement / bpd if bar_index % bars_per_settlement == 0 else 0.0
        return daily / bpd

    def process_bar_costs(
        self,
        prices: Dict[str, float],
        bar_index: int,
        date: pd.Timestamp,
        bar_data_map: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Deduct funding + borrow costs, check stops and liquidation.

        When ``bar_data_map`` is provided, stop-loss / trailing-stop /
        liquidation trigger on the adverse extreme (bar low for longs, bar
        high for shorts, like the kernel's sl_exit) and take-profit on the
        favourable extreme.  Adverse exits are checked first, so a bar that
        touches both the stop and the target exits at the stop.

        Returns a list of auto-generated close signals (stop-loss, take-profit,
        trailing-stop, or liquidation) that the engine should execute.  Each
        carries ``price``: the level that triggered, or the bar open when the
        bar gapped through that level (the close when there is no OHLC data).
        """
        cfg = self._config
        close_signals: List[Dict[str, Any]] = []

        if self._liquidated:
            return close_signals

        funding_rate = self.funding_rate_at(bar_index)
        lev = cfg.leverage

        for sym, qty in list(self._positions.items()):
            px = prices.get(sym, 0.0)
            if px <= 0:
                continue

            bar = bar_data_map.get(sym) if bar_data_map is not None else None
            open_px = _bar_value(bar, "open", bar_index)
            low = _bar_value(bar, "low", bar_index) or px
            high = _bar_value(bar, "high", bar_index) or px
            px_adverse, px_favorable = (low, high) if qty > 0 else (high, low)

            entry = self._entry_prices.get(sym, px)
            pnl_pct = _leveraged_pnl(qty, entry, px_adverse, lev)

            if funding_rate > 0:
                funding = abs(qty) * px * funding_rate
                self._cash -= funding
                self._total_funding_paid += funding

            # -- Borrow cost (short only) --
            if qty < 0:
                daily_borrow = cfg.borrow_rate_for(sym)
                if daily_borrow > 0:
                    borrow_cost = abs(qty) * px * daily_borrow
                    self._cash -= borrow_cost
                    self._total_borrow_paid += borrow_cost

            # -- Trailing stop (high-water from bar high/low, adverse trigger) --
            if cfg.trailing_stop_pct is not None:
                if qty > 0:
                    hw = max(self._high_water.get(sym, high), high)
                    self._high_water[sym] = hw
                    if hw > 0 and (hw - px_adverse) / hw >= cfg.trailing_stop_pct:
                        level = hw * (1.0 - cfg.trailing_stop_pct)
                        close_signals.append(_close_signal(sym, qty, "trailing_stop", level, open_px, px))
                        continue
                else:
                    lw = min(self._high_water.get(sym, low), low)
                    self._high_water[sym] = lw
                    if lw > 0 and (px_adverse - lw) / lw >= cfg.trailing_stop_pct:
                        level = lw * (1.0 + cfg.trailing_stop_pct)
                        close_signals.append(_close_signal(sym, qty, "trailing_stop", level, open_px, px))
                        continue

            # -- Stop-loss --
            if cfg.stop_loss_pct is not None and pnl_pct <= -cfg.stop_loss_pct:
                level = _price_at_pnl(qty, entry, -cfg.stop_loss_pct, lev)
                close_signals.append(_close_signal(sym, qty, "stop_loss", level, open_px, px))
                continue

            # -- Liquidation check --
            if lev > 1.0 and pnl_pct <= -cfg.liquidation_threshold_pct:
                level = _price_at_pnl(qty, entry, -cfg.liquidation_threshold_pct, lev)
                close_signals.append(_close_signal(sym, qty, "liquidation", level, open_px, px))
                self._liquidated = True
                continue

            # -- Take-profit (resting limit at the target) --
            if (cfg.take_profit_pct is not None
                    and _leveraged_pnl(qty, entry, px_favorable, lev) >= cfg.take_profit_pct):
                level = _price_at_pnl(qty, entry, cfg.take_profit_pct, lev)
                close_signals.append(
                    _close_signal(sym, qty, "take_profit", level, open_px, px, adverse=False)
                )
                continue

        return close_signals

    def size_signal(
        self,
        action: str,
        symbol: str,
        price: float,
        weight: Optional[float] = None,
    ) -> PositionQty:
        """Shares for a buy/sell signal that did not say how many.

        A buy covers an open short and a sell closes an open long.  Otherwise
        the order deploys ``weight`` (default: ``default_position_fraction``
        with auto sizing, else ``position_fraction``) of NAV times leverage;
        a sell only opens a short when shorting is allowed.
        """
        cfg = self._config
        pos = self._positions.get(symbol, 0)
        if action == "buy" and pos < 0:
            return abs(pos)
        if action == "sell" and pos > 0:
            return abs(pos)
        if action not in ("buy", "sell") or (action == "sell" and not cfg.allow_short):
            return 0
        if price <= 0 or self._portfolio_value <= 0:
            return 0
        if weight is None:
            weight = cfg.default_position_fraction if cfg.auto_position_sizing else cfg.position_fraction
        shares = self._portfolio_value * weight * cfg.leverage / price
        return max(0.0, shares) if cfg.allow_fractional_shares else max(0, int(shares))

    def affordable_buy_shares(self, price: float) -> PositionQty:
        """Largest buy at ``price`` that the cash covers, commission included."""
        cfg = self._config
        if price <= 0:
            return 0
        shares = (self._cash - cfg.commission_fixed_buy) / (price * (1.0 + cfg.effective_commission_pct_buy))
        return max(0.0, shares) if cfg.allow_fractional_shares else max(0, int(shares))

    # -----------------------------------------------------------------
    # Bar recording
    # -----------------------------------------------------------------

    def record_bar(self, bar_index: int, date: pd.Timestamp) -> None:
        pv = self._portfolio_value
        self._portfolio_values[bar_index] = pv
        ic = self._initial_capital
        self._cumulative_returns[bar_index] = (pv - ic) / ic

        if bar_index == 0:
            self._daily_returns[bar_index] = (pv - ic) / ic
        else:
            prev = self._portfolio_values[bar_index - 1]
            self._daily_returns[bar_index] = (pv - prev) / prev if prev > 0 else 0.0

        self._cash_arr[bar_index] = self._cash
        self._dates_arr[bar_index] = date

    # -----------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------

    def can_afford(self, price: float, shares: PositionQty, commission: float) -> bool:
        return self._cash >= (price * abs(shares) + commission)

    def position_size(self, symbol: str) -> PositionQty:
        return self._positions.get(symbol, 0)

    def to_results_dict(self) -> Dict[str, Any]:
        results_df = pd.DataFrame({
            "date": self._dates_arr,
            "portfolio_value": self._portfolio_values,
            "cash": self._cash_arr,
            "daily_return": self._daily_returns,
            "cumulative_return": self._cumulative_returns,
        })
        return {
            "results": results_df,
            "trades": pd.DataFrame(self._trades) if self._trades else pd.DataFrame(),
            "daily_returns": self._daily_returns,
            "cumulative_returns": self._cumulative_returns,
            "portfolio_values": self._portfolio_values,
            "final_value": self._portfolio_value,
            "initial_capital": self._initial_capital,
            "total_funding_paid": self._total_funding_paid,
            "total_borrow_paid": self._total_borrow_paid,
            "liquidated": self._liquidated,
        }

    @property
    def cash(self) -> float:
        return self._cash

    @cash.setter
    def cash(self, value: float) -> None:
        self._cash = value

    @property
    def positions(self) -> Dict[str, PositionQty]:
        return self._positions

    @property
    def trades(self) -> List[Dict[str, Any]]:
        return self._trades

    @property
    def portfolio_value(self) -> float:
        return self._portfolio_value

    @property
    def is_liquidated(self) -> bool:
        return self._liquidated

"""
Fill simulation engine: slippage, market impact, and liquidity constraints.

Extracted from the monolithic BacktestEngine to achieve single-responsibility.
This module is the ONLY place where execution prices are computed.

Performance justification:
  - _apply_market_impact uses the Almgren-Chriss square-root impact model:
    impact_bps = coeff * (participation_rate ^ exponent).
    This is O(1) per fill — no allocations, pure arithmetic.
  - Pending order matching is O(k log k) where k = pending orders for one symbol,
    dominated by the priority sort. For typical retail strategies k < 10.

Why not Numba here:
  The fill logic involves Python object manipulation (Order dataclass, list ops).
  Numba's nopython mode cannot handle these. The hot-path numerical work
  (impact calculation) is already branch-free floating-point arithmetic —
  further JIT would yield <1% gain at significant complexity cost.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import BacktestConfig
from .protocols import BarData, Fill, Order, OrderSide, OrderStatus, OrderType


def _pending_priority_key(order: Order) -> Tuple[float, int]:
    """Price-time priority for pending order matching.

    - Limit buy: higher price first (negated for ascending sort)
    - Limit sell: lower price first
    - All others: FIFO by submission bar
    """
    if order.order_type == OrderType.LIMIT:
        if order.side == OrderSide.BUY:
            return (-(order.limit_price or 0.0), order.submitted_bar)
        if order.side == OrderSide.SELL:
            return (order.limit_price or 0.0, order.submitted_bar)
    return (0.0, order.submitted_bar)


def exit_reference_price(signal: dict, fallback: float, config: BacktestConfig) -> float:
    """Reference price for an auto-close from ``PortfolioTracker.process_bar_costs``.

    Starts from the signal's trigger ``price`` (stop level, target, or the open
    on a gap) and adds ``stop_loss_slippage_pct`` against the position for
    stop-type exits.  Take-profits rest as limits, so they get none.
    """
    px = float(signal.get("price", fallback))
    if signal.get("reason") in ("stop_loss", "trailing_stop"):
        slip = config.stop_loss_slippage_pct
        px *= (1.0 - slip) if signal.get("action") == "sell" else (1.0 + slip)
    return px


def _compute_market_impact(
    base_price: float,
    side: OrderSide,
    shares: float,
    bar_volume: float,
    rolling_vol: float,
    config: BacktestConfig,
) -> float:
    """Almgren-Chriss style non-linear market impact with permanent/temporary split.

    Total impact = permanent + temporary.
    - Permanent impact shifts the equilibrium price (does not recover).
    - Temporary impact is additional execution cost that recovers over 1-5 bars.

    The split is controlled by config.impact_permanent_frac:
      permanent_bps = total_bps * permanent_frac
      temporary_bps = total_bps * (1 - permanent_frac)

    For fill pricing, we apply the FULL impact (both components).
    The permanent component is what moves the "fair" mid-price forward,
    affecting subsequent marks and realized PnL. In a single-pass backtest
    the distinction shows up as higher execution cost; in a multi-order
    scenario the permanent shift compounds across trades.

    The adaptive mode scales the coefficient by realised volatility relative
    to a reference level, capturing the empirical observation that impact
    increases in high-vol regimes.
    """
    if base_price <= 0 or shares <= 0 or not np.isfinite(base_price):
        return max(0.0, float(base_price)) if np.isfinite(base_price) else 0.0

    if bar_volume <= 0 or not np.isfinite(bar_volume):
        participation = 0.0
    else:
        participation = min(1.0, float(shares) / float(bar_volume))

    is_buy = side == OrderSide.BUY
    coeff = config.impact_bps_buy_coeff if is_buy else config.impact_bps_sell_coeff

    # --- Dynamic fill mode: delegate to calibrated model ---
    if getattr(config, '_dynamic_fill_enabled', False):
        from .dynamic_fill import compute_dynamic_impact
        return compute_dynamic_impact(
            base_price=base_price,
            is_buy=is_buy,
            shares=shares,
            bar_volume=bar_volume,
            rolling_vol=rolling_vol,
            symbol=getattr(config, '_current_symbol', ''),
            bar_index=getattr(config, '_current_bar_index', 0),
            bars_per_day=int(getattr(config, 'bars_per_day', 6)),
            config=config,
        )

    if config.adaptive_impact and np.isfinite(rolling_vol):
        scale = max(0.25, min(4.0, float(rolling_vol) / config.impact_vol_ref))
        coeff *= scale

    total_impact_bps = coeff * (participation ** config.impact_exponent)

    # Split into permanent and temporary components
    perm_frac = max(0.0, min(1.0, config.impact_permanent_frac))
    permanent_bps = total_impact_bps * perm_frac
    temporary_bps = total_impact_bps * (1.0 - perm_frac)

    # Fill price reflects FULL impact (permanent + temporary)
    full_impact_bps = permanent_bps + temporary_bps
    sign = 1.0 if is_buy else -1.0
    return max(0.0, base_price * (1.0 + sign * full_impact_bps / 10_000.0))


class CostModelFillSimulator:
    """Backtest fill simulator with configurable cost model.

    Responsibilities (single-responsibility principle):
      1. Determine if a pending order can fill against a bar's OHLCV
      2. Compute the execution price (slippage + market impact)
      3. Enforce liquidity constraints (max participation rate)
      4. Return Fill objects — does NOT mutate portfolio state

    The caller (BacktestEngine) is responsible for applying fills to the portfolio.
    """

    def __init__(self, config: BacktestConfig, dynamic_enhancer=None) -> None:
        self._config = config
        self._used_volume: dict[str, float] = {}
        self._dynamic_enhancer = dynamic_enhancer

    def reset_bar(self) -> None:
        """Reset per-bar volume tracking. Call at the start of each bar."""
        self._used_volume.clear()

    def _available_shares(self, symbol: str, bar_volume: float) -> float:
        """Remaining fillable shares for this symbol in the current bar."""
        bar_cap = max(0.0, bar_volume * self._config.max_participation_rate)
        used = self._used_volume.get(symbol, 0.0)
        return max(0.0, bar_cap - used)

    def _record_usage(self, symbol: str, shares: float) -> None:
        self._used_volume[symbol] = self._used_volume.get(symbol, 0.0) + shares

    def _make_fill(
        self,
        order: Order,
        raw_price: float,
        shares: float,
        bar: BarData,
        bar_index: int,
        date: 'pd.Timestamp',
        info_index: Optional[int] = None,
    ) -> Fill:
        """Compute final execution price and commission, return a Fill.

        Cost application order (Almgren-Chriss):
          1. Market impact on RAW mid-price (moves equilibrium)
          2. Slippage on impacted price (execution friction)
        This avoids double-counting: impact is a market phenomenon,
        slippage is execution infrastructure cost.

        ``info_index`` is the bar whose volume and rolling volatility feed the
        impact model (default ``bar_index``); fills before the bar's close
        must pass an earlier bar.
        """
        cfg = self._config
        k = bar_index if info_index is None else info_index

        # Step 1: Market impact on raw mid-price
        # Use DynamicFillEnhancer if available (per-instrument tiers, volume profile)
        if self._dynamic_enhancer is not None:
            impact_price = self._dynamic_enhancer.compute_fill_price(
                base_price=raw_price,
                is_buy=(order.side == OrderSide.BUY),
                shares=shares,
                bar_volume=float(bar.volume[k]),
                rolling_vol=float(bar.rolling_vol[k]),
                symbol=order.symbol,
                bar_index=bar_index,
                config=cfg,
            )
        else:
            impact_price = _compute_market_impact(
                base_price=raw_price,
                side=order.side,
                shares=shares,
                bar_volume=float(bar.volume[k]),
                rolling_vol=float(bar.rolling_vol[k]),
                config=cfg,
            )

        # Step 2: Slippage on top of impacted price
        if order.side == OrderSide.BUY:
            exec_price = cfg.fill_price_buy(impact_price)
        else:
            exec_price = cfg.fill_price_sell(impact_price)

        if order.side == OrderSide.BUY:
            commission = cfg.commission_buy(exec_price * shares)
        else:
            commission = cfg.commission_sell(exec_price * shares)

        self._record_usage(order.symbol, shares)

        return Fill(
            order=order,
            exec_price=exec_price,
            exec_shares=shares,
            commission=commission,
            bar_index=bar_index,
            date=date,
        )

    def try_fill_pending(
        self,
        pending: List[Order],
        symbol: str,
        bar: BarData,
        bar_index: int,
        date: 'pd.Timestamp',
    ) -> Tuple[List[Fill], List[Order]]:
        """Match pending orders against current bar OHLCV.

        Pending orders fill from the bar's open onwards, before its volume and
        close are known, so the liquidity cap and impact use the previous
        bar's volume and volatility.

        Returns (fills, remaining_orders).
        """
        symbol_orders = [o for o in pending if o.symbol == symbol]
        other_orders = [o for o in pending if o.symbol != symbol]
        remaining: List[Order] = []
        fills: List[Fill] = []

        bar_open = float(bar.open[bar_index])
        bar_high = float(bar.high[bar_index])
        bar_low = float(bar.low[bar_index])
        info_index = max(bar_index - 1, 0)

        for order in sorted(symbol_orders, key=_pending_priority_key):
            if order.shares <= 0:
                remaining.append(order)
                continue

            raw_price = self._match_price(order, bar_open, bar_high, bar_low)
            if raw_price is None:
                remaining.append(order)
                continue

            available = self._available_shares(symbol, float(bar.volume[info_index]))
            exec_shares = min(order.shares - order.filled_shares, available)
            if exec_shares <= 0:
                remaining.append(order)
                continue

            fill = self._make_fill(order, raw_price, exec_shares, bar, bar_index, date, info_index)
            fills.append(fill)

            total_filled = order.filled_shares + exec_shares
            if total_filled >= order.shares:
                order.status = OrderStatus.FILLED
                order.filled_shares = total_filled
            else:
                order.status = OrderStatus.PARTIALLY_FILLED
                order.filled_shares = total_filled
                remaining.append(order)

            order.fill_price = fill.exec_price
            order.filled_bar = bar_index
            order.filled_date = date

        return fills, other_orders + remaining

    def execute_market(
        self,
        order: Order,
        ref_price: float,
        bar: BarData,
        bar_index: int,
        date: 'pd.Timestamp',
        is_liquidation: bool = False,
        info_index: Optional[int] = None,
    ) -> Optional[Fill]:
        """Execute a market order immediately. Returns None if liquidity insufficient.

        If is_liquidation=True, applies extra slippage penalty to simulate
        liquidation cascade effects (forced selling into thin books).
        ``info_index`` is the bar whose volume / volatility apply (see
        ``_make_fill``); intrabar exits pass the previous bar.
        """
        k = bar_index if info_index is None else info_index
        available = self._available_shares(order.symbol, float(bar.volume[k]))
        exec_shares = min(order.shares, available)
        if exec_shares <= 0:
            return None

        fill = self._make_fill(order, ref_price, exec_shares, bar, bar_index, date, k)

        # Apply liquidation cascade penalty on top of normal fill price
        if is_liquidation:
            penalty = self._config.liquidation_penalty_bps / 10_000.0
            if order.side == OrderSide.SELL:
                fill.exec_price *= (1.0 - penalty)
            else:
                fill.exec_price *= (1.0 + penalty)

        order.status = OrderStatus.FILLED
        order.filled_shares = exec_shares
        order.fill_price = fill.exec_price
        order.filled_bar = bar_index
        order.filled_date = date
        return fill

    def _match_price(
        self,
        order: Order,
        bar_open: float,
        bar_high: float,
        bar_low: float,
    ) -> Optional[float]:
        """Determine if and at what price a pending order fills.

        Market orders fill at bar_open (next-open model).
        Limit/stop orders check range trigger AND apply probabilistic queue
        position model: the deeper inside the bar's range the limit price sits,
        the higher the fill probability — simulating order book queue depth.
        """
        if order.order_type == OrderType.MARKET:
            return bar_open

        if order.order_type == OrderType.LIMIT:
            lp = order.limit_price or 0.0
            if order.side == OrderSide.BUY and bar_low <= lp:
                fill_prob = self._limit_fill_probability(lp, bar_low, bar_high, "buy")
                if fill_prob >= 0.5:
                    return min(bar_open, lp)
                return None
            if order.side == OrderSide.SELL and bar_high >= lp:
                fill_prob = self._limit_fill_probability(lp, bar_low, bar_high, "sell")
                if fill_prob >= 0.5:
                    return max(bar_open, lp)
                return None

        if order.order_type == OrderType.STOP:
            sp = order.stop_price or 0.0
            if order.side == OrderSide.BUY and bar_high >= sp:
                return max(bar_open, sp)
            if order.side == OrderSide.SELL and bar_low <= sp:
                return min(bar_open, sp)

        return None

    @staticmethod
    def _limit_fill_probability(
        limit_price: float,
        bar_low: float,
        bar_high: float,
        side: str,
    ) -> float:
        """Estimate fill probability based on how deep the limit price
        penetrates the bar's range — a simple queue depth proxy.

        If the limit price is at the bar's edge (barely touched), fill
        probability is low (~0.3). If deeply inside, probability approaches 1.0.
        """
        bar_range = bar_high - bar_low
        if bar_range < 1e-10:
            return 0.0  # Doji bars have no range — no penetration possible

        if side == "buy":
            penetration = (limit_price - bar_low) / bar_range
        else:
            penetration = (bar_high - limit_price) / bar_range

        penetration = max(0.0, min(1.0, penetration))
        return 0.3 + 0.7 * penetration

"""Orderbook-aware fill simulation.

Models queue position, depth-dependent fills, and spread dynamics.
More realistic than probability-based fill models.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class OrderbookFill:
    filled_shares: float
    fill_price: float
    slippage_bps: float
    queue_position_pct: float
    depth_consumed_pct: float
    spread_cost_bps: float

def simulate_orderbook_fill(
    order_side: str,
    order_size: float,
    mid_price: float,
    spread_bps: float,
    depth_at_touch: float,
    total_depth_5lvl: float,
    daily_volume: float,
    *,
    order_type: str = "market",
    urgency: float = 0.5,
) -> OrderbookFill:
    """Simulate order fill using orderbook depth model.

    Args:
        order_side: "buy" or "sell"
        order_size: Number of shares/contracts
        mid_price: Current mid price
        spread_bps: Current bid-ask spread in basis points
        depth_at_touch: Volume available at best bid/ask
        total_depth_5lvl: Total volume across 5 price levels
        daily_volume: Average daily volume
        order_type: "market" or "limit"
        urgency: 0=patient to 1=aggressive
    """
    if order_size <= 0 or mid_price <= 0:
        return OrderbookFill(0, mid_price, 0, 0, 0, 0)

    notional = order_size * mid_price
    spread_half = spread_bps / 2.0 / 10000.0

    if order_type == "market":
        # Market order: pay spread + depth impact

        # Spread cost
        spread_cost = spread_half

        # Depth impact: if order > depth_at_touch, walk the book
        if depth_at_touch > 0:
            depth_ratio = order_size / depth_at_touch
        else:
            depth_ratio = 10.0

        if depth_ratio <= 1.0:
            depth_impact = 0.0
            fill_pct = 1.0
        elif total_depth_5lvl > 0:
            levels_consumed = min(depth_ratio, order_size / max(total_depth_5lvl, 1))
            depth_impact = levels_consumed * spread_bps / 10000.0
            fill_pct = min(1.0, total_depth_5lvl / order_size)
        else:
            depth_impact = 0.001
            fill_pct = 0.5

        # Participation impact (Almgren-Chriss)
        participation = order_size / max(daily_volume / 24, 1)
        permanent_impact = 0.1 * np.sqrt(participation) * mid_price / 10000

        total_slippage = spread_cost + depth_impact + permanent_impact / mid_price

        sign = 1 if order_side == "buy" else -1
        fill_price = mid_price * (1 + sign * total_slippage)
        filled = order_size * fill_pct

    else:  # limit order
        # Limit order: may not fill, but no spread cost
        queue_pct = urgency  # Simplified: urgency determines queue position

        # Fill probability based on queue position and daily volume
        fill_prob = min(1.0, (daily_volume / 24) / max(depth_at_touch, 1) * (1 - queue_pct))

        filled = order_size * min(fill_prob, 1.0)
        fill_price = mid_price * (1 - spread_half) if order_side == "buy" else mid_price * (1 + spread_half)
        total_slippage = 0.0  # Limit orders get price improvement

    return OrderbookFill(
        filled_shares=filled,
        fill_price=fill_price,
        slippage_bps=total_slippage * 10000,
        queue_position_pct=urgency if order_type == "limit" else 0.0,
        depth_consumed_pct=min(order_size / max(total_depth_5lvl, 1), 1.0) * 100,
        spread_cost_bps=spread_bps / 2.0,
    )

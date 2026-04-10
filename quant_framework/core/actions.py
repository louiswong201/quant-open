"""Strongly-typed action/signal types replacing Dict[str, Any].

Instead of:
    {"action": "buy", "symbol": "BTC", "shares": 100}  # typo-prone, no type checking

Use:
    BuySignal(symbol="BTC", shares=100, order_type=OrderType.MARKET)

All actions are frozen dataclasses — immutable after creation.
This prevents accidental mutation in the pipeline between strategy -> risk -> execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Union


class OrderType(Enum):
    MARKET = auto()
    LIMIT = auto()
    STOP = auto()
    STOP_LIMIT = auto()


@dataclass(frozen=True)
class BuySignal:
    """Immutable buy signal."""
    symbol: str
    shares: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    urgency: float = 1.0
    metadata: Optional[dict] = None

    @property
    def action(self) -> str:
        return "buy"

    def to_dict(self) -> dict:
        """Backward-compatible dict conversion for existing engine."""
        d = {
            "action": "buy",
            "symbol": self.symbol,
            "shares": self.shares,
            "order_type": self.order_type.name.lower(),
            "urgency": self.urgency,
        }
        if self.limit_price is not None:
            d["limit_price"] = self.limit_price
        if self.stop_price is not None:
            d["stop_price"] = self.stop_price
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass(frozen=True)
class SellSignal:
    """Immutable sell signal."""
    symbol: str
    shares: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    urgency: float = 1.0
    metadata: Optional[dict] = None

    @property
    def action(self) -> str:
        return "sell"

    def to_dict(self) -> dict:
        d = {
            "action": "sell",
            "symbol": self.symbol,
            "shares": self.shares,
            "order_type": self.order_type.name.lower(),
            "urgency": self.urgency,
        }
        if self.limit_price is not None:
            d["limit_price"] = self.limit_price
        if self.stop_price is not None:
            d["stop_price"] = self.stop_price
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass(frozen=True)
class CancelSignal:
    """Immutable cancel signal."""
    symbol: str
    order_id: Optional[str] = None
    reason: str = ""

    @property
    def action(self) -> str:
        return "cancel"

    def to_dict(self) -> dict:
        return {"action": "cancel", "symbol": self.symbol, "order_id": self.order_id}


@dataclass(frozen=True)
class NoAction:
    """Explicit no-op — better than returning None or empty dict."""
    reason: str = ""

    @property
    def action(self) -> str:
        return "no_action"


# Union type for all possible actions
Signal = Union[BuySignal, SellSignal, CancelSignal, NoAction]


def signal_from_dict(d: dict) -> Signal:
    """Convert legacy dict signal to typed Signal.

    Enables gradual migration: existing strategies can keep returning dicts,
    and they get converted at the engine boundary.
    """
    action = str(d.get("action", "")).lower()
    symbol = str(d.get("symbol", ""))
    shares = float(d.get("shares", 0))

    ot_str = str(d.get("order_type", "market")).upper()
    try:
        order_type = OrderType[ot_str]
    except KeyError:
        order_type = OrderType.MARKET

    urgency = float(d.get("urgency", 1.0))
    metadata = d.get("metadata")

    if action == "buy":
        return BuySignal(
            symbol=symbol,
            shares=shares,
            order_type=order_type,
            limit_price=d.get("limit_price"),
            stop_price=d.get("stop_price"),
            urgency=urgency,
            metadata=metadata,
        )
    elif action == "sell":
        return SellSignal(
            symbol=symbol,
            shares=shares,
            order_type=order_type,
            limit_price=d.get("limit_price"),
            stop_price=d.get("stop_price"),
            urgency=urgency,
            metadata=metadata,
        )
    elif action == "cancel":
        return CancelSignal(symbol=symbol, order_id=d.get("order_id"),
                            reason=str(d.get("reason", "")))
    else:
        return NoAction(reason=f"unknown action: {action}")

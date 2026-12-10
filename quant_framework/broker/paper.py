"""Paper trading broker — supports long, short, and fractional positions.

Simulates fills in memory with configurable costs. Consistent with
BacktestConfig so backtest and paper trading use identical cost models.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, TYPE_CHECKING

from .base import Broker
if TYPE_CHECKING:
    from ..backtest.config import BacktestConfig

PositionQty = Union[int, float]

_EPS = 1e-12


def apply_fill(
    qty: float, entry: float, side: int, fill_qty: float, price: float,
) -> Tuple[float, float, float, float]:
    """Apply a fill to an average-cost position.

    ``side`` is +1 for a buy and -1 for a sell; ``fill_qty`` > 0.
    Returns ``(new_qty, new_entry, closed_qty, realized_pnl)``. The part of
    the fill that offsets the current position realizes PnL against its
    entry; any remainder opens a new position at ``price``.
    """
    closed = min(fill_qty, abs(qty)) if qty * side < 0 else 0.0
    realized = closed * (price - entry) * (1.0 if qty > 0 else -1.0) if closed > 0 else 0.0
    new_qty = qty + side * fill_qty
    if abs(new_qty) <= _EPS:
        return 0.0, 0.0, closed, realized
    if closed <= 0:
        new_entry = (abs(qty) * entry + fill_qty * price) / abs(new_qty) if abs(qty) > _EPS else price
    elif fill_qty - closed > _EPS:
        new_entry = price
    else:
        new_entry = entry
    return new_qty, new_entry, closed, realized


class PaperBroker(Broker):
    """Paper broker with short selling, fractional shares, and margin support.

    Accounting follows a cross-margin futures account (at leverage 1 without
    shorts it is a plain cash account):
      - wallet balance changes only by realized PnL, commissions and funding
      - margin used = sum(|qty| * entry_price) / leverage
      - equity = wallet + unrealized PnL, marked at the last known prices
      - get_cash() is the free collateral: equity - margin used
      - an order that adds exposure is rejected when it would leave free
        collateral negative; orders that only reduce a position always fill
    """

    def __init__(
        self,
        initial_cash: float = 0.0,
        initial_positions: Optional[Dict[str, PositionQty]] = None,
        fill_price_callback: Optional[Callable[[Dict[str, Any], str], float]] = None,
        commission_pct_buy: float = 0.0,
        commission_pct_sell: float = 0.0,
        slippage_bps_buy: float = 0.0,
        slippage_bps_sell: float = 0.0,
        allow_short: bool = False,
        allow_fractional: bool = False,
        leverage: float = 1.0,
        min_notional: float = 0.0,
    ):
        self._initial_cash_stored = float(initial_cash)
        self._wallet = float(initial_cash)
        self._positions: Dict[str, PositionQty] = dict(initial_positions) if initial_positions else {}
        self._entry_prices: Dict[str, float] = {}
        self._marks: Dict[str, float] = {}
        self._fill_price_cb = fill_price_callback
        self._commission_pct_buy = float(commission_pct_buy)
        self._commission_pct_sell = float(commission_pct_sell)
        self._slippage_bps_buy = float(slippage_bps_buy)
        self._slippage_bps_sell = float(slippage_bps_sell)
        self._allow_short = allow_short
        self._allow_fractional = allow_fractional
        self._leverage = max(1.0, float(leverage))
        self._min_notional = float(min_notional)
        for v in (
            self._commission_pct_buy,
            self._commission_pct_sell,
            self._slippage_bps_buy,
            self._slippage_bps_sell,
        ):
            if v < 0:
                raise ValueError("commission/slippage must be >= 0")
        self._orders: List[Dict[str, Any]] = []
        self._realized_pnl = 0.0
        self._commission_paid = 0.0
        self._funding_pnl = 0.0

    @classmethod
    def from_backtest_config(
        cls,
        config: "BacktestConfig",
        *,
        initial_cash: float = 0.0,
        initial_positions: Optional[Dict[str, PositionQty]] = None,
        fill_price_callback: Optional[Callable[[Dict[str, Any], str], float]] = None,
        min_notional: float = 0.0,
    ) -> "PaperBroker":
        """Build from BacktestConfig for cost consistency between backtest and paper."""
        return cls(
            initial_cash=initial_cash,
            initial_positions=initial_positions,
            fill_price_callback=fill_price_callback,
            commission_pct_buy=config.commission_pct_buy,
            commission_pct_sell=config.commission_pct_sell,
            slippage_bps_buy=config.slippage_bps_buy,
            slippage_bps_sell=config.slippage_bps_sell,
            allow_short=config.allow_short,
            allow_fractional=config.allow_fractional_shares,
            leverage=config.leverage,
            min_notional=min_notional,
        )

    def submit_order(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        action = (signal.get("action") or "").lower()
        symbol = signal.get("symbol") or ""
        raw_shares = signal.get("shares") or 0
        shares: PositionQty = float(raw_shares) if self._allow_fractional else int(raw_shares)
        if action not in ("buy", "sell") or not symbol or shares <= 0:
            return {"status": "rejected", "message": "invalid signal"}

        price = self._resolve_price(signal, action)
        if price <= 0:
            return {"status": "rejected", "message": "no fill price"}

        pos = self._positions.get(symbol, 0)
        side = 1 if action == "buy" else -1
        if side < 0 and not self._allow_short:
            shares = min(shares, max(0, pos))
            if shares <= 0:
                return {"status": "rejected", "message": "insufficient position (short disabled)"}
        if signal.get("reduce_only"):
            shares = min(shares, abs(pos)) if pos * side < 0 else 0
            if shares <= 0:
                return {"status": "rejected", "message": "reduce_only order would increase position"}
        reducing_only = pos * side < 0 and shares <= abs(pos) + _EPS

        if side > 0:
            exec_price = price * (1.0 + self._slippage_bps_buy / 10000.0)
            commission_pct = self._commission_pct_buy
        else:
            exec_price = price * (1.0 - self._slippage_bps_sell / 10000.0)
            commission_pct = self._commission_pct_sell
        notional = exec_price * shares
        if not reducing_only and self._min_notional > 0 and notional < self._min_notional:
            return {"status": "rejected", "message": f"notional {notional:.2f} below min {self._min_notional:.2f}"}
        commission = notional * commission_pct

        entry = self._entry_prices.get(symbol, exec_price)
        new_pos, new_entry, _closed, realized = apply_fill(pos, entry, side, shares, exec_price)
        if not self._allow_fractional:
            new_pos = int(round(new_pos))

        if not reducing_only:
            self._marks[symbol] = price
            free_after = self._free_collateral(
                wallet=self._wallet + realized - commission,
                override=(symbol, new_pos, new_entry),
            )
            if free_after < -1e-9:
                return {"status": "rejected", "message": "insufficient cash/margin"}

        self._wallet += realized - commission
        self._realized_pnl += realized
        self._commission_paid += commission
        self._marks[symbol] = price
        self._update_position(symbol, new_pos)
        if symbol in self._positions:
            self._entry_prices[symbol] = new_entry

        order_id = str(len(self._orders) + 1)
        self._orders.append({
            **copy.deepcopy(signal),
            "side": action,
            "order_id": order_id,
            "fill_price": exec_price,
            "filled_shares": shares,
            "commission": commission,
            "realized_pnl": realized,
            "status": "filled",
        })
        return {
            "status": "filled",
            "order_id": order_id,
            "fill_price": exec_price,
            "filled_shares": shares,
            "commission": commission,
            "realized_pnl": realized,
        }

    async def submit_order_async(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        return self.submit_order(signal)

    async def cancel_order_async(self, order_id: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        return {"status": "cancelled", "order_id": order_id, "symbol": symbol or ""}

    async def get_order_status_async(self, order_id: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        for order in reversed(self._orders):
            if str(order.get("order_id", "")) == str(order_id):
                return dict(order)
        return {"status": "unknown", "order_id": order_id, "symbol": symbol or ""}

    async def get_open_orders_async(self, symbol: str = "") -> List[Dict[str, Any]]:
        return []

    def _resolve_price(self, signal: Dict[str, Any], action: str) -> float:
        if self._fill_price_cb:
            return self._fill_price_cb(signal, action)
        return float(signal.get("price") or signal.get("fill_price") or 0)

    def _update_position(self, symbol: str, qty: PositionQty) -> None:
        if abs(qty) < _EPS:
            self._positions.pop(symbol, None)
            self._entry_prices.pop(symbol, None)
        else:
            self._positions[symbol] = qty

    def _mark(self, symbol: str) -> float:
        px = self._marks.get(symbol, 0.0)
        return px if px > 0 else self._entry_prices.get(symbol, 0.0)

    def _free_collateral(
        self,
        wallet: Optional[float] = None,
        override: Optional[Tuple[str, float, float]] = None,
    ) -> float:
        positions = {s: (float(q), self._entry_prices.get(s, 0.0)) for s, q in self._positions.items()}
        if override is not None:
            sym, qty, entry = override
            positions[sym] = (float(qty), float(entry))
        equity = self._wallet if wallet is None else wallet
        margin = 0.0
        for sym, (qty, entry) in positions.items():
            if abs(qty) <= _EPS:
                continue
            equity += qty * (self._mark(sym) - entry)
            margin += abs(qty) * entry / self._leverage
        return equity - margin

    def update_marks(self, prices: Dict[str, float]) -> None:
        """Record mark prices used for unrealized PnL."""
        for sym, px in (prices or {}).items():
            try:
                px = float(px)
            except (TypeError, ValueError):
                continue
            if px > 0 and math.isfinite(px):
                self._marks[sym] = px

    def get_positions(self) -> Dict[str, PositionQty]:
        return dict(self._positions)

    def get_cash(self) -> float:
        """Free collateral (equity minus margin in use) at the last marks.

        At leverage 1 with long positions only this is the uninvested cash.
        Use :meth:`get_equity` for account value and :attr:`wallet_balance`
        for the wallet (initial cash + realized PnL - fees + funding).
        """
        return self._free_collateral()

    def get_available_margin(self) -> float:
        return self._free_collateral()

    @property
    def wallet_balance(self) -> float:
        return self._wallet

    @property
    def leverage(self) -> float:
        return self._leverage

    def get_leverage(self, symbol: str = "") -> float:
        return self._leverage

    def get_margin_used(self) -> float:
        return sum(abs(q) * self._entry_prices.get(s, 0.0) for s, q in self._positions.items()) / self._leverage

    def get_unrealized_pnl(self, prices: Optional[Dict[str, float]] = None) -> float:
        if prices:
            self.update_marks(prices)
        return sum(q * (self._mark(s) - self._entry_prices.get(s, 0.0)) for s, q in self._positions.items())

    def get_equity(self, prices: Optional[Dict[str, float]] = None) -> float:
        """Account equity: wallet + unrealized PnL. ``prices`` update the marks."""
        return self._wallet + self.get_unrealized_pnl(prices)

    def get_entry_prices(self) -> Dict[str, float]:
        return dict(self._entry_prices)

    def get_account_summary(self) -> Dict[str, Any]:
        return {
            "cash": self.get_cash(),
            "positions": self.get_positions(),
            "wallet_balance": self._wallet,
            "equity": self.get_equity(),
            "unrealized_pnl": self.get_unrealized_pnl(),
            "margin_used": self.get_margin_used(),
            "available_margin": self.get_available_margin(),
            "realized_pnl": self._realized_pnl,
            "commission_paid": self._commission_paid,
            "funding_pnl": self._funding_pnl,
            "leverage": self._leverage,
        }

    def export_state(self) -> Dict[str, Any]:
        """Exact account state for persistence; inverse of restore_state(wallet=...)."""
        return {
            "wallet": self._wallet,
            "positions": dict(self._positions),
            "entry_prices": dict(self._entry_prices),
            "marks": {s: self._marks[s] for s in self._positions if s in self._marks},
            "initial_cash": self._initial_cash_stored,
        }

    def restore_state(
        self,
        *,
        cash: Optional[float] = None,
        positions: Optional[Dict[str, PositionQty]] = None,
        entry_prices: Optional[Dict[str, float]] = None,
        initial_cash: Optional[float] = None,
        wallet: Optional[float] = None,
        marks: Optional[Dict[str, float]] = None,
    ) -> None:
        """Restore broker state from a persisted journal snapshot.

        ``wallet`` (from :meth:`export_state`) restores exactly. Otherwise
        ``cash`` is taken as the free collateral reported by get_cash() and
        the wallet is rebuilt assuming no unrealized PnL at snapshot time.
        """
        if initial_cash is not None:
            self._initial_cash_stored = float(initial_cash)
        self._positions = {
            str(symbol): (float(qty) if self._allow_fractional else int(qty))
            for symbol, qty in (positions or {}).items()
            if abs(float(qty)) > _EPS
        }
        self._entry_prices = {
            str(symbol): float(price)
            for symbol, price in (entry_prices or {}).items()
            if str(symbol) in self._positions
        }
        self._marks = {}
        self.update_marks(marks or {})
        if wallet is not None:
            self._wallet = float(wallet)
        else:
            self._wallet = 0.0
            self._wallet = float(cash or 0.0) - self._free_collateral()
        self._orders = []

    def get_orders(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._orders)

    def get_trade_history(self) -> List[Dict[str, Any]]:
        return [o for o in self.get_orders() if o.get("status") == "filled"]

    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """Mark-to-market account value; same as :meth:`get_equity`.
        Symbols missing from ``prices`` are valued at their last mark."""
        return self.get_equity(prices)

    def apply_funding(self, prices: Dict[str, float], funding_rate: float = 0.0001) -> float:
        """Apply funding rate to all open positions (called every 8 hours in live).

        Crypto perpetual futures charge/pay funding every 8 hours.
        Long pays funding_rate * position_value when rate > 0.
        Short receives funding_rate * position_value when rate > 0.

        Returns total funding cost (negative = paid, positive = received).
        """
        self.update_marks(prices)
        total_funding = 0.0
        for sym, qty in self._positions.items():
            px = prices.get(sym, 0.0)
            if px <= 0 or abs(qty) < _EPS:
                continue
            notional = abs(qty) * px
            # Long pays positive funding, short receives positive funding
            if qty > 0:
                cost = -notional * funding_rate
            else:
                cost = notional * funding_rate
            total_funding += cost
        self._wallet += total_funding
        self._funding_pnl += total_funding
        return total_funding

    @property
    def initial_cash(self) -> float:
        return self._initial_cash_stored

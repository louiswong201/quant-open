"""Emergency position flattening (kill switch)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

_EPS = 1e-10


class KillSwitch:
    """Emergency position flattening.

    Cancels working orders, then sends reduce-only market closes for every
    open position and re-reads positions until the book is flat or
    ``max_rounds`` is reached (partial fills are closed in the next round).
    Positions still open at the end are reported in
    :attr:`unflattened_positions` and raise ``RuntimeError``.
    """

    def __init__(
        self,
        broker: Any,
        alert_manager: Optional[Any] = None,
        price_provider: Optional[Callable[[], Dict[str, float]]] = None,
        max_rounds: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        self._broker = broker
        self._alert = alert_manager
        self._price_provider = price_provider
        self._max_rounds = max(1, int(max_rounds))
        self._retry_delay = float(retry_delay)
        self._triggered = False
        self._unflattened_positions: Dict[str, float] = {}

    async def _positions(self, exec_broker: Any) -> Dict[str, float]:
        sync_fn = getattr(exec_broker, "sync_positions", None)
        positions = None
        if sync_fn is not None:
            try:
                positions = await sync_fn()
            except Exception as e:
                logger.error("Kill switch: sync_positions failed, using local state: %s", e)
        if positions is None:
            positions = exec_broker.get_positions()
        return {s: float(q) for s, q in positions.items() if abs(float(q)) > _EPS}

    def _prices(self) -> Dict[str, float]:
        if self._price_provider is None:
            return {}
        try:
            return dict(self._price_provider() or {})
        except Exception as e:
            logger.error("Kill switch: price provider failed: %s", e)
            return {}

    async def _close(self, exec_broker: Any, symbol: str, qty: float, price: float) -> Dict[str, Any]:
        side = "sell" if qty > 0 else "buy"
        sig: Dict[str, Any] = {
            "action": side,
            "symbol": symbol,
            "shares": abs(qty),
            "reduce_only": True,
            "order_type": "market",
            "strategy": "kill_switch",
        }
        if price > 0:
            sig["price"] = price
        submit_order_async = getattr(exec_broker, "submit_order_async", None)
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                if submit_order_async is not None:
                    return await submit_order_async(sig)
                return await asyncio.to_thread(exec_broker.submit_order, sig)
            except Exception as e:
                last_error = e
                logger.error("Kill switch: close %s failed (attempt %d/3): %s", symbol, attempt + 1, e)
                if attempt < 2:
                    await asyncio.sleep(self._retry_delay)
        return {"status": "error", "message": str(last_error) if last_error else "unknown"}

    async def flatten_all(self, reason: str, timeout: float = 60.0) -> List[Dict[str, Any]]:
        """Cancel all orders, market-close all positions until flat, alert."""
        self._triggered = True
        exec_broker = getattr(self._broker, "_broker", self._broker)
        get_open = getattr(exec_broker, "get_open_orders_async", None)
        cancel_order = getattr(exec_broker, "cancel_order_async", None)
        closed: List[Dict[str, Any]] = []

        if get_open is not None and cancel_order is not None:
            try:
                open_orders = await get_open("")
                for order in open_orders:
                    # Binance uses "orderId", other brokers may use "order_id" or "id"
                    oid = order.get("orderId") or order.get("order_id") or order.get("id")
                    if oid is not None:
                        sym = order.get("symbol", "")
                        await cancel_order(str(oid), sym if sym else None)
            except Exception as e:
                logger.error("Kill switch: cancel orders failed: %s", e)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        remaining = await self._positions(exec_broker)
        for round_no in range(self._max_rounds):
            if not remaining or loop.time() > deadline:
                break
            if round_no:
                await asyncio.sleep(self._retry_delay)
            prices = self._prices()
            for symbol, qty in remaining.items():
                res = await self._close(exec_broker, symbol, qty, float(prices.get(symbol, 0.0) or 0.0))
                status = str(res.get("status", "unknown"))
                closed.append({
                    "symbol": symbol,
                    "side": "sell" if qty > 0 else "buy",
                    "requested_shares": abs(qty),
                    "position_before": qty,
                    "result": res,
                })
                if status == "filled":
                    logger.info("Kill switch: closed %s %.6f", symbol, abs(qty))
                else:
                    logger.warning("Kill switch: close %s returned status=%s %s", symbol, status, res.get("message", ""))
            remaining = await self._positions(exec_broker)

        self._unflattened_positions = dict(remaining)
        closed_symbols = sorted({c["symbol"] for c in closed} - set(remaining))
        if closed_symbols:
            logger.info("Kill switch: closed %d position(s): %s", len(closed_symbols), closed_symbols)
        if remaining:
            logger.critical(
                "KILL SWITCH INCOMPLETE: %d position(s) STILL OPEN: %s — "
                "ALL new orders BLOCKED until manual review",
                len(remaining), remaining,
            )

        if self._alert is not None:
            severity = "CRITICAL" if remaining else "WARNING"
            await self._send(severity, "KILL SWITCH", f"{reason} — closed {len(closed_symbols)}, FAILED {len(remaining)}")

        # CRITICAL: If any positions failed to close, raise to halt the system.
        # The caller MUST handle this — continuing to trade with unflattened
        # positions is unacceptable in a kill-switch scenario.
        if remaining:
            msg = f"KILL SWITCH INCOMPLETE: {len(remaining)} positions failed to close: {sorted(remaining)}"
            if self._alert is not None:
                await self._send("CRITICAL", "Kill Switch Incomplete", msg)
            error = RuntimeError(msg)
            error.closed = closed  # type: ignore[attr-defined]
            raise error

        return closed

    async def _send(self, severity: str, title: str, msg: str) -> None:
        send = getattr(self._alert, "send", None)
        if send is None:
            return
        try:
            if asyncio.iscoroutinefunction(send):
                await send(severity, title, msg)
            elif callable(send):
                await asyncio.to_thread(send, severity, title, msg)
        except Exception as e:
            logger.error("Kill switch alert failed: %s", e)

    @property
    def is_triggered(self) -> bool:
        return self._triggered

    @property
    def has_unflattened(self) -> bool:
        """True if kill switch fired but some positions couldn't be closed."""
        return len(self._unflattened_positions) > 0

    @property
    def unflattened_symbols(self) -> Set[str]:
        return set(self._unflattened_positions.keys())

    @property
    def unflattened_positions(self) -> Dict[str, float]:
        return dict(self._unflattened_positions)

    def reset(self) -> None:
        self._triggered = False
        self._unflattened_positions = {}

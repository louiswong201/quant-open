"""Emergency position flattening (kill switch)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class KillSwitch:
    """Emergency position flattening."""

    def __init__(
        self,
        broker: Any,
        alert_manager: Optional[Any] = None,
    ) -> None:
        self._broker = broker
        self._alert = alert_manager
        self._triggered = False
        self._unflattened_positions: Dict[str, float] = {}

    async def flatten_all(self, reason: str, timeout: float = 60.0) -> List[Dict[str, Any]]:
        """Cancel all orders, market-close all positions, alert."""
        self._triggered = True
        exec_broker = getattr(self._broker, "_broker", self._broker)
        get_open = getattr(exec_broker, "get_open_orders_async", None)
        cancel_order = getattr(exec_broker, "cancel_order_async", None)
        submit_order_async = getattr(exec_broker, "submit_order_async", None)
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

        # Sync positions from exchange to get the most current state
        sync_fn = getattr(exec_broker, "sync_positions", None)
        if sync_fn is not None:
            try:
                positions = await sync_fn()
            except Exception as e:
                logger.error("Kill switch: sync_positions failed, using local state: %s", e)
                positions = exec_broker.get_positions()
        else:
            positions = exec_broker.get_positions()
        max_retries = 3
        for symbol, qty in positions.items():
            if abs(float(qty)) <= 1e-10:
                continue
            side = "sell" if float(qty) > 0 else "buy"
            sig: Dict[str, Any] = {
                "action": side,
                "symbol": symbol,
                "shares": abs(float(qty)),
                "reduce_only": True,
            }
            last_error: Optional[Exception] = None
            for attempt in range(max_retries):
                try:
                    if submit_order_async is not None:
                        res = await submit_order_async(sig)
                    else:
                        sig["order_type"] = "market"
                        res = await asyncio.to_thread(exec_broker.submit_order, sig)
                    closed.append({
                        "symbol": symbol,
                        "side": side,
                        "requested_shares": abs(float(qty)),
                        "result": res,
                    })
                    if res.get("status") == "filled":
                        logger.info("Kill switch: closed %s %s @ %.4f shares", symbol, side, abs(float(qty)))
                    else:
                        logger.warning("Kill switch: close %s returned status=%s", symbol, res.get("status", "unknown"))
                    break
                except Exception as e:
                    last_error = e
                    logger.error("Kill switch: close %s failed (attempt %d/%d): %s", symbol, attempt + 1, max_retries, e)
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1.0)
            else:
                logger.error("Kill switch: close %s failed after %d retries: %s", symbol, max_retries, last_error)
                closed.append({
                    "symbol": symbol,
                    "side": side,
                    "requested_shares": abs(float(qty)),
                    "result": {"status": "error", "message": str(last_error) if last_error else "unknown"},
                })

        closed_count = sum(1 for c in closed if c.get("result", {}).get("status") == "filled")
        failed = [c for c in closed if c.get("result", {}).get("status") != "filled"]
        failed_count = len(failed)
        if closed_count > 0:
            logger.info("Kill switch: closed %d position(s): %s", closed_count, [c["symbol"] for c in closed if c.get("result", {}).get("status") == "filled"])

        # Post-flatten verification: re-sync with exchange to confirm flat
        if sync_fn is not None:
            try:
                remaining = await sync_fn()
                still_open = {s: q for s, q in remaining.items() if abs(float(q)) > 1e-10}
                if still_open:
                    logger.critical(
                        "KILL SWITCH VERIFY: %d position(s) STILL OPEN after flatten: %s",
                        len(still_open), still_open,
                    )
                    for s, q in still_open.items():
                        self._unflattened_positions[s] = float(q)
                    failed_count += len(still_open)
            except Exception as e:
                logger.error("Kill switch post-flatten verify failed: %s", e)

        # CRITICAL: If ANY position failed to close, escalate to block all new orders
        # and persist the failure state. This prevents the system from continuing
        # to trade while unflattened positions drift against us.
        if failed_count > 0:
            self._unflattened_positions = {c["symbol"]: c["requested_shares"] for c in failed}
            logger.critical(
                "KILL SWITCH INCOMPLETE: %d position(s) STILL OPEN: %s — "
                "ALL new orders BLOCKED until manual review",
                failed_count,
                list(self._unflattened_positions.keys()),
            )
        else:
            self._unflattened_positions = {}

        if self._alert is not None:
            send = getattr(self._alert, "send", None)
            severity = "CRITICAL" if failed_count > 0 else "WARNING"
            msg = f"{reason} — closed {closed_count}, FAILED {failed_count}"
            if send is not None:
                if asyncio.iscoroutinefunction(send):
                    await send(severity, "KILL SWITCH", msg)
                elif callable(send):
                    await asyncio.to_thread(send, severity, "KILL SWITCH", msg)

        # CRITICAL: If any positions failed to close, raise to halt the system.
        # The caller MUST handle this — continuing to trade with unflattened
        # positions is unacceptable in a kill-switch scenario.
        if self._unflattened_positions:
            msg = f"KILL SWITCH INCOMPLETE: {len(self._unflattened_positions)} positions failed to close: {list(self._unflattened_positions.keys())}"
            logger.critical(msg)
            if self._alert:
                send = getattr(self._alert, "send", None)
                if send is not None:
                    if asyncio.iscoroutinefunction(send):
                        await send("CRITICAL", "Kill Switch Incomplete", msg)
                    elif callable(send):
                        await asyncio.to_thread(send, "CRITICAL", "Kill Switch Incomplete", msg)
            raise RuntimeError(msg)

        return closed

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

    def reset(self) -> None:
        self._triggered = False
        self._unflattened_positions = {}

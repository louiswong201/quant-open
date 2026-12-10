"""Live order lifecycle management.

Submits orders, waits for fills with timeout, and handles cancellation.
Timeout orders are automatically cancelled to prevent phantom fills.
"""

from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional

from .base import Broker

logger = logging.getLogger(__name__)


class OrderState(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    ERROR = "error"


_STATUS_ALIASES = {
    "new": "submitted",
    "pending_new": "submitted",
    "presubmitted": "submitted",
    "pendingsubmit": "submitted",
    "partially_filled": "partial",
    "partiallyfilled": "partial",
    "canceled": "cancelled",
    "apicancelled": "cancelled",
    "inactive": "cancelled",
    "expired_in_match": "expired",
}

TERMINAL_STATUSES = frozenset({"filled", "cancelled", "expired", "rejected"})


def normalize_status(status: Any) -> str:
    """Map exchange spellings (Binance CANCELED, PARTIALLY_FILLED, ...) to OrderState values."""
    s = str(status or "").strip().lower()
    return _STATUS_ALIASES.get(s, s)


class LiveOrderManager:
    def __init__(
        self,
        risk_gate: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
        poll_interval: float = 0.5,
    ) -> None:
        self._risk_gate = risk_gate
        self._poll_interval = poll_interval

    async def submit(
        self,
        broker: Broker,
        signal: Dict[str, Any],
        timeout_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """Submit and wait for a terminal state.

        Returns the final order state with ``status`` normalized. A working
        order (submitted/partial) is polled until filled, cancelled, expired
        or rejected; on timeout it is cancelled and the result has
        ``status="timeout"`` plus whatever ``filled_shares`` executed.
        """
        if self._risk_gate:
            err = self._risk_gate(signal)
            if err:
                return {"status": "rejected", "message": err}

        result = dict(await broker.submit_order_async(signal))
        status = normalize_status(result.get("status", ""))
        result["status"] = status

        if status not in ("submitted", "partial"):
            return result
        order_id = result.get("order_id")
        if not order_id:
            return result

        waited = await self._wait_fill(broker, order_id, signal.get("symbol"), timeout_seconds)
        if waited.get("status") in TERMINAL_STATUSES:
            return waited

        # Timed out — cancel the order to prevent phantom fills, then read
        # back what executed before the cancel.
        try:
            cancel_result = await broker.cancel_order_async(order_id, signal.get("symbol"))
            logger.warning(
                "Order %s timed out after %.1fs, cancel status=%s",
                order_id, timeout_seconds, cancel_result.get("status", "?"),
            )
        except Exception as e:
            logger.error(
                "Failed to cancel timed-out order %s: %s — MANUAL CHECK REQUIRED",
                order_id, e,
            )
        final = await self._query(broker, order_id, signal.get("symbol"))
        last = final if final.get("status") not in ("error", "timeout") else waited
        timeout_result: Dict[str, Any] = {
            "status": "timeout",
            "message": f"order {order_id} timed out after {timeout_seconds}s",
            "order_id": order_id,
            "cancel_requested": True,
            "final_status": last.get("status", ""),
        }
        for key in ("filled_shares", "fill_price", "commission"):
            if last.get(key) is not None:
                timeout_result[key] = last[key]
        return timeout_result

    async def _query(self, broker: Broker, order_id: str, symbol: Optional[str]) -> Dict[str, Any]:
        try:
            status = dict(await broker.get_order_status_async(order_id, symbol))
        except NotImplementedError:
            return {"status": "timeout", "order_id": order_id}
        except Exception as e:
            logger.warning("Order status query failed for %s: %s", order_id, e)
            return {"status": "error", "message": str(e), "order_id": order_id}
        status["status"] = normalize_status(status.get("status", ""))
        return status

    async def _wait_fill(
        self,
        broker: Broker,
        order_id: str,
        symbol: Optional[str],
        timeout_seconds: float,
    ) -> Dict[str, Any]:
        """Poll until a terminal status; query errors are retried until the deadline."""
        deadline = time.time() + timeout_seconds
        last: Dict[str, Any] = {"status": "timeout", "order_id": order_id}
        while time.time() < deadline:
            status = await self._query(broker, order_id, symbol)
            s = status.get("status", "")
            if s in TERMINAL_STATUSES:
                return status
            if s == "timeout" and "message" not in status:
                # Broker doesn't support status polling — can't wait, bail out
                logger.debug("get_order_status_async not implemented, returning timeout")
                return status
            if s != "error":
                last = status
            await asyncio.sleep(self._poll_interval)
        return {**last, "status": "timeout", "order_id": order_id}

    async def cancel(
        self, broker: Broker, order_id: str, symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            result = await broker.cancel_order_async(order_id, symbol)
            if normalize_status(result.get("status")) != "cancelled":
                logger.warning(
                    "Cancel order %s returned non-cancelled status: %s",
                    order_id, result.get("status", "?"),
                )
            return result
        except Exception as e:
            logger.error("Cancel order %s failed: %s", order_id, e)
            return {"status": "error", "message": str(e), "order_id": order_id}

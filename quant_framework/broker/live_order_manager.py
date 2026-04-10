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


class LiveOrderManager:
    def __init__(
        self,
        risk_gate: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    ) -> None:
        self._risk_gate = risk_gate

    async def submit(
        self,
        broker: Broker,
        signal: Dict[str, Any],
        timeout_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        if self._risk_gate:
            err = self._risk_gate(signal)
            if err:
                return {"status": "rejected", "message": err}

        result = await broker.submit_order_async(signal)
        status = result.get("status", "")

        if status in ("filled", "partial", "rejected", "error"):
            return result

        if status == "submitted":
            order_id = result.get("order_id")
            if order_id:
                waited = await self._wait_fill(
                    broker, order_id, signal.get("symbol"), timeout_seconds,
                )
                waited_status = waited.get("status", "")
                if waited_status in ("filled", "partial"):
                    return waited
                if waited_status in ("cancelled", "expired", "error"):
                    return waited
                # Timed out — cancel the order to prevent phantom fills
                try:
                    cancel_result = await broker.cancel_order_async(
                        order_id, signal.get("symbol"),
                    )
                    logger.warning(
                        "Order %s timed out after %.1fs, cancel status=%s",
                        order_id, timeout_seconds, cancel_result.get("status", "?"),
                    )
                except Exception as e:
                    logger.error(
                        "Failed to cancel timed-out order %s: %s — MANUAL CHECK REQUIRED",
                        order_id, e,
                    )
                return {
                    "status": "timeout",
                    "message": f"order {order_id} timed out after {timeout_seconds}s",
                    "order_id": order_id,
                }
        return result

    async def _wait_fill(
        self,
        broker: Broker,
        order_id: str,
        symbol: Optional[str],
        timeout_seconds: float,
    ) -> Dict[str, Any]:
        deadline = time.time() + timeout_seconds
        poll_interval = 0.5
        while time.time() < deadline:
            try:
                status = await broker.get_order_status_async(order_id, symbol)
            except NotImplementedError:
                # Broker doesn't support status polling — can't wait, bail out
                logger.debug("get_order_status_async not implemented, returning timeout")
                return {"status": "timeout", "order_id": order_id}
            except Exception as e:
                logger.warning("Order status query failed for %s: %s", order_id, e)
                status = {"status": "error", "message": str(e)}

            s = str(status.get("status", "")).lower()
            if s in ("filled", "partial", "cancelled", "expired", "error"):
                return status
            await asyncio.sleep(poll_interval)
        return {"status": "timeout", "order_id": order_id}

    async def cancel(
        self, broker: Broker, order_id: str, symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            result = await broker.cancel_order_async(order_id, symbol)
            if result.get("status") != "cancelled":
                logger.warning(
                    "Cancel order %s returned non-cancelled status: %s",
                    order_id, result.get("status", "?"),
                )
            return result
        except Exception as e:
            logger.error("Cancel order %s failed: %s", order_id, e)
            return {"status": "error", "message": str(e), "order_id": order_id}

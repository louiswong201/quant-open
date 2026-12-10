"""Order lifecycle: exchange status spellings, timeouts that keep partial
fills, and submits that time out without creating a second order."""

from __future__ import annotations

import asyncio
import time

import pytest

from quant_framework.broker.live_order_manager import LiveOrderManager, normalize_status

from .test_live_safety_binance import MockBinance, _broker


@pytest.mark.parametrize("raw,expected", [
    ("CANCELED", "cancelled"),
    ("canceled", "cancelled"),
    ("PARTIALLY_FILLED", "partial"),
    ("partially_filled", "partial"),
    ("NEW", "submitted"),
    ("EXPIRED", "expired"),
    ("FILLED", "filled"),
])
def test_normalize_status(raw, expected):
    assert normalize_status(raw) == expected


class _FakeBroker:
    def __init__(self, statuses):
        self._statuses = list(statuses)
        self.cancelled = []

    async def submit_order_async(self, signal):
        return {"status": "submitted", "order_id": "42"}

    async def get_order_status_async(self, order_id, symbol=None):
        return self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]

    async def cancel_order_async(self, order_id, symbol=None):
        self.cancelled.append(order_id)
        return {"status": "canceled", "order_id": order_id}


def test_cancelled_order_returns_promptly():
    broker = _FakeBroker([{"status": "new"}, {"status": "canceled", "order_id": "42"}])
    mgr = LiveOrderManager(poll_interval=0.01)
    t0 = time.perf_counter()
    res = asyncio.run(mgr.submit(broker, {"symbol": "BTCUSDT", "action": "buy", "shares": 1}, timeout_seconds=2.0))
    assert res["status"] == "cancelled"
    assert time.perf_counter() - t0 < 1.0


def test_timeout_reports_partial_fill_and_cancels():
    partial = {"status": "partially_filled", "order_id": "42", "filled_shares": 0.4, "fill_price": 100.0}
    broker = _FakeBroker([partial])
    mgr = LiveOrderManager(poll_interval=0.01)
    res = asyncio.run(mgr.submit(broker, {"symbol": "BTCUSDT", "action": "buy", "shares": 1}, timeout_seconds=0.1))
    assert res["status"] == "timeout"
    assert res["filled_shares"] == pytest.approx(0.4)
    assert res["cancel_requested"] is True
    assert broker.cancelled == ["42"]


def test_submit_timeout_finds_the_order_instead_of_duplicating_it():
    async def go():
        mock = MockBinance()
        mock.post_delay = 1.0
        await mock.start()
        b = await _broker(mock, total_timeout=0.3)
        try:
            await b._load_exchange_info()
            signal = {"action": "buy", "symbol": "BTCUSDT", "shares": 0.01, "client_order_id": "qf-intent-1"}
            first = await b.submit_order_async(dict(signal))
            await asyncio.sleep(1.2)
            again = await b.submit_order_async(dict(signal))
        finally:
            await b._session.close()
            await mock.stop()
        return mock, first, again

    mock, first, again = asyncio.run(go())
    posts = [r for r in mock.requests if r["path"] == "/fapi/v1/order" and r["method"] == "POST"]
    assert len(posts) == 1
    assert len(mock.orders) == 1
    assert first["status"] in ("submitted", "unknown")
    assert again["status"] == "submitted"
    assert again.get("client_order_id") == "qf-intent-1"

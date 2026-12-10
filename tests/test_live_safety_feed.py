"""REST history keeps closed klines only; a dead feed surfaces as an error."""

from __future__ import annotations

import asyncio

import pytest

from quant_framework.live.price_feed import FeedDeadError, PriceFeedManager, _closed_klines


def _kline(open_ms, close_ms, close=100.0):
    return [open_ms, "100", "101", "99", str(close), "10", close_ms, "0", 0, "0", "0", "0"]


def test_closed_klines_drop_the_forming_candle():
    now = 10_000_000.0
    rows = [_kline(0, 59_999), _kline(60_000, 119_999), _kline(9_960_000, 10_019_999)]
    assert _closed_klines(rows, now_ms=now) == rows[:2]


def test_closed_klines_without_close_time_drop_the_last_row():
    rows = [[0, "1", "1", "1", "1", "1"], [1, "1", "1", "1", "1", "1"]]
    assert _closed_klines(rows) == rows[:1]
    assert _closed_klines({"code": -1121}) == []


class _DeadFeed:
    _tick_callbacks: list = []
    _bar_callbacks: list = []

    async def run(self):
        raise RuntimeError("FEED DEAD: exceeded 20 reconnect attempts")


def test_feed_manager_raises_when_a_feed_dies():
    mgr = PriceFeedManager()
    mgr._multi_tf_feeds["BTCUSDT"] = _DeadFeed()
    with pytest.raises(FeedDeadError):
        asyncio.run(mgr.run())

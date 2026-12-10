"""SIGTERM must not freeze the event loop, and must flatten before the journal closes."""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import time

import pandas as pd
import pytest

from quant_framework.broker.paper import PaperBroker
from quant_framework.live.risk import RiskManagedBroker
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner


class StubFeed:
    symbols = ["BTC"]

    def __init__(self):
        self._stop = asyncio.Event()
        self.started = asyncio.Event()

    async def start_all(self, lookback=200):
        pass

    def get_window(self, *a, **k):
        return pd.DataFrame()

    def on_bar(self, cb):
        pass

    def on_tick(self, cb):
        pass

    def get_latest_prices(self):
        return {"BTC": 100.0}

    async def run(self):
        self.started.set()
        await self._stop.wait()

    async def stop_all(self):
        self._stop.set()


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="POSIX signals")
def test_sigterm_flattens_quickly_without_freezing_the_loop(tmp_path):
    db = str(tmp_path / "j.db")
    paper = PaperBroker(initial_cash=100_000.0, allow_fractional=True)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 10, "price": 100.0})
    feed = StubFeed()
    runner = TradingRunner(feed=feed, broker=RiskManagedBroker(paper), journal=TradeJournal(db), strategies={})
    gaps = []

    async def heartbeat():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.05)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    async def main():
        hb = asyncio.create_task(heartbeat())
        run = asyncio.create_task(runner.run())
        await asyncio.wait_for(feed.started.wait(), timeout=5)
        t0 = time.monotonic()
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(run, timeout=60)
        hb.cancel()
        return time.monotonic() - t0

    elapsed = asyncio.run(main())
    assert elapsed < 5.0
    assert max(gaps, default=0.0) < 2.0
    assert paper.get_positions() == {}
    rows = sqlite3.connect(db).execute("SELECT strategy, shares FROM trades").fetchall()
    assert rows == [("kill_switch", 10.0)]

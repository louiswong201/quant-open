"""Gap halt is visible in health, latched, and recoverable; reconciler halt latches."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_framework.broker.base import Broker
from quant_framework.broker.paper import PaperBroker
from quant_framework.broker.reconciler import PositionReconciler
from quant_framework.live.price_feed import BarEvent, PriceFeedManager
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner

# Recent bars so get_health()'s age check does not fail on a historical clock.
T0 = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=9)
M = timedelta(minutes=1)


def _bar(k: int, symbol: str = "BTCUSDT", interval: str = "1m") -> BarEvent:
    return BarEvent(symbol, T0 + k * M, 1, 1, 1, 1, 1, interval)


def _minutes(timestamps):
    return [int((ts - T0).total_seconds() // 60) for ts in timestamps]


class _FakeMulti:
    _tick_callbacks: list = []
    _bar_callbacks: list = []

    def __init__(self, minutes):
        self._minutes = list(minutes)

    async def run(self):
        for k in self._minutes:
            bar = _bar(k)
            for cb in self._bar_callbacks:
                await cb(bar)


class _RecordingAlert:
    def __init__(self):
        self.sent = []

    async def send(self, level, title, body):
        self.sent.append((level, title, body))


class _StubFeed:
    symbols = ["BTCUSDT"]

    def __init__(self):
        self._halted = False

    def is_halted(self, symbol=None):
        return self._halted

    def get_health(self):
        return {
            "feed_healthy": not self._halted,
            "halted": self._halted,
            "feeds": {"BTCUSDT": {"healthy": not self._halted, "halted": self._halted}},
        }

    def get_latest_prices(self):
        return {"BTCUSDT": 100.0}

    def get_window(self, *a, **k):
        return pd.DataFrame()


def _run_gap_sequence(minutes):
    mgr = PriceFeedManager(interval="1m")
    got = []
    mgr.on_bar(lambda b: got.append(b.timestamp))
    mgr._multi_tf_feeds["BTCUSDT"] = _FakeMulti(minutes)
    asyncio.run(mgr.run())
    return mgr, got


def test_gap_halt_is_reported_unhealthy_and_does_not_auto_clear():
    mgr, got = _run_gap_sequence((0, 1, 2, 6, 7, 8, 9))
    assert _minutes(got) == [0, 1, 2]
    health = mgr.get_health()
    metrics = mgr.get_metrics()
    assert health["halted"] is True
    assert health["feed_healthy"] is False
    assert health["feeds"]["BTCUSDT:1m"]["halted"] is True
    assert health["feeds"]["BTCUSDT:1m"]["healthy"] is False
    assert metrics["feed"]["BTCUSDT:1m"]["halted"] is True
    assert mgr.is_halted("BTCUSDT") is True
    # Later contiguous bars must not silently resume dispatch.
    assert mgr._feed_state["BTCUSDT:1m"]["halted"] is True


def test_operator_clear_halt_resumes_dispatch():
    mgr = PriceFeedManager(interval="1m")
    got = []
    mgr.on_bar(lambda b: got.append(b.timestamp))

    class _TwoPhase(_FakeMulti):
        async def run(self):
            for k in (0, 1, 2, 6, 7):
                bar = _bar(k)
                for cb in self._bar_callbacks:
                    await cb(bar)
            await mgr.clear_halt("BTCUSDT", "1m")
            for k in (8, 9):
                bar = _bar(k)
                for cb in self._bar_callbacks:
                    await cb(bar)

    mgr._multi_tf_feeds["BTCUSDT"] = _TwoPhase(())
    asyncio.run(mgr.run())
    minutes = _minutes(got)
    assert minutes[:3] == [0, 1, 2]
    assert 6 in minutes and 7 in minutes
    assert minutes[-2:] == [8, 9]
    health = mgr.get_health()
    assert health["halted"] is False
    assert health["feeds"]["BTCUSDT:1m"]["halted"] is False


def test_filling_the_gap_recovers_without_operator():
    mgr = PriceFeedManager(interval="1m")
    got = []
    mgr.on_bar(lambda b: got.append(b.timestamp))

    class _FillGap(_FakeMulti):
        async def run(self):
            for k in (0, 1, 2, 6, 7):
                bar = _bar(k)
                for cb in self._bar_callbacks:
                    await cb(bar)
            assert mgr.is_halted("BTCUSDT") is True
            # Backfill delivers the missing bars after the jump.
            for k in (3, 4, 5):
                bar = _bar(k)
                for cb in self._bar_callbacks:
                    await cb(bar)
            for k in (8, 9):
                bar = _bar(k)
                for cb in self._bar_callbacks:
                    await cb(bar)

    mgr._multi_tf_feeds["BTCUSDT"] = _FillGap(())
    asyncio.run(mgr.run())
    assert _minutes(got) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    health = mgr.get_health()
    assert health["halted"] is False
    assert health["feed_healthy"] is True


def test_reconnect_window_fill_does_not_drop_middle_bars():
    """REST merge writes holes into the window before those bars are ingested.

    Recovery must wait until the strategy has been given every missing bar.
    """
    from quant_framework.live.price_feed import BinanceCombinedFeed, _merge_window_with_klines

    mgr = PriceFeedManager(interval="1m")
    feed = BinanceCombinedFeed("BTCUSDT", ["1m"])
    got = []
    mgr.on_bar(lambda b: got.append(b.timestamp))
    mgr._multi_tf_feeds["BTCUSDT"] = feed

    async def go():
        async def ingest(minutes):
            for k in minutes:
                bar = _bar(k)
                key = f"{bar.symbol}:{bar.interval}"
                state = mgr._feed_state.setdefault(
                    key, mgr._blank_state(interval="1m", symbol=bar.symbol),
                )
                await mgr._ingest_bar(key, state, bar)

        await ingest((0, 1, 2, 6, 7))
        assert mgr.is_halted("BTCUSDT") is True
        for k in (0, 1, 2, 6, 7):
            feed._windows["1m"].append(_bar(k))
        klines = []
        for k in range(0, 10):
            ts = int((T0 + k * M).timestamp() * 1000)
            klines.append([ts, 1, 1, 1, 1, 1, ts + 59_999])
        added = _merge_window_with_klines(feed._windows["1m"], "BTCUSDT", "1m", klines)
        assert [int((b.timestamp - T0).total_seconds() // 60) for b in added] == [3, 4, 5, 8, 9]
        for bar in added:
            key = f"{bar.symbol}:{bar.interval}"
            await mgr._ingest_bar(key, mgr._feed_state[key], bar)

    asyncio.run(go())
    assert _minutes(got) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert mgr.is_halted("BTCUSDT") is False
    assert mgr.get_health()["feed_healthy"] is True


def test_recover_if_gap_filled_refuses_while_hole_remains():
    mgr, _got = _run_gap_sequence((0, 1, 2, 6))
    recovered = asyncio.run(mgr.recover_if_gap_filled("BTCUSDT", "1m"))
    assert recovered == 0
    assert mgr.is_halted("BTCUSDT") is True
    assert mgr.get_health()["feed_healthy"] is False


def test_runner_health_and_opens_see_feed_halt(tmp_path):
    feed = _StubFeed()
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    journal = TradeJournal(str(tmp_path / "j.db"))
    runner = TradingRunner(feed=feed, broker=paper, journal=journal, strategies={})
    runner._running = True
    feed._halted = True
    health = runner.get_health()
    opened = asyncio.run(runner._submit_signal({
        "action": "buy", "symbol": "BTCUSDT", "shares": 1, "price": 100.0, "intent": "open",
    }))
    paper.submit_order({"action": "buy", "symbol": "BTCUSDT", "shares": 2, "price": 100.0})
    closed = asyncio.run(runner._submit_signal({
        "action": "sell", "symbol": "BTCUSDT", "shares": 2, "price": 100.0,
        "intent": "close", "reduce_only": True,
    }))
    journal.close()
    assert health["feed_healthy"] is False
    assert health["halted"] is True
    assert health["feed_halted"] is True
    assert runner.get_metrics()["feed_halted"] is True
    assert opened["status"] == "rejected" and opened["reason"] == "feed_halt"
    assert closed["status"] == "filled"
    assert paper.get_positions() == {}


def test_runner_alerts_on_feed_halt(tmp_path):
    feed = PriceFeedManager(interval="1m")
    paper = PaperBroker(initial_cash=100_000.0, allow_fractional=True)
    journal = TradeJournal(str(tmp_path / "j.db"))
    alert = _RecordingAlert()
    runner = TradingRunner(
        feed=feed, broker=paper, journal=journal, strategies={}, alert_manager=alert,
    )

    async def _go():
        runner._loop = asyncio.get_running_loop()
        feed.on_halt(runner._on_feed_halt)
        feed._multi_tf_feeds["BTCUSDT"] = _FakeMulti((0, 1, 2, 6))
        await feed.run()
        await asyncio.sleep(0)
        pending = [t for t in runner._background_tasks if not t.done()]
        if pending:
            await asyncio.gather(*pending)

    asyncio.run(_go())
    journal.close()
    assert runner.get_health()["feed_halted"] is True
    assert alert.sent and alert.sent[0][0] == "CRITICAL"
    assert "HALT" in alert.sent[0][1]


class _BinanceLike(Broker):
    """sync_positions() replaces the local book with exchange data."""

    def __init__(self, internal, exchange):
        self._positions = dict(internal)
        self.exchange = dict(exchange)

    async def sync_positions(self):
        self._positions = dict(self.exchange)
        return dict(self._positions)

    async def sync_balance(self):
        return {"cash": 0.0}

    def submit_order(self, signal):
        return {}

    def get_positions(self):
        return dict(self._positions)

    def get_cash(self):
        return 0.0


def test_reconciler_halt_latches_across_later_reconciles():
    broker = _BinanceLike(internal={"BTCUSDT": 1.0}, exchange={"BTCUSDT": 0.0})
    recon = PositionReconciler(broker)

    async def _go():
        await recon.reconcile()
        assert recon.is_halted is True
        await recon.reconcile()
        await recon.reconcile()
        still = recon.is_halted
        refused = await recon.recover_if_aligned()
        broker.exchange = {"BTCUSDT": 1.0}
        recovered = await recon.recover_if_aligned()
        return still, refused, recovered

    still, refused, recovered = asyncio.run(_go())
    assert still is True
    assert refused is False
    assert recovered is True
    assert recon.is_halted is False


def test_reconciler_clear_halt_is_operator_override():
    broker = _BinanceLike(internal={"BTCUSDT": 1.0}, exchange={"BTCUSDT": 0.0})
    recon = PositionReconciler(broker)
    asyncio.run(recon.reconcile())
    assert recon.is_halted is True
    recon.clear_halt()
    assert recon.is_halted is False


def test_runner_health_reports_reconciler_halt(tmp_path):
    feed = _StubFeed()
    paper = PaperBroker(initial_cash=100_000.0, allow_fractional=True)
    journal = TradeJournal(str(tmp_path / "j.db"))
    broker = _BinanceLike(internal={"BTCUSDT": 1.0}, exchange={"BTCUSDT": 0.0})
    recon = PositionReconciler(broker)
    runner = TradingRunner(
        feed=feed, broker=paper, journal=journal, strategies={}, reconciler=recon,
    )
    asyncio.run(recon.reconcile())
    health = runner.get_health()
    journal.close()
    assert health["reconciler_halted"] is True
    assert health["halted"] is True

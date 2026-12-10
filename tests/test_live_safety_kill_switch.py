"""Kill switch: must flatten, verify, wait for in-flight orders and allow retries."""

from __future__ import annotations

import asyncio
import functools

import pandas as pd
import pytest

import quant_framework.live.trading_runner as trading_runner_mod
from quant_framework.broker.paper import PaperBroker
from quant_framework.live.kill_switch import KillSwitch
from quant_framework.live.risk import CircuitBreaker, RiskConfig, RiskGate, RiskManagedBroker
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner


class StubFeed:
    symbols = ["BTC"]

    def get_latest_prices(self):
        return {"BTC": 100.0}

    def get_window(self, *a, **k):
        return pd.DataFrame()


def make(tmp_path, paper, risk_cfg=None):
    risk_cfg = risk_cfg or RiskConfig(allow_short=True)
    cb = CircuitBreaker(risk_cfg, initial_capital=100_000.0)
    rmb = RiskManagedBroker(broker=paper, risk_gate=RiskGate(risk_cfg), circuit_breaker=cb)
    runner = TradingRunner(feed=StubFeed(), broker=rmb, journal=TradeJournal(str(tmp_path / "j.db")), strategies={})
    return runner, cb


def test_kill_switch_flattens_paper_broker_without_price_callback(tmp_path):
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 90.0})
    runner, cb = make(tmp_path, paper)
    runner._entry_prices["BTC"] = (90.0, 100.0)
    res = asyncio.run(runner._activate_kill_switch("operator panic"))
    trades = runner._journal.get_trades(limit=5)
    runner._journal.close()
    assert res["status"] == "triggered"
    assert paper.get_positions() == {}
    assert cb.is_tripped
    assert list(trades["strategy"]) == ["kill_switch"]
    assert trades["pnl"].iloc[0] == pytest.approx(1_000.0)


class FlakyPaper(PaperBroker):
    def __init__(self, *a, failures=3, **k):
        super().__init__(*a, **k)
        self.failures = failures

    def submit_order(self, signal):
        if signal.get("strategy") == "kill_switch" and self.failures > 0:
            self.failures -= 1
            return {"status": "rejected", "message": "exchange busy"}
        return super().submit_order(signal)


def test_kill_switch_can_be_retried_until_flat(tmp_path, monkeypatch):
    monkeypatch.setattr(trading_runner_mod, "KillSwitch", functools.partial(KillSwitch, retry_delay=0.0))
    paper = FlakyPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True, failures=3)
    paper.submit_order({"action": "sell", "symbol": "BTC", "shares": 100, "price": 100.0})
    runner, cb = make(tmp_path, paper)

    async def go():
        first = await runner._activate_kill_switch("halt")
        state = runner._build_state_minimal()
        second = await runner._activate_kill_switch("retry")
        third = await runner._activate_kill_switch("again")
        return first, state, second, third

    first, state, second, third = asyncio.run(go())
    runner._journal.close()
    assert first["status"] == "error" and first["unflattened"] == {"BTC": -100.0}
    assert state["kill_switch_unflattened"] == {"BTC": -100.0}
    assert second["status"] == "triggered"
    assert paper.get_positions() == {}
    assert third["status"] == "already_triggered"


def test_kill_switch_waits_for_inflight_orders(tmp_path):
    class SlowPaper(PaperBroker):
        async def submit_order_async(self, signal):
            if signal.get("strategy") == "bar":
                await asyncio.sleep(0.3)
            return self.submit_order({**signal, "price": signal.get("price") or 100.0})

    paper = SlowPaper(initial_cash=1_000_000.0, allow_short=True, allow_fractional=True)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 100.0})
    runner, cb = make(tmp_path, paper)

    async def go():
        bar_order = asyncio.create_task(runner._submit_signal(
            {"action": "buy", "symbol": "BTC", "shares": 50, "price": 100.0, "strategy": "bar"}))
        await asyncio.sleep(0.05)
        ks = await runner._activate_kill_switch("halt")
        await bar_order
        late = await runner._submit_signal({"action": "buy", "symbol": "BTC", "shares": 1, "price": 100.0})
        return ks, late

    ks, late = asyncio.run(go())
    runner._journal.close()
    assert ks["status"] == "triggered"
    assert late["status"] == "rejected"
    assert paper.get_positions() == {}


class HalfFillPaper(PaperBroker):
    """Exchange that fills only half of each close."""

    def __init__(self, *a, half_fills=99, **k):
        super().__init__(*a, **k)
        self.half_fills = half_fills

    async def sync_positions(self):
        return self.get_positions()

    async def submit_order_async(self, signal):
        if self.half_fills > 0:
            self.half_fills -= 1
            signal = {**signal, "shares": signal["shares"] / 2}
        return self.submit_order({**signal, "price": 100.0})


def test_flatten_all_closes_partial_fills_in_later_rounds():
    p = HalfFillPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True, half_fills=1)
    p.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 100.0})
    ks = KillSwitch(p)
    asyncio.run(ks.flatten_all("x"))
    assert p.get_positions() == {}
    assert not ks.has_unflattened


def test_flatten_all_reports_actual_remaining_quantity():
    p = HalfFillPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    p.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 100.0})
    ks = KillSwitch(p)
    with pytest.raises(RuntimeError):
        asyncio.run(ks.flatten_all("x"))
    remaining = p.get_positions()["BTC"]
    assert 0 < remaining < 50
    assert ks.has_unflattened
    assert getattr(ks, "_unflattened_positions") == {"BTC": pytest.approx(remaining)}


def test_flatten_on_trip_closes_positions(tmp_path):
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 100.0})
    risk_cfg = RiskConfig(allow_short=True, max_daily_loss_pct=0.01, flatten_on_trip=True)
    runner, cb = make(tmp_path, paper, risk_cfg)

    async def go():
        runner._loop = asyncio.get_running_loop()
        runner._running = True
        runner._record_pnl_to_broker(-2_000.0)
        for _ in range(100):
            await asyncio.sleep(0.01)
            if not paper.get_positions():
                break

    asyncio.run(go())
    runner._journal.close()
    assert cb.is_tripped
    assert paper.get_positions() == {}
    assert runner.get_health()["kill_switch_active"] is True

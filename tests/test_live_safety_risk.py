"""Risk gate and circuit breaker: risk-reducing orders must always get through."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pandas as pd
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.broker.paper import PaperBroker
from quant_framework.live.price_feed import TickEvent
from quant_framework.live.risk import CircuitBreaker, RiskConfig, RiskGate, RiskManagedBroker
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner


class StubFeed:
    symbols = ["BTC"]

    def get_latest_prices(self):
        return {"BTC": 100.0}

    def get_window(self, *a, **k):
        return pd.DataFrame()


def test_risk_gate_allows_short_cover_without_cash():
    gate = RiskGate(RiskConfig(allow_short=True))
    msg = gate.validate({"action": "buy", "symbol": "BTC", "shares": 100, "price": 120.0},
                        cash=500.0, positions={"BTC": -100})
    assert msg is None


def test_risk_gate_requires_margin_for_new_shorts():
    gate = RiskGate(RiskConfig(allow_short=True))
    assert gate.validate({"action": "sell", "symbol": "BTC", "shares": 100, "price": 100.0},
                         cash=1_000.0, positions={}, leverage=5) is not None
    assert gate.validate({"action": "sell", "symbol": "BTC", "shares": 100, "price": 100.0},
                         cash=2_000.0, positions={}, leverage=5) is None


def test_risk_gate_does_not_apply_order_limits_to_closes():
    gate = RiskGate(RiskConfig(allow_short=True, max_order_notional=1_000.0))
    assert gate.validate({"action": "sell", "symbol": "BTC", "shares": 50, "price": 100.0},
                         cash=0.0, positions={"BTC": 50}) is None
    assert gate.validate({"action": "sell", "symbol": "BTC", "shares": 70, "price": 100.0},
                         cash=0.0, positions={"BTC": 50}) is not None


def _tripped_broker(initial_positions):
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    for sym, qty in initial_positions.items():
        paper.submit_order({"action": "buy" if qty > 0 else "sell", "symbol": sym, "shares": abs(qty), "price": 100.0})
    cb = CircuitBreaker(RiskConfig(allow_short=True), initial_capital=100_000.0)
    rmb = RiskManagedBroker(broker=paper, risk_gate=RiskGate(RiskConfig(allow_short=True)), circuit_breaker=cb)
    cb.trip("test trip")
    return paper, rmb, cb


def test_tripped_breaker_still_accepts_risk_reducing_orders():
    paper, rmb, cb = _tripped_broker({"BTC": 100, "ETH": -50})
    assert rmb.submit_order({"action": "buy", "symbol": "BTC", "shares": 1, "price": 100.0})["status"] == "rejected"
    assert rmb.submit_order({"action": "sell", "symbol": "BTC", "shares": 150, "price": 100.0})["status"] == "rejected"
    assert rmb.submit_order({"action": "sell", "symbol": "BTC", "shares": 100, "price": 95.0})["status"] == "filled"
    res = asyncio.run(rmb.submit_order_async({"action": "buy", "symbol": "ETH", "shares": 50, "price": 105.0,
                                              "reduce_only": True}))
    assert res["status"] == "filled"
    assert paper.get_positions() == {}
    assert cb.is_tripped


def test_tick_stop_loss_executes_after_breaker_trip(tmp_path):
    cfg = BacktestConfig.crypto(leverage=1.0, interval="1h", stop_loss_pct=0.05)
    paper, rmb, cb = _tripped_broker({"BTC": 100})
    runner = TradingRunner(feed=StubFeed(), broker=rmb, journal=TradeJournal(str(tmp_path / "j.db")),
                           strategies={}, bt_config=cfg)
    runner._running = True
    runner._entry_prices["BTC"] = (100.0, 100.0)
    asyncio.run(runner._on_tick(TickEvent("BTC", datetime.now(timezone.utc), 94.0, 100.0, 94.0)))
    runner._journal.close()
    assert paper.get_positions() == {}

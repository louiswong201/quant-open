"""TradingRunner sizing, side-aware orders and PnL booking."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.broker.base import Broker
from quant_framework.broker.paper import PaperBroker
from quant_framework.live.price_feed import BarEvent, TickEvent
from quant_framework.live.risk import CircuitBreaker, RiskConfig, RiskGate, RiskManagedBroker
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner

T0 = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)


class RecordingPaper(PaperBroker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sent = []

    def submit_order(self, signal):
        self.sent.append(dict(signal))
        return super().submit_order(signal)


class ScriptedAdapter:
    name = "scripted"

    def __init__(self):
        self.queue = []
        self._pos = 0

    def generate_signal(self, window, symbol, arrays=None):
        return self.queue.pop(0) if self.queue else None

    def get_position(self):
        return self._pos

    def set_position(self, p):
        self._pos = p


class StubFeed:
    def __init__(self, symbol, price):
        self.symbols = [symbol]
        self.symbol = symbol
        self.price = price

    def get_latest_prices(self):
        return {self.symbol: self.price}

    def get_window(self, symbol, interval=None):
        n = 5
        return pd.DataFrame({"open": [self.price] * n, "high": [self.price] * n, "low": [self.price] * n,
                             "close": [self.price] * n, "volume": [1.0] * n})

    def get_arrays(self, symbol, interval=None):
        w = self.get_window(symbol)
        return {c: w[c].to_numpy(dtype=float) for c in w.columns}


def make_runner(tmp_path, broker, *, symbol="BTC", price=100.0, cfg=None, pct=0.05, cb=None, risk_cfg=None,
                wrap=True):
    feed = StubFeed(symbol, price)
    adapter = ScriptedAdapter()
    if wrap:
        broker = RiskManagedBroker(broker=broker, risk_gate=RiskGate(risk_cfg or RiskConfig(allow_short=True)),
                                   circuit_breaker=cb)
    journal = TradeJournal(str(tmp_path / "j.db"))
    runner = TradingRunner(feed=feed, broker=broker, journal=journal, strategies={symbol: adapter},
                           bt_config=cfg, position_size_pct=pct)
    runner._running = True
    return runner, feed, adapter, journal


def bar(symbol, price, i):
    return BarEvent(symbol, T0 + timedelta(hours=i), price, price, price, price, 1.0, "1h")


@pytest.mark.parametrize("leverage", [1.0, 3.0, 5.0])
def test_position_size_pct_is_honored_with_bt_config(tmp_path, leverage):
    cfg = BacktestConfig.crypto(leverage=leverage, interval="1h")
    paper = PaperBroker.from_backtest_config(cfg, initial_cash=100_000.0)
    runner, *_rest, journal = make_runner(tmp_path, paper, cfg=cfg, pct=0.05, price=50_000.0)
    shares = runner._calc_shares({"action": "buy", "intent": "open", "symbol": "BTC", "price": 50_000.0})
    journal.close()
    assert shares * 50_000.0 == pytest.approx(100_000.0 * 0.05 * leverage)


def test_reverse_closes_exact_held_quantity_with_reduce_only_then_opens(tmp_path):
    paper = RecordingPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True, leverage=3)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 10, "price": 100.0})
    paper.sent.clear()
    runner, feed, adapter, journal = make_runner(tmp_path, paper, cfg=BacktestConfig.crypto(leverage=3, interval="1h"))
    runner._entry_prices["BTC"] = (100.0, 10.0)
    adapter.queue = [{"action": "sell", "intent": "reverse", "symbol": "BTC", "price": 100.0}]
    asyncio.run(runner._on_bar(bar("BTC", 100.0, 0)))
    journal.close()
    assert len(paper.sent) == 2
    assert paper.sent[0]["action"] == "sell" and paper.sent[0]["shares"] == 10 and paper.sent[0]["reduce_only"]
    assert paper.sent[1]["action"] == "sell" and not paper.sent[1].get("reduce_only")
    target = 100_000.0 * 0.05 * 3 / 100.0
    assert paper.get_positions()["BTC"] == pytest.approx(-target)


def test_close_signal_is_side_aware(tmp_path):
    paper = RecordingPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    paper.submit_order({"action": "sell", "symbol": "BTC", "shares": 10, "price": 100.0})
    paper.sent.clear()
    runner, feed, adapter, journal = make_runner(tmp_path, paper)
    adapter.queue = [{"action": "sell", "intent": "close", "symbol": "BTC", "price": 100.0}]
    asyncio.run(runner._on_bar(bar("BTC", 100.0, 0)))
    journal.close()
    assert [(o["action"], o["shares"], bool(o.get("reduce_only"))) for o in paper.sent] == [("buy", 10, True)]
    assert paper.get_positions() == {}


def test_reversal_realizes_pnl_only_on_closed_quantity(tmp_path):
    cb = CircuitBreaker(RiskConfig(allow_short=True), initial_capital=100_000.0)
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    runner, feed, adapter, journal = make_runner(tmp_path, paper, cb=cb)
    adapter.queue = [{"action": "sell", "intent": "open", "symbol": "BTC", "price": 100.0}]
    asyncio.run(runner._on_bar(bar("BTC", 100.0, 0)))
    held = paper.get_positions()["BTC"]
    feed.price = 110.0
    adapter.queue = [{"action": "buy", "intent": "reverse", "symbol": "BTC", "price": 110.0}]
    asyncio.run(runner._on_bar(bar("BTC", 110.0, 1)))
    trades = journal.get_trades(limit=10)
    journal.close()
    assert trades["pnl"].sum() == pytest.approx(held * 10.0)
    assert cb.summary()["daily_pnl"] == pytest.approx(held * 10.0)
    assert runner._entry_prices["BTC"][0] == pytest.approx(110.0)


def test_update_entry_price_reversal_counts_closed_part_only(tmp_path):
    paper = PaperBroker(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    runner, *_rest, journal = make_runner(tmp_path, paper)
    paper.submit_order({"action": "sell", "symbol": "BTC", "shares": 10, "price": 100.0})
    runner._update_entry_price("BTC", 100.0, 10, "sell")
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 20, "price": 110.0})
    pnl = runner._update_entry_price("BTC", 110.0, 20, "buy")
    journal.close()
    assert pnl == pytest.approx(-100.0)
    assert runner._entry_prices["BTC"] == (pytest.approx(110.0), pytest.approx(10.0))


class FuturesStub(Broker):
    """Exchange-style account: get_cash() is the wallet, positions are margined."""

    _allow_fractional = True

    def __init__(self):
        self.wallet = 10_000.0
        self.positions = {"ETH": 10.0}
        self.entry = {"ETH": 3_000.0}

    def submit_order(self, signal):
        return {"status": "rejected", "message": "stub"}

    def get_positions(self):
        return dict(self.positions)

    def get_cash(self):
        return self.wallet

    def get_equity(self, prices=None):
        prices = prices or {}
        return self.wallet + sum(q * (prices.get(s, self.entry[s]) - self.entry[s]) for s, q in self.positions.items())


def test_sizing_uses_futures_equity_not_wallet_plus_notional(tmp_path):
    broker = FuturesStub()
    feed_price = 60_000.0
    runner, feed, *_rest, journal = make_runner(tmp_path, broker, price=feed_price, pct=0.05, wrap=False)
    feed.get_latest_prices = lambda: {"BTC": feed_price, "ETH": 3_000.0}
    runner._symbol_size_overrides["BTC"] = 0.05
    shares = runner._calc_shares({"action": "buy", "intent": "open", "symbol": "BTC", "price": feed_price})
    journal.close()
    assert shares * feed_price == pytest.approx(10_000.0 * 0.05)


def test_fractional_flag_is_read_from_inner_broker(tmp_path):
    paper = PaperBroker(initial_cash=100_000.0, allow_fractional=True)
    runner, *_rest, journal = make_runner(tmp_path, paper, price=100_000.0, pct=0.05)
    shares = runner._calc_shares({"action": "buy", "intent": "open", "symbol": "BTC", "price": 100_000.0})
    journal.close()
    assert shares == pytest.approx(0.05)


class PartialFillPaper(PaperBroker):
    """Fills only part of each order, like an exchange order that is cancelled after a partial fill."""

    def __init__(self, *a, fill_ratio=0.4, **k):
        super().__init__(*a, **k)
        self.fill_ratio = fill_ratio
        self.sent = []

    def submit_order(self, signal):
        self.sent.append(dict(signal))
        part = dict(signal, shares=float(signal["shares"]) * self.fill_ratio)
        res = super().submit_order(part)
        if res["status"] == "filled":
            res["status"] = "partial"
        return res


def test_partial_fill_is_booked_and_blocks_the_opening_leg(tmp_path):
    paper = PartialFillPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    PaperBroker.submit_order(paper, {"action": "buy", "symbol": "BTC", "shares": 10, "price": 100.0})
    runner, feed, adapter, journal = make_runner(tmp_path, paper)
    runner._entry_prices["BTC"] = (100.0, 10.0)
    adapter.queue = [{"action": "sell", "intent": "reverse", "symbol": "BTC", "price": 100.0}]
    asyncio.run(runner._on_bar(bar("BTC", 100.0, 0)))
    trades = journal.get_trades(limit=10)
    journal.close()
    assert len(paper.sent) == 1
    assert list(trades["shares"]) == [pytest.approx(4.0)]
    assert runner._entry_prices["BTC"] == (pytest.approx(100.0), pytest.approx(6.0))


def test_tick_stop_loss_order_is_reduce_only(tmp_path):
    cfg = BacktestConfig.crypto(leverage=1.0, interval="1h", stop_loss_pct=0.05)
    paper = RecordingPaper(initial_cash=100_000.0, allow_short=True, allow_fractional=True)
    paper.submit_order({"action": "buy", "symbol": "BTC", "shares": 100, "price": 100.0})
    paper.sent.clear()
    runner, *_rest, journal = make_runner(tmp_path, paper, cfg=cfg)
    runner._entry_prices["BTC"] = (100.0, 100.0)
    asyncio.run(runner._on_tick(TickEvent("BTC", T0, 94.0, 100.0, 94.0)))
    journal.close()
    assert len(paper.sent) == 1 and paper.sent[0]["reduce_only"] and paper.sent[0]["action"] == "sell"
    assert paper.get_positions() == {}

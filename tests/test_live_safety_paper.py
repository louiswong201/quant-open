"""PaperBroker margin accounting: value conservation and margin limits."""

from __future__ import annotations

import random

import pytest

from quant_framework.broker.paper import PaperBroker


def _equity(broker: PaperBroker, prices):
    if hasattr(broker, "get_equity"):
        return broker.get_equity(prices)
    return broker.get_portfolio_value(prices)


@pytest.mark.parametrize("seed", range(8))
def test_equity_change_equals_cash_flows(seed):
    """Equity - initial == sum of trade cash flows + position value - fees + funding.

    The reference is pure cash-flow accounting (buys pay qty*price, sells
    receive it), independent of how the broker books entries or margin.
    """
    rng = random.Random(seed)
    leverage = rng.choice([1, 2, 3, 5, 10, 20])
    initial = 100_000.0
    b = PaperBroker(initial_cash=initial, allow_short=True, allow_fractional=True, leverage=leverage,
                    commission_pct_buy=0.0005, commission_pct_sell=0.0005,
                    slippage_bps_buy=2.0, slippage_bps_sell=2.0)
    prices = {"BTC": 50_000.0, "ETH": 3_000.0}
    flows = fees = funding = 0.0
    pos = {"BTC": 0.0, "ETH": 0.0}
    for _ in range(200):
        for s in prices:
            prices[s] *= 1.0 + rng.gauss(0.0, 0.01)
        sym = rng.choice(list(prices))
        if rng.random() < 0.1:
            funding += b.apply_funding(prices, funding_rate=rng.uniform(-0.001, 0.001))
            continue
        action = rng.choice(["buy", "sell"])
        if pos[sym] and rng.random() < 0.3:
            shares = abs(pos[sym]) * rng.choice([1.0, 2.0, 0.5])
            action = "sell" if pos[sym] > 0 else "buy"
        else:
            shares = rng.uniform(0.05, 2.0) * initial * leverage / prices[sym] / 4
        r = b.submit_order({"action": action, "symbol": sym, "shares": shares, "price": prices[sym]})
        if r["status"] != "filled":
            continue
        side = 1 if action == "buy" else -1
        flows -= side * r["filled_shares"] * r["fill_price"]
        fees += r["commission"]
        pos[sym] += side * r["filled_shares"]
        expected = flows + sum(pos[s] * prices[s] for s in prices) - fees + funding
        assert _equity(b, prices) - initial == pytest.approx(expected, abs=1e-6 * initial)
    assert b.get_positions() == pytest.approx({s: q for s, q in pos.items() if abs(q) > 1e-12})


@pytest.mark.parametrize("leverage", [1, 3, 5, 10])
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_flat_round_trip_at_same_price_loses_only_fees(leverage, action):
    b = PaperBroker(initial_cash=10_000.0, allow_short=True, allow_fractional=True, leverage=leverage,
                    commission_pct_buy=0.001, commission_pct_sell=0.001)
    qty = 10_000.0 * leverage * 0.9 / 100.0
    r1 = b.submit_order({"action": action, "symbol": "X", "shares": qty, "price": 100.0})
    back = "sell" if action == "buy" else "buy"
    r2 = b.submit_order({"action": back, "symbol": "X", "shares": qty, "price": 100.0})
    assert r1["status"] == r2["status"] == "filled"
    assert b.get_positions() == {}
    fees = r1["commission"] + r2["commission"]
    assert b.get_cash() == pytest.approx(10_000.0 - fees)
    assert _equity(b, {"X": 100.0}) == pytest.approx(10_000.0 - fees)


@pytest.mark.parametrize("action", ["buy", "sell"])
def test_orders_beyond_available_margin_are_rejected(action):
    b = PaperBroker(initial_cash=10_000.0, allow_short=True, allow_fractional=True, leverage=3)
    assert b.submit_order({"action": action, "symbol": "X", "shares": 310, "price": 100.0})["status"] == "rejected"
    assert b.submit_order({"action": action, "symbol": "X", "shares": 300, "price": 100.0})["status"] == "filled"
    assert b.get_cash() == pytest.approx(0.0, abs=1e-6)
    assert b.submit_order({"action": action, "symbol": "Y", "shares": 1, "price": 100.0})["status"] == "rejected"


def test_risk_reducing_orders_fill_even_without_free_margin():
    b = PaperBroker(initial_cash=10_000.0, allow_short=True, allow_fractional=True, leverage=5)
    assert b.submit_order({"action": "buy", "symbol": "X", "shares": 500, "price": 100.0})["status"] == "filled"
    b.update_marks({"X": 85.0})
    assert b.get_cash() < 0
    assert b.submit_order({"action": "buy", "symbol": "X", "shares": 1, "price": 85.0})["status"] == "rejected"
    r = b.submit_order({"action": "sell", "symbol": "X", "shares": 500, "price": 85.0})
    assert r["status"] == "filled"
    assert b.get_positions() == {}
    assert b.get_equity({}) == pytest.approx(10_000.0 - 500 * 15.0)


def test_reversal_books_close_and_open_legs():
    b = PaperBroker(initial_cash=10_000.0, allow_short=True, allow_fractional=True, leverage=2)
    b.submit_order({"action": "buy", "symbol": "X", "shares": 100, "price": 100.0})
    r = b.submit_order({"action": "sell", "symbol": "X", "shares": 150, "price": 110.0})
    assert r["status"] == "filled"
    assert b.get_positions() == {"X": pytest.approx(-50.0)}
    assert b.wallet_balance == pytest.approx(11_000.0)
    assert b.get_margin_used() == pytest.approx(50 * 110.0 / 2)
    assert b.get_equity({"X": 100.0}) == pytest.approx(11_000.0 + 50 * 10.0)


def test_journal_replay_uses_margin_accounting(tmp_path):
    from quant_framework.live.trade_journal import TradeJournal

    j = TradeJournal(str(tmp_path / "j.db"))
    j.record_trade("X", "buy", 300.0, 100.0, 1.0)
    j.record_trade("X", "sell", 300.0, 90.0, 1.0)
    j.record_trade("X", "sell", 100.0, 90.0, 1.0)
    st = j.get_latest_account_state(10_000.0, leverage=3)
    j.close()
    assert st["positions"] == {"X": pytest.approx(-100.0)}
    assert st["cash"] == pytest.approx(10_000.0 - 3_000.0 - 3.0 - 100 * 90.0 / 3)


def test_export_restore_round_trip_preserves_equity():
    b = PaperBroker(initial_cash=10_000.0, allow_short=True, allow_fractional=True, leverage=4)
    b.submit_order({"action": "sell", "symbol": "X", "shares": 200, "price": 100.0})
    b.submit_order({"action": "buy", "symbol": "Y", "shares": 10, "price": 1_000.0})
    prices = {"X": 93.0, "Y": 1_040.0}
    before = (b.get_equity(prices), b.get_cash())
    b2 = PaperBroker(allow_short=True, allow_fractional=True, leverage=4)
    b2.restore_state(**b.export_state())
    assert (b2.get_equity(prices), b2.get_cash()) == pytest.approx(before)
    b3 = PaperBroker(allow_short=True, allow_fractional=True, leverage=4)
    b3.restore_state(cash=before[1], positions=b.get_positions(), entry_prices=b.get_entry_prices(), marks=prices)
    assert b3.get_equity(prices) == pytest.approx(before[0])

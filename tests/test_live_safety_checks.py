"""Pre-trade checks never block exits; leverage is measured after the order;
the dashboard is not reachable unauthenticated; alert errors hide secrets."""

from __future__ import annotations

import asyncio
import logging

import pytest

from quant_framework.live.alerts import AlertManager
from quant_framework.risk.checks import (
    DailyLossCheck,
    LeverageCheck,
    PreTradeRiskManager,
    SelfTradeCheck,
)

PRICES = {"BTC": 100.0}


def _ctx(nav, positions):
    return dict(nav=nav, cash=nav, positions=positions, current_prices=PRICES)


def test_closing_after_opening_is_not_a_self_trade():
    ptm = PreTradeRiskManager()
    opened = ptm.validate({"action": "buy", "symbol": "BTC", "shares": 200, "price": 100.0}, **_ctx(100_000, {}))
    assert opened.passed
    closed = ptm.validate({"action": "sell", "symbol": "BTC", "shares": 200, "price": 100.0},
                          **_ctx(100_000, {"BTC": 200}))
    assert closed.passed, closed


@pytest.mark.parametrize("nav,positions,shares", [
    (80_000, {"BTC": 200}, 200),     # 20% drawdown: DrawdownCheck used to reject the exit
    (100_000, {"BTC": 950}, 950),    # 95%-of-NAV exit: FatFingerCheck used to reject it
    (100_000, {"BTC": 4000}, 2000),  # 4x -> 2x de-leveraging: LeverageCheck used to reject it
])
def test_risk_reducing_orders_pass_every_check(nav, positions, shares):
    ptm = PreTradeRiskManager()
    ptm.validate({"action": "buy", "symbol": "BTC", "shares": 1, "price": 100.0}, **_ctx(100_000, {}))
    res = ptm.validate({"action": "sell", "symbol": "BTC", "shares": shares, "price": 100.0}, **_ctx(nav, positions))
    assert res.passed, res


def test_leverage_is_checked_after_the_order():
    chk = LeverageCheck(max_leverage=3.0)
    res = chk.check({"action": "buy", "symbol": "BTC", "shares": 50_000, "price": 100.0},
                    positions={}, current_prices=PRICES, nav=100_000)
    assert not res.passed  # 0x -> 50x used to pass as "no positions"
    assert chk.check({"action": "buy", "symbol": "BTC", "shares": 2_000, "price": 100.0},
                     positions={}, current_prices=PRICES, nav=100_000).passed


def test_self_trade_check_compares_within_one_bar_only():
    chk = SelfTradeCheck()
    assert chk.check({"action": "buy", "symbol": "BTC"}, bar_index=1).passed
    assert not chk.check({"action": "sell", "symbol": "BTC"}, bar_index=1).passed
    assert chk.check({"action": "sell", "symbol": "BTC"}, bar_index=2).passed
    assert chk.check({"action": "buy", "symbol": "BTC"}).passed


def test_daily_loss_check_arms_without_a_date():
    chk = DailyLossCheck(max_daily_loss_pct=0.05)
    assert chk.check({"action": "buy"}, nav=100_000).passed
    assert not chk.check({"action": "buy"}, nav=80_000).passed


def test_dashboard_binds_localhost_and_refuses_open_bind_without_password():
    dash = pytest.importorskip("dash")
    from quant_framework.extras.dashboard.app import require_basic_auth, run_dashboard_thread

    import inspect
    assert inspect.signature(run_dashboard_thread).parameters["host"].default == "127.0.0.1"
    app = dash.Dash(__name__)
    with pytest.raises(ValueError):
        run_dashboard_thread(app, host="0.0.0.0", port=18999)

    protected = dash.Dash(__name__)
    protected.layout = dash.html.Div("x")
    require_basic_auth(protected, "admin", "s3cret")
    client = protected.server.test_client()
    assert client.post("/_dash-update-component", json={}).status_code == 401
    import base64
    hdr = {"Authorization": "Basic " + base64.b64encode(b"admin:s3cret").decode()}
    assert client.get("/", headers=hdr).status_code == 200


def test_alert_failure_log_hides_the_bot_token(caplog):
    mgr = AlertManager({"telegram_bot_token": "123456:SECRET-BOT-TOKEN", "telegram_chat_id": "1", "console": False})

    async def boom(level, title, body):
        raise RuntimeError("400 Bad Request, url='https://api.telegram.org/bot123456:SECRET-BOT-TOKEN/sendMessage'")

    mgr._send_telegram = boom
    with caplog.at_level(logging.WARNING, logger="quant_framework.live.alerts"):
        asyncio.run(mgr.send("CRITICAL", "t", "b"))
    assert "SECRET-BOT-TOKEN" not in caplog.text
    assert "***" in caplog.text

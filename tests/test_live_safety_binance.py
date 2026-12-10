"""Binance futures broker against a local aiohttp mock (127.0.0.1 only).

The mock verifies signatures the way Binance does: HMAC-SHA256 over the exact
``totalParams`` string received (raw query string + raw body).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac

import aiohttp
from aiohttp import web

from quant_framework.broker.binance_futures import BinanceFuturesBroker
from quant_framework.broker.credentials import CredentialManager

SECRET = "mock-secret"


class MockBinance:
    def __init__(self) -> None:
        self.requests = []
        self.orders = {}
        self.post_delay = 0.0
        self.order_status = "NEW"
        self.executed_qty = "0"
        self.position_amt = "0"
        self.entry_price = "0"
        self.wallet = "10000"
        self._runner = None
        self.base = ""

    def _verify(self, req: web.Request, body: str) -> bool:
        total = req.query_string + body
        if "&signature=" not in total and not total.startswith("signature="):
            return False
        payload, sig = total.rsplit("signature=", 1)
        payload = payload[:-1] if payload.endswith("&") else payload
        expected = hmac.new(SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)

    async def _handle(self, req: web.Request) -> web.Response:
        body = (await req.read()).decode()
        signed = "signature=" in req.query_string + body
        ok = self._verify(req, body) if signed else None
        params = dict(req.query)
        params.update(dict(x.split("=", 1) for x in body.split("&") if "=" in x))
        self.requests.append({"method": req.method, "path": req.path, "signed": signed, "valid": ok, "params": params})
        if signed and not ok:
            return web.json_response({"code": -1022, "msg": "Signature for this request is not valid."}, status=400)
        path = req.path
        if path == "/fapi/v1/exchangeInfo":
            filters = [{"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001", "maxQty": "1000"},
                       {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                       {"filterType": "MIN_NOTIONAL", "notional": "5"}]
            return web.json_response({"symbols": [
                {"symbol": "BTCUSDT", "status": "TRADING", "contractType": "PERPETUAL",
                 "baseAsset": "BTC", "quoteAsset": "USDT", "filters": filters}]})
        if path == "/fapi/v2/positionRisk":
            return web.json_response([{"symbol": "BTCUSDT", "positionAmt": self.position_amt,
                                       "entryPrice": self.entry_price, "markPrice": "60000",
                                       "unRealizedProfit": "0", "maintMargin": "0"}])
        if path == "/fapi/v2/balance":
            return web.json_response([{"asset": "USDT", "balance": self.wallet,
                                       "availableBalance": self.wallet, "crossUnPnl": "0"}])
        if path == "/fapi/v1/leverage":
            return web.json_response({"symbol": params.get("symbol"), "leverage": int(params.get("leverage", 1))})
        if path == "/fapi/v1/openOrders":
            return web.json_response([])
        if path == "/fapi/v1/order":
            if req.method == "POST":
                cid = params.get("newClientOrderId", "")
                oid = len(self.orders) + 1
                self.orders[cid] = {"orderId": oid, "clientOrderId": cid, "params": params}
                if self.post_delay:
                    await asyncio.sleep(self.post_delay)
                return web.json_response({"orderId": oid, "clientOrderId": cid, "status": "NEW",
                                          "avgPrice": "0", "executedQty": "0"})
            if req.method == "GET":
                cid = params.get("origClientOrderId")
                if cid is not None:
                    order = self.orders.get(cid)
                    if order is None:
                        return web.json_response({"code": -2013, "msg": "Order does not exist."}, status=400)
                    oid = order["orderId"]
                else:
                    oid = int(params.get("orderId", 0))
                    cid = next((k for k, v in self.orders.items() if v["orderId"] == oid), None)
                return web.json_response({"orderId": oid, "clientOrderId": cid, "status": self.order_status,
                                          "avgPrice": "60000", "executedQty": self.executed_qty})
            if req.method == "DELETE":
                return web.json_response({"orderId": int(params.get("orderId", 0)), "status": "CANCELED"})
        return web.json_response({"code": -1000, "msg": f"unknown path {path}"}, status=404)

    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"

    async def stop(self) -> None:
        await self._runner.cleanup()


async def _broker(mock: MockBinance, total_timeout: float = 10.0) -> BinanceFuturesBroker:
    b = BinanceFuturesBroker(CredentialManager(config_path="/nonexistent"), testnet=True)
    b._base = mock.base
    b._api_key, b._secret = "mock-key", SECRET
    b._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=total_timeout))
    return b


def test_every_signed_request_carries_a_valid_signature():
    async def go():
        mock = MockBinance()
        await mock.start()
        b = await _broker(mock)
        try:
            await b._load_exchange_info()
            await b.sync_positions()
            await b.sync_balance()
            await b.set_leverage("BTCUSDT", 5)
            sub = await b.submit_order_async({"action": "buy", "symbol": "BTCUSDT", "shares": 0.0123,
                                              "client_order_id": "qf-test-1"})
            await b.get_order_status_async(sub.get("order_id", "1"), "BTCUSDT")
            await b.cancel_order_async(sub.get("order_id", "1"), "BTCUSDT")
            await b.get_open_orders_async("BTCUSDT")
            await b.submit_order_async({"action": "sell", "symbol": "BTCUSDT", "shares": 0.5, "price": 61000.0,
                                        "order_type": "limit", "reduce_only": True})
        finally:
            await b._session.close()
            await mock.stop()
        return mock.requests

    reqs = asyncio.run(go())
    signed = [r for r in reqs if r["signed"]]
    methods = {r["method"] for r in signed}
    assert {"GET", "POST", "DELETE"} <= methods
    bad = [(r["method"], r["path"]) for r in signed if not r["valid"]]
    assert bad == []
    posts = [r for r in signed if r["path"] == "/fapi/v1/order" and r["method"] == "POST"]
    assert posts[0]["params"]["quantity"] == "0.012"
    assert posts[1]["params"]["reduceOnly"] == "true"
    assert posts[1]["params"]["price"] == "61000.0"


def test_sign_request_matches_encoded_insertion_order():
    cm = CredentialManager(config_path="/nonexistent")
    params = {"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.00001, "timestamp": 1}
    query = cm.encode_params(params)
    assert query == "symbol=BTCUSDT&side=BUY&type=MARKET&quantity=0.00001&timestamp=1"
    assert cm.sign_request(params, SECRET) == hmac.new(SECRET.encode(), query.encode(), hashlib.sha256).hexdigest()

"""Binance L2 orderbook WebSocket collector.

Streams depth@20 from Binance Futures and feeds OrderbookBuffer + OrderbookStore.

Usage:
    collector = OrderbookCollector(symbols=["BTCUSDT", "ETHUSDT"])
    await collector.start()
    spread = collector.get_spread_bps("BTCUSDT")
    await collector.stop()
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Dict, List, Optional

import numpy as np

from .orderbook import OrderbookBuffer, OrderbookStore, OrderbookSnapshot

logger = logging.getLogger(__name__)


class OrderbookCollector:
    """Async WebSocket collector for Binance Futures L2 data."""

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        store_dir: Optional[str] = None,
        n_levels: int = 20,
        buffer_capacity: int = 100_000,
        ws_endpoint: str = "wss://fstream.binance.com/ws",
    ) -> None:
        self._symbols = symbols or ["BTCUSDT"]
        self._n_levels = n_levels
        self._endpoint = ws_endpoint
        self._buffers: Dict[str, OrderbookBuffer] = {
            s: OrderbookBuffer(buffer_capacity, n_levels) for s in self._symbols
        }
        self._store = OrderbookStore(store_dir, n_levels) if store_dir else None
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._total_messages = 0

    def get_spread_bps(self, symbol: str) -> float:
        feat = self._buffers.get(symbol, OrderbookBuffer(1)).get_latest_features()
        return float(feat[1]) if feat is not None else 5.0

    def get_all_spreads(self) -> Dict[str, float]:
        return {s: self.get_spread_bps(s) for s in self._symbols}

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._ws_loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._store:
            self._store.flush()

    async def _ws_loop(self) -> None:
        try:
            import websockets
        except ImportError:
            logger.error("websockets not installed")
            return

        streams = "/".join(f"{s.lower()}@depth{self._n_levels}@100ms" for s in self._symbols)
        url = f"{self._endpoint}/{streams}"

        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    async for msg in ws:
                        if not self._running:
                            break
                        self._process(msg)
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.warning("WS disconnected: %s, reconnecting...", e)
                await asyncio.sleep(5)

    def _process(self, raw: str) -> None:
        data = json.loads(raw)
        if "data" in data:
            data = data["data"]
        sym = data.get("s", "")
        if sym not in self._buffers:
            return
        ts_ns = data.get("E", 0) * 1_000_000
        bids = data.get("bids", [])
        asks = data.get("asks", [])
        n = min(len(bids), len(asks), self._n_levels)
        if n == 0:
            return

        bp = np.array([float(b[0]) for b in bids[:n]])
        bs = np.array([float(b[1]) for b in bids[:n]])
        ap = np.array([float(a[0]) for a in asks[:n]])
        aq = np.array([float(a[1]) for a in asks[:n]])

        self._buffers[sym].append_raw(ts_ns, bp, bs, ap, aq)
        if self._store:
            self._store.write(sym, OrderbookSnapshot(
                ts_ns, sym, np.column_stack([bp, bs]), np.column_stack([ap, aq]),
            ))
        self._total_messages += 1

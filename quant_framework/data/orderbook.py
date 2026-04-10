"""L2 Orderbook data infrastructure: buffer, storage, replay, and book walking.

Provides the data layer for world-class fill simulation:
1. OrderbookBuffer: real-time ring buffer for streaming L2 data
2. OrderbookStore: persistent mmap storage for historical replay
3. OrderbookReplay: feed historical data into backtest fill simulator
4. simulate_book_execution: walk the orderbook for realistic fill pricing
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np



@dataclass
class OrderbookSnapshot:
    """Single L2 orderbook snapshot."""
    timestamp_ns: int
    instrument_id: str
    bids: np.ndarray  # (N_levels, 2) — [price, quantity]
    asks: np.ndarray  # (N_levels, 2) — [price, quantity]

    @property
    def mid_price(self) -> float:
        if len(self.bids) == 0 or len(self.asks) == 0:
            return 0.0
        return (self.bids[0, 0] + self.asks[0, 0]) / 2.0

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        if mid <= 0:
            return 0.0
        return (self.asks[0, 0] - self.bids[0, 0]) / mid * 10000.0

    @property
    def imbalance(self) -> float:
        bid_vol = float(np.sum(self.bids[:, 1])) if len(self.bids) > 0 else 0.0
        ask_vol = float(np.sum(self.asks[:, 1])) if len(self.asks) > 0 else 0.0
        total = bid_vol + ask_vol
        return (bid_vol - ask_vol) / total if total > 1e-14 else 0.0


class OrderbookBuffer:
    """Pre-allocated ring buffer for L2 orderbook snapshots."""

    def __init__(self, capacity: int = 100_000, n_levels: int = 20) -> None:
        self._capacity = max(capacity, 1)
        self._n_levels = n_levels
        self._count = 0
        self._head = 0
        self._timestamps = np.zeros(capacity, dtype=np.int64)
        self._bids = np.zeros((capacity, n_levels, 2), dtype=np.float64)
        self._asks = np.zeros((capacity, n_levels, 2), dtype=np.float64)
        self._features = np.zeros((capacity, 5), dtype=np.float64)

    @property
    def size(self) -> int:
        return min(self._count, self._capacity)

    def append_raw(
        self, ts_ns: int,
        bid_prices: np.ndarray, bid_sizes: np.ndarray,
        ask_prices: np.ndarray, ask_sizes: np.ndarray,
    ) -> None:
        idx = self._head
        n = min(len(bid_prices), self._n_levels)
        self._timestamps[idx] = ts_ns
        self._bids[idx, :n, 0] = bid_prices[:n]
        self._bids[idx, :n, 1] = bid_sizes[:n]
        if n < self._n_levels:
            self._bids[idx, n:, :] = 0.0
        self._asks[idx, :n, 0] = ask_prices[:n]
        self._asks[idx, :n, 1] = ask_sizes[:n]
        if n < self._n_levels:
            self._asks[idx, n:, :] = 0.0

        # Compute features
        if n > 0:
            mid = (bid_prices[0] + ask_prices[0]) / 2.0
            spread = (ask_prices[0] - bid_prices[0]) / mid * 10000.0 if mid > 0 else 0.0
            bid_depth = float(np.sum(bid_prices[:n] * bid_sizes[:n]))
            ask_depth = float(np.sum(ask_prices[:n] * ask_sizes[:n]))
            bvol = float(np.sum(bid_sizes[:n]))
            avol = float(np.sum(ask_sizes[:n]))
            imb = (bvol - avol) / (bvol + avol) if (bvol + avol) > 1e-14 else 0.0
            self._features[idx] = [mid, spread, bid_depth, ask_depth, imb]

        self._head = (idx + 1) % self._capacity
        self._count += 1

    def get_latest_features(self) -> Optional[np.ndarray]:
        if self._count == 0:
            return None
        return self._features[(self._head - 1) % self._capacity].copy()

    def get_spread_series(self, n: int) -> np.ndarray:
        sz = min(n, self.size)
        if sz == 0:
            return np.empty(0)
        if self._count <= self._capacity:
            return self._features[max(0, self._count - sz):self._count, 1].copy()
        end = self._head
        start = (end - sz) % self._capacity
        if start < end:
            return self._features[start:end, 1].copy()
        return np.concatenate([self._features[start:, 1], self._features[:end, 1]])


class OrderbookStore:
    """Persistent mmap storage for orderbook data."""

    def __init__(self, base_dir: str, n_levels: int = 20, max_snapshots: int = 1_000_000) -> None:
        self._base_dir = Path(base_dir)
        self._n_levels = n_levels
        self._max = max_snapshots
        self._mmaps: Dict[str, dict] = {}
        self._counts: Dict[str, int] = {}

    def _ensure(self, inst: str) -> dict:
        if inst in self._mmaps:
            return self._mmaps[inst]
        d = self._base_dir / inst
        d.mkdir(parents=True, exist_ok=True)
        M, N = self._max, self._n_levels

        def _open(name, shape, dtype):
            p = d / name
            nb = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if p.exists() and p.stat().st_size == nb:
                return np.memmap(str(p), dtype=dtype, mode='r+', shape=shape)
            return np.memmap(str(p), dtype=dtype, mode='w+', shape=shape)

        m = {
            "ts": _open("ts.bin", (M,), np.int64),
            "bids": _open("bids.bin", (M, N, 2), np.float64),
            "asks": _open("asks.bin", (M, N, 2), np.float64),
            "feat": _open("feat.bin", (M, 5), np.float64),
        }
        self._mmaps[inst] = m
        c = 0
        for i in range(M):
            if m["ts"][i] == 0:
                break
            c = i + 1
        self._counts[inst] = c
        return m

    def write(self, inst: str, snap: OrderbookSnapshot) -> None:
        m = self._ensure(inst)
        idx = self._counts.get(inst, 0)
        if idx >= self._max:
            return
        N = self._n_levels
        m["ts"][idx] = snap.timestamp_ns
        nb = min(len(snap.bids), N)
        if nb > 0:
            m["bids"][idx, :nb] = snap.bids[:nb]
        na = min(len(snap.asks), N)
        if na > 0:
            m["asks"][idx, :na] = snap.asks[:na]
        m["feat"][idx] = [snap.mid_price, snap.spread_bps,
                          float(np.sum(snap.bids[:, 0] * snap.bids[:, 1])) if len(snap.bids) > 0 else 0,
                          float(np.sum(snap.asks[:, 0] * snap.asks[:, 1])) if len(snap.asks) > 0 else 0,
                          snap.imbalance]
        self._counts[inst] = idx + 1

    def count(self, inst: str) -> int:
        self._ensure(inst)
        return self._counts.get(inst, 0)

    def read_features(self, inst: str, start: int = 0, end: Optional[int] = None):
        m = self._ensure(inst)
        c = self._counts.get(inst, 0)
        end = min(end or c, c)
        return np.array(m["ts"][start:end]), np.array(m["feat"][start:end])

    def flush(self) -> None:
        for mm in self._mmaps.values():
            for a in mm.values():
                a.flush()


def simulate_book_execution(
    bid_prices: np.ndarray, bid_sizes: np.ndarray,
    ask_prices: np.ndarray, ask_sizes: np.ndarray,
    trade_size: float, is_buy: bool,
) -> dict:
    """Walk the orderbook for realistic fill simulation."""
    n = min(len(bid_prices), len(ask_prices))
    remaining = trade_size
    total_cost = 0.0
    levels = 0
    mid = (bid_prices[0] + ask_prices[0]) / 2.0 if n > 0 else 0.0

    prices = ask_prices if is_buy else bid_prices
    sizes = ask_sizes if is_buy else bid_sizes

    for i in range(n):
        if remaining <= 0:
            break
        fill = min(remaining, sizes[i])
        total_cost += fill * prices[i]
        remaining -= fill
        levels += 1

    filled = trade_size - remaining
    avg_fill = total_cost / filled if filled > 0 else 0.0
    slippage = abs(avg_fill - mid) / mid * 10000 if mid > 0 and filled > 0 else 0.0

    return {
        "avg_fill_price": avg_fill,
        "slippage_bps": slippage,
        "levels_consumed": levels,
        "unfilled_qty": remaining,
        "fill_rate": 1.0 - remaining / trade_size if trade_size > 0 else 0.0,
    }

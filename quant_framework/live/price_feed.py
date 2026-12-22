"""Unified price feed: yfinance polling (stocks) + Binance WebSocket (crypto).

Provides a common async interface for live and paper trading.
Each feed maintains a rolling window of OHLCV bars for strategy lookback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Protocol

import numpy as np


class FeedDeadError(RuntimeError):
    """A price feed gave up (e.g. too many reconnects); no more bars or ticks will arrive."""


def _closed_klines(data: Any, now_ms: Optional[float] = None) -> List[Any]:
    """Binance /klines rows whose bar has closed.

    The last row of a /klines response is the still-forming candle; rows
    carry their close time at index 6.  Without it, the last row is dropped.
    """
    if not isinstance(data, list):
        return []
    rows = [k for k in data if isinstance(k, (list, tuple)) and len(k) > 5]
    if rows and all(len(k) > 6 for k in rows):
        now_ms = time.time() * 1000.0 if now_ms is None else now_ms
        return [k for k in rows if float(k[6]) < now_ms]
    return rows[:-1]


def _ts_key(ts: Any) -> float:
    """UTC seconds for ordering / gap checks. Naive datetimes are treated as UTC."""
    if ts is None:
        return 0.0
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return float(ts.timestamp())
    try:
        return float(ts)
    except (TypeError, ValueError):
        return 0.0


def _ts_close(a: Any, b: Any, tol: float = 1.0) -> bool:
    return abs(_ts_key(a) - _ts_key(b)) <= tol


def _merge_window_with_klines(
    window: "_RollingWindow",
    symbol: str,
    interval: str,
    klines: List[Any],
) -> List[BarEvent]:
    """Insert closed klines missing from ``window`` (including holes).

    Returns newly added bars in timestamp order. Existing bars keep their
    original OHLCV; the window is rebuilt so timestamps stay sorted.
    """
    existing = window.to_bar_events(symbol, interval)
    known = {_ts_key(b.timestamp) for b in existing}
    added: List[BarEvent] = []
    for k in klines:
        ts = datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc)
        key = _ts_key(ts)
        if any(abs(key - prev) <= 1.0 for prev in known):
            continue
        bar = BarEvent(
            symbol=symbol,
            timestamp=ts,
            open=float(k[1]), high=float(k[2]),
            low=float(k[3]), close=float(k[4]),
            volume=float(k[5]),
            interval=interval,
        )
        added.append(bar)
        known.add(key)
    if added:
        window.replace_bars(existing + added)
        added.sort(key=lambda b: _ts_key(b.timestamp))
    return added


_PERP_REST_HOSTS = ("https://fapi.binance.com", "https://www.binance.com")


async def _perp_klines(sess, symbol: str, interval: str, limit: int):
    """USDT-M perpetual klines.  Falls back when fapi answers HTTP 451."""
    last_err = None
    for host in _PERP_REST_HOSTS:
        url = f"{host}/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}"
        try:
            async with sess.get(url) as resp:
                if resp.status == 451:
                    last_err = RuntimeError(f"HTTP 451 from {host}")
                    continue
                resp.raise_for_status()
                return await resp.json()
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"perpetual klines failed for {symbol} {interval}: {last_err}")


import pandas as pd

try:
    from quant_core import RollingBuffer as _RustRollingBuffer
    _RUST_ROLLING = True
except ImportError:
    _RUST_ROLLING = False

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

CRYPTO_SUFFIXES = ("USDT", "BUSD", "BTC", "ETH", "BNB", "USDC")


@dataclass
class BarEvent:
    """Normalised OHLCV bar emitted by any price feed."""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str = ""


@dataclass
class TickEvent:
    """Lightweight real-time price update emitted between bar closes.

    ``running_high`` / ``running_low`` track the current bar's extremes
    so far, matching the kernel's intra-bar H/L stoploss check.
    """
    symbol: str
    timestamp: datetime
    price: float
    running_high: float
    running_low: float


class PriceFeed(Protocol):
    """Async price feed interface."""

    @property
    def symbol(self) -> str: ...

    async def start(self, lookback: int = 200) -> None: ...

    async def bars(self) -> AsyncIterator[BarEvent]: ...

    def get_window(self) -> pd.DataFrame: ...

    async def stop(self) -> None: ...


def _is_crypto(symbol: str) -> bool:
    s = symbol.upper()
    return any(s.endswith(sfx) for sfx in CRYPTO_SUFFIXES)


class _RollingWindow:
    """Fixed-size rolling OHLCV window backed by pre-allocated numpy arrays.

    Uses a circular write pointer and avoids any memory allocation in the
    hot path (append).  ``to_arrays`` returns contiguous float64 views
    suitable for direct kernel evaluation without ``np.ascontiguousarray``.
    ``to_dataframe`` is only used for dashboard display, never in the
    signal generation hot path.

    When quant_core Rust extension is available, the OHLCV numeric storage
    is delegated to RollingBuffer (O(1) append, zero-copy to_arrays) for
    lower latency in high-frequency scenarios.
    """

    _COLS = ("open", "high", "low", "close", "volume")

    def __init__(self, maxlen: int = 200):
        import threading
        self._maxlen = maxlen
        self._lock = threading.Lock()
        self._use_rust = _RUST_ROLLING
        if self._use_rust:
            self._rust_buf = _RustRollingBuffer(maxlen)
        else:
            self._buf = {c: np.empty(maxlen, dtype=np.float64) for c in self._COLS}
            self._write = 0
        self._dates: List[Any] = [None] * maxlen
        self._date_write = 0
        self._count = 0
        self._dirty = True
        self._df_cache: Optional[pd.DataFrame] = None
        self._arr_cache: Optional[Dict[str, np.ndarray]] = None

    def append(self, bar: BarEvent) -> None:
        with self._lock:
            if self._use_rust:
                self._rust_buf.append(bar.open, bar.high, bar.low, bar.close, bar.volume)
            else:
                w = self._write
                self._buf["open"][w] = bar.open
                self._buf["high"][w] = bar.high
                self._buf["low"][w] = bar.low
                self._buf["close"][w] = bar.close
                self._buf["volume"][w] = bar.volume
                self._write = (w + 1) % self._maxlen
            self._dates[self._date_write] = bar.timestamp
            self._date_write = (self._date_write + 1) % self._maxlen
            if self._count < self._maxlen:
                self._count += 1
            self._dirty = True
            self._df_cache = None

    def last_timestamp(self) -> Optional[Any]:
        """Return the timestamp of the most recently appended bar, or None."""
        if self._count == 0:
            return None
        idx = (self._date_write - 1) % self._maxlen
        return self._dates[idx]

    def timestamps(self) -> List[Any]:
        """Bar timestamps in chronological append order."""
        n = self._count
        if n == 0:
            return []
        if n < self._maxlen:
            return list(self._dates[:n])
        s = self._date_write
        return list(self._dates[s:] + self._dates[:s])

    def to_bar_events(self, symbol: str, interval: str = "") -> List[BarEvent]:
        """Rebuild BarEvent list from the window (chronological)."""
        df = self.to_dataframe()
        if df.empty:
            return []
        bars: List[BarEvent] = []
        for _, row in df.iterrows():
            ts = row["date"]
            if hasattr(ts, "to_pydatetime"):
                ts = ts.to_pydatetime()
            bars.append(
                BarEvent(
                    symbol=symbol,
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    interval=interval,
                )
            )
        return bars

    def replace_bars(self, bars: List[BarEvent]) -> None:
        """Replace window contents with ``bars`` sorted by timestamp."""
        ordered = sorted(bars, key=lambda b: _ts_key(b.timestamp))
        fresh = _RollingWindow(maxlen=self._maxlen)
        for bar in ordered[-self._maxlen :]:
            fresh.append(bar)
        self._use_rust = fresh._use_rust
        if self._use_rust:
            self._rust_buf = fresh._rust_buf
        else:
            self._buf = fresh._buf
            self._write = fresh._write
        self._dates = fresh._dates
        self._date_write = fresh._date_write
        self._count = fresh._count
        self._dirty = True
        self._df_cache = None
        self._arr_cache = None

    def _rebuild_arrays(self) -> None:
        """Rebuild the ordered array cache (single copy per column)."""
        if not self._dirty and self._arr_cache is not None:
            return
        n = self._count
        if n == 0:
            self._arr_cache = {c: np.empty(0, dtype=np.float64) for c in self._COLS}
        elif self._use_rust:
            o, h, l, c, v = self._rust_buf.to_arrays()
            self._arr_cache = {
                "open": np.asarray(o), "high": np.asarray(h),
                "low": np.asarray(l), "close": np.asarray(c),
                "volume": np.asarray(v),
            }
        elif n < self._maxlen:
            self._arr_cache = {c: self._buf[c][:n].copy() for c in self._COLS}
        else:
            s = self._write
            self._arr_cache = {
                c: np.concatenate((self._buf[c][s:], self._buf[c][:s]))
                for c in self._COLS
            }
        self._dirty = False

    def to_dataframe(self) -> pd.DataFrame:
        if self._df_cache is not None:
            return self._df_cache
        self._rebuild_arrays()
        assert self._arr_cache is not None
        data: Dict[str, Any] = dict(self._arr_cache)
        n = self._count
        if n == 0:
            data["date"] = []
        elif n < self._maxlen:
            data["date"] = self._dates[:n]
        else:
            s = self._date_write
            data["date"] = self._dates[s:] + self._dates[:s]
        self._df_cache = pd.DataFrame(data)
        return self._df_cache

    def to_arrays(self) -> Dict[str, np.ndarray]:
        self._rebuild_arrays()
        assert self._arr_cache is not None
        return self._arr_cache

    def __len__(self) -> int:
        return self._count


class YFinanceFeed:
    """Stock price feed via yfinance polling."""

    TICK_POLL_SECONDS = 15.0

    def __init__(self, symbol: str, interval: str = "1m", poll_seconds: float = 60.0):
        self._symbol = symbol
        self._interval = interval
        self._poll_seconds = poll_seconds
        self._window = _RollingWindow(maxlen=500)
        self._running = False
        self._queue: asyncio.Queue[BarEvent] = asyncio.Queue()
        self._last_ts: Optional[datetime] = None
        self._tick_callbacks: List[Callable[[TickEvent], Any]] = []
        self._tick_task: Optional[asyncio.Task] = None

    @property
    def symbol(self) -> str:
        return self._symbol

    @staticmethod
    def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Flatten MultiIndex columns from yfinance (e.g. ('Close','SPY') → 'Close')."""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        return df

    @staticmethod
    def _yf_history(symbol: str, period: str, interval: str) -> Optional[pd.DataFrame]:
        """Blocking yfinance call — run via ``run_in_executor``."""
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        if df is None or df.empty:
            df = yf.download(symbol, period=period, interval=interval,
                             progress=False, auto_adjust=True)
        return df

    async def start(self, lookback: int = 200) -> None:
        period = "5d" if self._interval == "1m" else "60d"
        try:
            loop = asyncio.get_running_loop()
            df = await loop.run_in_executor(
                None, self._yf_history, self._symbol, period, self._interval
            )
            if df is not None and not df.empty:
                df = self._flatten_columns(df)
            if df is not None and not df.empty:
                df = df.tail(lookback).reset_index()
                date_col = "Datetime" if "Datetime" in df.columns else "Date"
                for _, row in df.iterrows():
                    bar = BarEvent(
                        symbol=self._symbol,
                        timestamp=pd.Timestamp(row[date_col]).to_pydatetime(),
                        open=float(row["Open"]), high=float(row["High"]),
                        low=float(row["Low"]), close=float(row["Close"]),
                        volume=float(row.get("Volume", 0)),
                        interval=self._interval,
                    )
                    self._window.append(bar)
                    self._last_ts = bar.timestamp
                logger.info("YFinance %s: loaded %d historical bars", self._symbol, len(self._window))
        except Exception as e:
            logger.warning("YFinance %s history load failed: %s", self._symbol, e)
        self._running = True

    @staticmethod
    def _is_us_market_hours() -> bool:
        """Check if current time falls within US market hours (9:30-16:00 ET)."""
        try:
            from zoneinfo import ZoneInfo
            now_et = datetime.now(ZoneInfo("US/Eastern"))
        except Exception:
            return True
        if now_et.weekday() >= 5:
            return False
        t = now_et.time()
        from datetime import time as dtime
        return dtime(9, 30) <= t <= dtime(16, 0)

    async def bars(self) -> AsyncIterator[BarEvent]:
        while self._running:
            await asyncio.sleep(self._poll_seconds)
            if not self._running:
                break

            is_crypto = any(c in self._symbol.upper() for c in ("USD", "BTC", "ETH"))
            if not is_crypto and not self._is_us_market_hours():
                continue

            try:
                loop = asyncio.get_running_loop()
                df = await loop.run_in_executor(
                    None, self._yf_history, self._symbol, "1d", self._interval
                )
                if df is not None and not df.empty:
                    df = self._flatten_columns(df)
                if df is None or df.empty:
                    continue
                df = df.reset_index()
                date_col = "Datetime" if "Datetime" in df.columns else "Date"
                for _, row in df.iterrows():
                    ts = pd.Timestamp(row[date_col]).to_pydatetime()
                    if self._last_ts and ts <= self._last_ts:
                        continue
                    bar = BarEvent(
                        symbol=self._symbol, timestamp=ts,
                        open=float(row["Open"]), high=float(row["High"]),
                        low=float(row["Low"]), close=float(row["Close"]),
                        volume=float(row.get("Volume", 0)),
                        interval=self._interval,
                    )
                    self._window.append(bar)
                    self._last_ts = ts
                    yield bar
            except Exception as e:
                logger.warning("YFinance %s poll error: %s", self._symbol, e)

    async def start_tick_polling(self) -> None:
        """Poll for real-time price updates between bar intervals."""
        while self._running:
            await asyncio.sleep(self.TICK_POLL_SECONDS)
            if not self._running or not self._tick_callbacks:
                continue
            is_crypto = any(c in self._symbol.upper() for c in ("USD", "BTC", "ETH"))
            if not is_crypto and not self._is_us_market_hours():
                continue
            try:
                import yfinance as yf

                def _fetch_tick(sym: str) -> float:
                    t = yf.Ticker(sym)
                    fi = t.fast_info
                    return float(fi.get("lastPrice", 0) or fi.get("last_price", 0))

                loop = asyncio.get_running_loop()
                price = await loop.run_in_executor(None, _fetch_tick, self._symbol)
                if price <= 0:
                    continue
                tick = TickEvent(
                    symbol=self._symbol,
                    timestamp=datetime.now(timezone.utc),
                    price=price,
                    running_high=price,
                    running_low=price,
                )
                for cb in self._tick_callbacks:
                    try:
                        result = cb(tick)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception:
                        pass
            except Exception:
                pass

    def get_window(self) -> pd.DataFrame:
        return self._window.to_dataframe()

    def get_arrays(self) -> Dict[str, np.ndarray]:
        return self._window.to_arrays()

    async def stop(self) -> None:
        self._running = False
        if self._tick_task and not self._tick_task.done():
            self._tick_task.cancel()


class BinanceFeed:
    """Crypto price feed via Binance public WebSocket kline stream."""

    WS_BASE = "wss://fstream.binance.com/ws"
    REST_HOSTS = ("https://fapi.binance.com", "https://www.binance.com")

    def __init__(self, symbol: str, interval: str = "1m"):
        self._symbol = symbol.upper()
        self._interval = interval
        self._window = _RollingWindow(maxlen=500)
        self._running = False
        self._ws = None
        self._tick_callbacks: List[Callable[[TickEvent], Any]] = []
        self._reconnect_attempts = 0

    @property
    def symbol(self) -> str:
        return self._symbol

    async def start(self, lookback: int = 200) -> None:
        import aiohttp
        data = None
        try:
            async with aiohttp.ClientSession() as sess:
                data = await _perp_klines(sess, self._symbol, self._interval, lookback)
            for k in _closed_klines(data):
                bar = BarEvent(
                    symbol=self._symbol,
                    timestamp=datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc),
                    open=float(k[1]), high=float(k[2]),
                    low=float(k[3]), close=float(k[4]),
                    volume=float(k[5]),
                    interval=self._interval,
                )
                self._window.append(bar)
            logger.info("Binance %s: loaded %d historical bars", self._symbol, len(self._window))
        except Exception as e:
            logger.warning("Binance %s history load failed: %s", self._symbol, e)
        self._running = True

    async def _dispatch_tick(self, tick: TickEvent) -> None:
        for cb in self._tick_callbacks:
            try:
                result = cb(tick)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.debug("Tick callback error for %s: %s", tick.symbol, e)

    async def bars(self) -> AsyncIterator[BarEvent]:
        import websockets
        stream = f"{self._symbol.lower()}@kline_{self._interval}"
        url = f"{self.WS_BASE}/{stream}"
        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    self._ws = ws
                    logger.info("Binance WS connected: %s", stream)
                    async for msg in ws:
                        if not self._running:
                            break
                        data = json.loads(msg)
                        k = data.get("k", {})
                        if k.get("x", False):
                            bar = BarEvent(
                                symbol=self._symbol,
                                timestamp=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                                open=float(k["o"]), high=float(k["h"]),
                                low=float(k["l"]), close=float(k["c"]),
                                volume=float(k["v"]),
                                interval=self._interval,
                            )
                            self._window.append(bar)
                            yield bar
                        elif self._tick_callbacks:
                            tick = TickEvent(
                                symbol=self._symbol,
                                timestamp=datetime.now(timezone.utc),
                                price=float(k["c"]),
                                running_high=float(k["h"]),
                                running_low=float(k["l"]),
                            )
                            await self._dispatch_tick(tick)
            except Exception as e:
                if self._running:
                    attempts = getattr(self, '_reconnect_attempts', 0) + 1
                    self._reconnect_attempts = attempts
                    if attempts > 20:
                        msg = f"FEED DEAD: {self._symbol} WebSocket exceeded 20 reconnect attempts"
                        logger.critical(msg)
                        if hasattr(self, '_alert') and self._alert:
                            try:
                                asyncio.create_task(self._alert("CRITICAL", "Feed Dead", msg))
                            except Exception:
                                pass
                        self._running = False
                        raise RuntimeError(msg)
                    import random
                    backoff = min(2 ** (attempts - 1), 60)
                    # Add jitter to prevent thundering herd on reconnect
                    jitter = random.uniform(0, backoff * 0.5)
                    wait = backoff + jitter
                    logger.warning(
                        "Binance WS %s error (%d/%d), reconnecting in %.1fs: %s",
                        self._symbol, attempts, 20, wait, e,
                    )
                    await asyncio.sleep(wait)
                    async for filled in self._backfill_after_reconnect():
                        yield filled
                else:
                    break
            else:
                self._reconnect_attempts = 0

    async def _backfill_after_reconnect(self) -> AsyncIterator[BarEvent]:
        """REST-fill holes after a WS drop and yield the recovered bars."""
        import aiohttp
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as sess:
                data = await _perp_klines(sess, self._symbol, self._interval, 50)
            added = _merge_window_with_klines(
                self._window, self._symbol, self._interval, _closed_klines(data),
            )
            if added:
                logger.info(
                    "Backfilled %d bars for %s after WS reconnect",
                    len(added), self._symbol,
                )
            for bar in added:
                yield bar
        except Exception as e:
            logger.warning("Backfill %s failed: %s", self._symbol, e)

    def get_window(self) -> pd.DataFrame:
        return self._window.to_dataframe()

    def get_arrays(self) -> Dict[str, np.ndarray]:
        return self._window.to_arrays()

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None


_INTERVAL_RANK = {"1m": 0, "5m": 1, "15m": 2, "1h": 3, "4h": 4, "1d": 5, "1w": 6}

_INTERVAL_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}


def _symbol_to_file_prefix(symbol: str) -> str:
    """BNBUSDT -> BNB, BTCUSDT -> BTC for local file naming."""
    s = symbol.upper()
    for sfx in CRYPTO_SUFFIXES:
        if s.endswith(sfx):
            return s[: -len(sfx)]
    return s


def _load_local_ohlcv(data_dir: Path, symbol: str, interval: str) -> Optional[pd.DataFrame]:
    """Load OHLCV from data/{interval}/{short}_{interval}.csv if exists."""
    prefix = _symbol_to_file_prefix(symbol)
    path = data_dir / interval / f"{prefix}_{interval}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        cols = {str(c).strip().lower(): c for c in df.columns}
        if "date" not in cols and "datetime" in cols:
            df = df.rename(columns={cols["datetime"]: "date"})
        elif "date" not in cols:
            return None
        for c in ("open", "high", "low", "close", "volume"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["close"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        return df
    except Exception as e:
        logger.debug("Load local %s failed: %s", path, e)
        return None


class BinanceCombinedFeed:
    """Multi-interval crypto feed using Binance combined-streams WebSocket.

    Subscribes to multiple kline intervals on a single WS connection:
        wss://stream.binance.com:9443/stream?streams=btcusdt@kline_1h/btcusdt@kline_4h

    Each interval maintains its own RollingWindow.  Tick events are derived
    from the finest-granularity stream for real-time SL/TP monitoring.

    If data_dir is set and local files exist (from download_multi_tf_data.py),
    historical bars are pre-loaded from disk before API/WebSocket.
    """

    STREAM_BASE = "wss://fstream.binance.com/stream"

    def __init__(self, symbol: str, intervals: List[str], data_dir: Optional[Path] = None):
        self._symbol = symbol.upper()
        self._intervals = sorted(intervals, key=lambda x: _INTERVAL_RANK.get(x, 99))
        self._windows: Dict[str, _RollingWindow] = {
            iv: _RollingWindow(maxlen=500) for iv in self._intervals
        }
        self._data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        self._running = False
        self._ws = None
        self._tick_callbacks: List[Callable[[TickEvent], Any]] = []
        self._bar_callbacks: List[Callable[[BarEvent], Any]] = []
        self._reconnect_attempts = 0

    @property
    def symbol(self) -> str:
        return self._symbol

    @property
    def intervals(self) -> List[str]:
        return list(self._intervals)

    async def start(self, lookback: int = 200) -> None:
        """Load historical bars: try local data/ first, then Binance REST."""
        import aiohttp
        api_intervals = []
        for iv in self._intervals:
            df = _load_local_ohlcv(self._data_dir, self._symbol, iv)
            if df is not None and not df.empty:
                n = min(len(df), lookback * 2)
                df = df.tail(n)
                for _, row in df.iterrows():
                    bar = BarEvent(
                        symbol=self._symbol,
                        timestamp=pd.Timestamp(row["date"]).to_pydatetime(),
                        open=float(row["open"]), high=float(row["high"]),
                        low=float(row["low"]), close=float(row["close"]),
                        volume=float(row.get("volume", 0)),
                        interval=iv,
                    )
                    self._windows[iv].append(bar)
                logger.info(
                    "BinanceCombined %s@%s: loaded %d bars from local data/",
                    self._symbol, iv, len(self._windows[iv]),
                )
            else:
                api_intervals.append(iv)

        if not api_intervals:
            self._running = True
            return

        async with aiohttp.ClientSession() as sess:
            for iv in api_intervals:
                try:
                    data = await _perp_klines(sess, self._symbol, iv, lookback)
                    for k in _closed_klines(data):
                        bar = BarEvent(
                            symbol=self._symbol,
                            timestamp=datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc),
                            open=float(k[1]), high=float(k[2]),
                            low=float(k[3]), close=float(k[4]),
                            volume=float(k[5]),
                            interval=iv,
                        )
                        self._windows[iv].append(bar)
                    logger.info(
                        "BinanceCombined %s@%s: loaded %d historical bars (API)",
                        self._symbol, iv, len(self._windows[iv]),
                    )
                except Exception as e:
                    logger.warning("BinanceCombined %s@%s history failed: %s", self._symbol, iv, e)
        self._running = True

    async def _dispatch_tick(self, tick: TickEvent) -> None:
        for cb in self._tick_callbacks:
            try:
                result = cb(tick)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.debug("Tick callback error for %s: %s", tick.symbol, e)

    async def run(self) -> None:
        """Connect to combined-streams WS, route kline messages by interval."""
        if not self._intervals:
            logger.warning("BinanceCombinedFeed %s: no intervals configured, skipping WS", self._symbol)
            return

        import websockets

        streams = "/".join(
            f"{self._symbol.lower()}@kline_{iv}" for iv in self._intervals
        )
        url = f"{self.STREAM_BASE}?streams={streams}"
        finest = self._intervals[0]
        self._running = True

        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    self._ws = ws
                    was_reconnect = self._reconnect_attempts > 0
                    self._reconnect_attempts = 0
                    logger.info("BinanceCombined WS connected: %s [%s]",
                                self._symbol, ",".join(self._intervals))
                    # Backfill any missing bars after reconnection
                    if was_reconnect:
                        await self._backfill_gaps()
                    async for msg in ws:
                        if not self._running:
                            break
                        payload = json.loads(msg)
                        stream_name = payload.get("stream", "")
                        data = payload.get("data", {})
                        k = data.get("k", {})
                        if not k:
                            continue

                        iv = k.get("i", "")
                        if iv not in self._windows:
                            continue

                        if k.get("x", False):
                            bar = BarEvent(
                                symbol=self._symbol,
                                timestamp=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                                open=float(k["o"]), high=float(k["h"]),
                                low=float(k["l"]), close=float(k["c"]),
                                volume=float(k["v"]),
                                interval=iv,
                            )
                            self._windows[iv].append(bar)
                            for cb in self._bar_callbacks:
                                try:
                                    result = cb(bar)
                                    if asyncio.iscoroutine(result):
                                        await result
                                except Exception as e:
                                    logger.error("Bar callback error %s@%s: %s",
                                                 self._symbol, iv, e)
                        elif iv == finest and self._tick_callbacks:
                            tick = TickEvent(
                                symbol=self._symbol,
                                timestamp=datetime.now(timezone.utc),
                                price=float(k["c"]),
                                running_high=float(k["h"]),
                                running_low=float(k["l"]),
                            )
                            await self._dispatch_tick(tick)
            except Exception as e:
                if self._running:
                    self._reconnect_attempts += 1
                    if self._reconnect_attempts > 20:
                        msg = f"FEED DEAD: {self._symbol} BinanceCombined WebSocket exceeded 20 reconnect attempts"
                        logger.critical(msg)
                        if hasattr(self, '_alert') and self._alert:
                            try:
                                asyncio.create_task(self._alert("CRITICAL", "Feed Dead", msg))
                            except Exception:
                                pass
                        self._running = False
                        raise RuntimeError(msg)
                    backoff = min(2 ** (self._reconnect_attempts - 1), 60)
                    import random
                    jitter = random.uniform(0, min(backoff * 0.3, 5.0))
                    logger.warning(
                        "BinanceCombined WS %s error (%d/%d), reconnecting in %.1fs: %s",
                        self._symbol, self._reconnect_attempts, 20, backoff + jitter, e,
                    )
                    await asyncio.sleep(backoff + jitter)
                else:
                    break

    def get_window(self, interval: Optional[str] = None) -> pd.DataFrame:
        if interval and interval in self._windows:
            return self._windows[interval].to_dataframe()
        first = self._intervals[0] if self._intervals else None
        return self._windows[first].to_dataframe() if first else pd.DataFrame()

    def get_arrays(self, interval: Optional[str] = None) -> Dict[str, np.ndarray]:
        if interval and interval in self._windows:
            return self._windows[interval].to_arrays()
        first = self._intervals[0] if self._intervals else None
        return self._windows[first].to_arrays() if first else {}

    async def _backfill_gaps(self) -> None:
        """After WS reconnection, fetch recent bars via REST to fill any gaps.

        Without this, strategies compute indicators on data with missing bars,
        producing wrong signals. Fetches last 10 bars per interval via REST API.
        """
        import aiohttp
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as sess:
                for iv in self._intervals:
                    window = self._windows.get(iv)
                    if window is None:
                        continue
                    # Fetch recent closed perpetual bars so holes behind a later WS bar can fill.
                    try:
                        data = await _perp_klines(sess, self._symbol, iv, 50)
                        added = _merge_window_with_klines(
                            window, self._symbol, iv, _closed_klines(data),
                        )
                        for bar in added:
                            for cb in self._bar_callbacks:
                                try:
                                    result = cb(bar)
                                    if asyncio.iscoroutine(result):
                                        await result
                                except Exception as e:
                                    logger.error(
                                        "Bar callback error %s@%s: %s",
                                        self._symbol, iv, e,
                                    )
                        if added:
                            logger.info(
                                "Backfilled %d bars for %s@%s after WS reconnect",
                                len(added), self._symbol, iv,
                            )
                    except Exception as e:
                        logger.warning("Backfill %s@%s failed: %s", self._symbol, iv, e)
        except Exception as e:
            logger.warning("Backfill session error for %s: %s", self._symbol, e)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None


class PriceFeedManager:
    """Manages multiple price feeds, auto-selects source by symbol type.

    Supports both single-interval feeds (backward compatible) and
    multi-interval feeds via ``add_symbol_multi_tf``.

    If data_dir is set, BinanceCombinedFeed will try loading historical bars
    from data/{interval}/{symbol}_{interval}.csv before falling back to API.
    """

    def __init__(
        self,
        interval: str = "1m",
        poll_seconds: float = 60.0,
        data_dir: Optional[Path] = None,
    ):
        self._interval = interval
        self._poll_seconds = poll_seconds
        self._data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        self._feeds: Dict[str, Any] = {}
        self._multi_tf_feeds: Dict[str, BinanceCombinedFeed] = {}
        self._on_bar_callbacks: List[Callable[[BarEvent], Any]] = []
        self._on_tick_callbacks: List[Callable[[TickEvent], Any]] = []
        self._latest_prices: Dict[str, float] = {}
        self._feed_state: Dict[str, Dict[str, Any]] = {}
        self._on_halt_callbacks: List[Callable[..., Any]] = []

    def on_halt(self, callback: Callable[..., Any]) -> None:
        """Register a callback invoked when a feed latches a data-gap halt."""
        self._on_halt_callbacks.append(callback)

    def add_symbol(self, symbol: str) -> None:
        if symbol in self._feeds or symbol in self._multi_tf_feeds:
            return
        if _is_crypto(symbol):
            self._feeds[symbol] = BinanceFeed(symbol, interval=self._interval)
        else:
            self._feeds[symbol] = YFinanceFeed(symbol, interval=self._interval,
                                                poll_seconds=self._poll_seconds)

    def add_symbol_multi_tf(self, symbol: str, intervals: List[str]) -> None:
        """Register a symbol with multiple timeframes (combined-streams feed)."""
        if symbol in self._multi_tf_feeds or symbol in self._feeds:
            return
        if _is_crypto(symbol):
            self._multi_tf_feeds[symbol] = BinanceCombinedFeed(
                symbol, intervals, data_dir=self._data_dir
            )
        else:
            finest = sorted(intervals, key=lambda x: _INTERVAL_RANK.get(x, 99))[0]
            self._feeds[symbol] = YFinanceFeed(
                symbol, interval=finest, poll_seconds=self._poll_seconds,
            )
            logger.warning(
                "YFinance multi-TF not fully supported; using finest interval %s for %s",
                finest, symbol,
            )

    def on_bar(self, callback: Callable[[BarEvent], Any]) -> None:
        self._on_bar_callbacks.append(callback)

    def on_tick(self, callback: Callable[[TickEvent], Any]) -> None:
        self._on_tick_callbacks.append(callback)

    async def start_all(self, lookback: int = 200) -> None:
        tasks = [f.start(lookback) for f in self._feeds.values()]
        tasks += [f.start(lookback) for f in self._multi_tf_feeds.values()]
        await asyncio.gather(*tasks, return_exceptions=True)

    def _handle_tick(self, tick: TickEvent) -> None:
        self._latest_prices[tick.symbol] = tick.price
        state = self._feed_state.setdefault(
            tick.symbol,
            self._blank_state(interval=self._interval, symbol=tick.symbol),
        )
        state["tick_count"] += 1
        state["lag_ms"] = max(0.0, (time.time() - tick.timestamp.timestamp()) * 1000.0)
        last_tick = state.get("last_tick_ts")
        if last_tick is not None and tick.timestamp <= last_tick:
            state["out_of_order"] += 1
        state["last_tick_ts"] = tick.timestamp

    def _blank_state(self, *, interval: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "last_tick_ts": None,
            "last_bar_ts": None,
            "tick_count": 0,
            "bar_count": 0,
            "out_of_order": 0,
            "gap_count": 0,
            "lag_ms": 0.0,
            "interval": interval,
            "halted": False,
            "halt_reason": "",
            "gap_from_ts": None,
            "pending_bars": [],
        }
        if symbol is not None:
            state["symbol"] = symbol
        return state

    def _state_symbol(self, key: str, state: Dict[str, Any]) -> str:
        if state.get("symbol"):
            return str(state["symbol"])
        return key.split(":", 1)[0]

    def is_halted(self, symbol: Optional[str] = None) -> bool:
        for key, state in self._feed_state.items():
            if not state.get("halted"):
                continue
            if symbol is None:
                return True
            if key == symbol or key.startswith(f"{symbol}:") or state.get("symbol") == symbol:
                return True
        return False

    def _matching_halt_keys(self, symbol: Optional[str], interval: Optional[str]) -> List[str]:
        keys: List[str] = []
        for key, state in self._feed_state.items():
            if not state.get("halted"):
                continue
            key_symbol = self._state_symbol(key, state)
            key_interval = state.get("interval")
            if symbol is not None and key_symbol != symbol and key != symbol:
                continue
            if interval is not None and key_interval != interval and key != f"{symbol}:{interval}":
                continue
            keys.append(key)
        return keys

    def _known_timestamps(self, key: str, state: Dict[str, Any]) -> List[float]:
        """Timestamps the strategy has been given, or that are buffered for replay.

        The rolling window is not used.  Reconnect backfill inserts missing
        bars into the window before those bars are ingested; treating the
        window as complete used to resume the halt on the first recovered
        bar and then drop the later recovered bars as out of order.
        """
        stamps: List[float] = []
        for bar in state.get("pending_bars") or []:
            stamps.append(_ts_key(bar.timestamp))
        last_bar = state.get("last_bar_ts")
        if last_bar is not None:
            stamps.append(_ts_key(last_bar))
        gap_from = state.get("gap_from_ts")
        if gap_from is not None:
            stamps.append(_ts_key(gap_from))
        return stamps

    def _gap_is_filled(self, key: str, state: Dict[str, Any]) -> bool:
        gap_from = state.get("gap_from_ts")
        if gap_from is None:
            return False
        interval = state.get("interval") or self._interval
        expected = float(_INTERVAL_SECONDS.get(interval, 0) or 0)
        if expected <= 0:
            return False
        stamps = self._known_timestamps(key, state)
        if not stamps:
            return False
        latest = max(stamps)
        cursor = _ts_key(gap_from) + expected
        # Contiguous bars from the last good timestamp through the latest seen bar.
        while cursor <= latest + 1.0:
            if not any(abs(cursor - s) <= 1.0 for s in stamps):
                return False
            cursor += expected
        return latest + 1.0 >= _ts_key(gap_from) + expected

    def _buffer_pending(self, state: Dict[str, Any], bar: BarEvent) -> None:
        pending: List[BarEvent] = list(state.get("pending_bars") or [])
        if not any(_ts_close(bar.timestamp, existing.timestamp) for existing in pending):
            pending.append(bar)
            pending.sort(key=lambda b: _ts_key(b.timestamp))
        state["pending_bars"] = pending

    async def _dispatch_bar(self, bar: BarEvent) -> None:
        for cb in self._on_bar_callbacks:
            try:
                result = cb(bar)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error("Bar callback error for %s: %s", bar.symbol, e)

    async def _notify_halt(self, key: str, state: Dict[str, Any]) -> None:
        reason = str(state.get("halt_reason") or "data gap")
        for cb in self._on_halt_callbacks:
            try:
                result = cb(key, reason)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error("Halt callback error for %s: %s", key, e)

    async def _enter_halt(
        self,
        key: str,
        state: Dict[str, Any],
        bar: BarEvent,
        last_bar: Any,
        expected_sec: float,
        gap_sec: float,
    ) -> None:
        missing = gap_sec / expected_sec if expected_sec else 0.0
        label = f"{bar.symbol}@{bar.interval}" if bar.interval else bar.symbol
        reason = f"DATA GAP: {label} missing {missing:.0f} bars"
        logger.critical("%s — halting feed", reason)
        state["halted"] = True
        state["halt_reason"] = reason
        state["gap_from_ts"] = last_bar
        state["gap_count"] = int(state.get("gap_count", 0))  # already incremented by caller if needed
        self._buffer_pending(state, bar)
        await self._notify_halt(key, state)

    async def _resume_halt(self, key: str, state: Dict[str, Any], *, reason: str) -> None:
        pending = sorted(state.get("pending_bars") or [], key=lambda b: _ts_key(b.timestamp))
        logger.warning("Feed halt cleared for %s (%s); replaying %d buffered bar(s)", key, reason, len(pending))
        state["halted"] = False
        state["halt_reason"] = ""
        state["gap_from_ts"] = None
        state["pending_bars"] = []
        for bar in pending:
            state["last_bar_ts"] = bar.timestamp
            await self._dispatch_bar(bar)

    async def clear_halt(
        self,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
    ) -> int:
        """Operator confirmation: resume halted feed(s) even if the gap remains."""
        cleared = 0
        for key in self._matching_halt_keys(symbol, interval):
            await self._resume_halt(key, self._feed_state[key], reason="operator_confirmed")
            cleared += 1
        return cleared

    async def recover_if_gap_filled(
        self,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
    ) -> int:
        """Resume only feeds whose missing bars are now present."""
        recovered = 0
        for key in list(self._matching_halt_keys(symbol, interval)):
            state = self._feed_state[key]
            if self._gap_is_filled(key, state):
                await self._resume_halt(key, state, reason="gap_filled")
                recovered += 1
        return recovered

    async def _ingest_bar(self, key: str, state: Dict[str, Any], bar: BarEvent) -> None:
        self._latest_prices[bar.symbol] = bar.close
        state["bar_count"] += 1
        state["lag_ms"] = max(0.0, (time.time() - bar.timestamp.timestamp()) * 1000.0)
        interval = bar.interval or state.get("interval") or self._interval
        state["interval"] = interval
        if "symbol" not in state:
            state["symbol"] = bar.symbol

        if state.get("halted"):
            gap_from = state.get("gap_from_ts")
            if gap_from is not None and _ts_key(bar.timestamp) <= _ts_key(gap_from) + 1.0:
                logger.warning("Stale bar ignored while halted for %s", key)
                return
            # Missing bars may arrive after the jump; keep them for gap-fill recovery.
            self._buffer_pending(state, bar)
            last_bar = state.get("last_bar_ts")
            if last_bar is None or _ts_key(bar.timestamp) >= _ts_key(last_bar):
                state["last_bar_ts"] = bar.timestamp
            if self._gap_is_filled(key, state):
                await self._resume_halt(key, state, reason="gap_filled")
            else:
                logger.warning("Feed halted for %s — skipping bar dispatch", key)
            return

        last_bar = state.get("last_bar_ts")
        if last_bar is not None:
            if _ts_key(bar.timestamp) <= _ts_key(last_bar):
                state["out_of_order"] += 1
                logger.warning("Out-of-order bar ignored for %s", key)
                return
            expected_sec = float(_INTERVAL_SECONDS.get(interval, 0) or 0)
            if expected_sec > 0:
                gap_sec = _ts_key(bar.timestamp) - _ts_key(last_bar)
                if gap_sec > expected_sec * 1.5:
                    state["gap_count"] += 1
                if gap_sec > expected_sec * 2.5:
                    state["last_bar_ts"] = bar.timestamp
                    await self._enter_halt(key, state, bar, last_bar, expected_sec, gap_sec)
                    if self._gap_is_filled(key, state):
                        await self._resume_halt(key, state, reason="gap_filled")
                    return
        state["last_bar_ts"] = bar.timestamp
        await self._dispatch_bar(bar)

    async def run(self) -> None:
        all_tick_cbs = [self._handle_tick] + list(self._on_tick_callbacks)

        # -- single-interval feeds (legacy) --
        for feed in self._feeds.values():
            feed._tick_callbacks = all_tick_cbs

        async def _run_feed(feed: Any) -> None:
            async for bar in feed.bars():
                state = self._feed_state.setdefault(
                    bar.symbol,
                    self._blank_state(interval=getattr(feed, "_interval", self._interval), symbol=bar.symbol),
                )
                await self._ingest_bar(bar.symbol, state, bar)

        tasks = [asyncio.create_task(_run_feed(f)) for f in self._feeds.values()]

        for feed in self._feeds.values():
            if isinstance(feed, YFinanceFeed) and feed._tick_callbacks:
                feed._tick_task = asyncio.create_task(feed.start_tick_polling())
                tasks.append(feed._tick_task)

        # -- multi-interval feeds --
        async def _dispatch_multi_bar(bar: BarEvent) -> None:
            # Multi-TF: use per-symbol-per-interval state key so 4h gaps
            # are tracked independently of 1h gaps (was using per-symbol only)
            state_key = f"{bar.symbol}:{bar.interval}" if bar.interval else bar.symbol
            state = self._feed_state.setdefault(
                state_key,
                self._blank_state(interval=bar.interval or self._interval, symbol=bar.symbol),
            )
            await self._ingest_bar(state_key, state, bar)

        for mfeed in self._multi_tf_feeds.values():
            mfeed._tick_callbacks = all_tick_cbs
            mfeed._bar_callbacks = [_dispatch_multi_bar]
            tasks.append(asyncio.create_task(mfeed.run()))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        failures = [r for r in results if isinstance(r, Exception)]
        if failures:
            for exc in failures:
                logger.critical("Price feed stopped with an error: %s", exc)
            raise FeedDeadError(f"{len(failures)} price feed(s) died: {failures[0]}") from failures[0]

    def get_window(self, symbol: str, interval: Optional[str] = None) -> pd.DataFrame:
        mfeed = self._multi_tf_feeds.get(symbol)
        if mfeed is not None:
            getter = getattr(mfeed, "get_window", None)
            return getter(interval) if callable(getter) else pd.DataFrame()
        feed = self._feeds.get(symbol)
        getter = getattr(feed, "get_window", None) if feed is not None else None
        return getter() if callable(getter) else pd.DataFrame()

    def get_arrays(self, symbol: str, interval: Optional[str] = None) -> Dict[str, np.ndarray]:
        mfeed = self._multi_tf_feeds.get(symbol)
        if mfeed is not None:
            return mfeed.get_arrays(interval)
        feed = self._feeds.get(symbol)
        return feed.get_arrays() if feed else {}

    def get_latest_prices(self) -> Dict[str, float]:
        if self._latest_prices:
            return dict(self._latest_prices)
        prices = {}
        for sym, feed in self._feeds.items():
            df = feed.get_window()
            if not df.empty:
                prices[sym] = float(df.iloc[-1]["close"])
        for sym, mfeed in self._multi_tf_feeds.items():
            df = mfeed.get_window()
            if not df.empty:
                prices[sym] = float(df.iloc[-1]["close"])
        return prices

    def get_health(self) -> Dict[str, Any]:
        now = time.time()
        feeds: Dict[str, Any] = {}
        feed_healthy = True
        any_halted = False
        for sym, state in self._feed_state.items():
            last_bar = state.get("last_bar_ts")
            age_ms = None
            if last_bar is not None:
                age_ms = max(0.0, (now - last_bar.timestamp()) * 1000.0)
            halted = bool(state.get("halted"))
            healthy = (not halted) and state.get("out_of_order", 0) == 0
            if age_ms is not None:
                healthy = healthy and age_ms < max(2 * _INTERVAL_SECONDS.get(state.get("interval") or self._interval, 60) * 1000.0, 30000.0)
            feeds[sym] = {
                "healthy": healthy,
                "halted": halted,
                "halt_reason": str(state.get("halt_reason") or ""),
                "last_bar_ts": last_bar.isoformat() if last_bar is not None else "",
                "lag_ms": float(state.get("lag_ms", 0.0)),
                "gap_count": int(state.get("gap_count", 0)),
                "out_of_order": int(state.get("out_of_order", 0)),
                "interval": state.get("interval", self._interval),
            }
            feed_healthy = feed_healthy and healthy
            any_halted = any_halted or halted
        if any_halted:
            feed_healthy = False
        return {"feed_healthy": feed_healthy, "halted": any_halted, "feeds": feeds}

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "feed": {
                sym: {
                    "tick_count": int(state.get("tick_count", 0)),
                    "bar_count": int(state.get("bar_count", 0)),
                    "lag_ms": float(state.get("lag_ms", 0.0)),
                    "gap_count": int(state.get("gap_count", 0)),
                    "out_of_order": int(state.get("out_of_order", 0)),
                    "halted": bool(state.get("halted")),
                    "halt_reason": str(state.get("halt_reason") or ""),
                }
                for sym, state in self._feed_state.items()
            }
        }

    @property
    def symbols(self) -> List[str]:
        return list(self._feeds.keys()) + list(self._multi_tf_feeds.keys())

    def is_multi_tf(self, symbol: str) -> bool:
        return symbol in self._multi_tf_feeds

    def get_intervals(self, symbol: str) -> List[str]:
        mfeed = self._multi_tf_feeds.get(symbol)
        return mfeed.intervals if mfeed else [self._interval]

    async def stop_all(self) -> None:
        tasks = [f.stop() for f in self._feeds.values()]
        tasks += [f.stop() for f in self._multi_tf_feeds.values()]
        await asyncio.gather(*tasks, return_exceptions=True)

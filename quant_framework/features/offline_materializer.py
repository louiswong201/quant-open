"""Offline feature/data materialization utilities.

Uses ``DataManager`` for all I/O so that scan/backtest paths benefit from
the tiered storage hierarchy (mmap → Arrow → Parquet → CSV) and caching.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..data.data_manager import DataManager

logger = logging.getLogger(__name__)


class OfflineMaterializer:
    """Canonical offline loader shared by scan/backtest paths.

    Delegates every ``load_*`` call to ``DataManager`` which itself uses
    ``Dataset`` → tiered storage.  This guarantees identical data regardless
    of whether the caller is a live runner, a scan script, or a notebook.

    Files are looked up as ``<data_dir>/<interval>/<SYMBOL>_<interval>.*``
    (the layout written by ``examples/download_multi_tf_data.py``); the flat
    legacy layout ``<data_dir>/<SYMBOL>.*`` and ``daily/`` only count as 1d.
    """

    def __init__(self, data_dir: str | Path = "data") -> None:
        self._data_dir = str(data_dir)
        self._dm = DataManager(
            data_dir=self._data_dir,
            use_parquet=True,
            fast_io=True,
        )
        self._interval_dms: Dict[str, DataManager] = {}

    def _interval_source(self, symbol: str, interval: str) -> Tuple[Optional[DataManager], str]:
        """DataManager rooted at ``<data_dir>/<interval>`` and the storage key for symbol."""
        tf_dir = Path(self._data_dir) / interval
        if not tf_dir.is_dir():
            return None, ""
        dm = self._interval_dms.get(interval)
        if dm is None:
            dm = DataManager(data_dir=str(tf_dir), use_parquet=True, fast_io=True)
            self._interval_dms[interval] = dm
        return dm, f"{symbol}_{interval}"

    def load_frame(
        self,
        symbol: str,
        *,
        interval: str = "1d",
        min_bars: int = 0,
    ) -> pd.DataFrame:
        dm, key = self._interval_source(symbol, interval)
        df = dm.load_data(key, "", "") if dm is not None else None
        if (df is None or df.empty) and interval == "1d":
            df = self._dm.load_data(symbol, "", "")
        if df is None or df.empty:
            df = self._fallback_csv(symbol, interval)
        if df is not None and not df.empty and len(df) >= min_bars:
            return df
        return pd.DataFrame()

    def _fallback_csv(self, symbol: str, interval: str) -> pd.DataFrame:
        """Last-resort CSV load when no tiered storage file is available."""
        path = Path(self._data_dir)
        candidates = [path / interval / f"{symbol}_{interval}.csv"]
        if interval == "1d":
            candidates += [path / f"{symbol}.csv", path / "daily" / f"{symbol}.csv"]
        for file_path in candidates:
            if file_path.exists():
                try:
                    return pd.read_csv(file_path, parse_dates=["date"])
                except Exception:
                    return pd.read_csv(file_path)
        return pd.DataFrame()

    def load_ohlcv_arrays(
        self,
        symbol: str,
        *,
        interval: str = "1d",
        min_bars: int = 0,
    ) -> Dict[str, np.ndarray]:
        dm, key = self._interval_source(symbol, interval)
        arrays = dm.load_arrays(key, "", "") if dm is not None else {}
        if not arrays and interval == "1d":
            arrays = self._dm.load_arrays(symbol, "", "")
        if arrays and len(next(iter(arrays.values()))) >= min_bars:
            out: Dict[str, np.ndarray] = {}
            _MAP = {"close": "c", "open": "o", "high": "h", "low": "l", "volume": "v"}
            for src, dst in _MAP.items():
                if src in arrays:
                    out[dst] = np.ascontiguousarray(arrays[src], dtype=np.float64)
            if "date" in arrays:
                out["timestamps"] = arrays["date"]
            if all(k in out for k in ("c", "o", "h", "l")):
                return out

        df = self.load_frame(symbol, interval=interval, min_bars=min_bars)
        if df.empty:
            return {}
        required = ("close", "open", "high", "low")
        if any(col not in df.columns for col in required):
            return {}
        out = {
            "c": np.ascontiguousarray(df["close"].values, dtype=np.float64),
            "o": np.ascontiguousarray(df["open"].values, dtype=np.float64),
            "h": np.ascontiguousarray(df["high"].values, dtype=np.float64),
            "l": np.ascontiguousarray(df["low"].values, dtype=np.float64),
        }
        if "volume" in df.columns:
            out["v"] = np.ascontiguousarray(df["volume"].values, dtype=np.float64)
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
            out["timestamps"] = dates.to_numpy().astype("datetime64[s]").astype(np.float64)
        return out

    def load_ohlcv_frame_map(
        self,
        *,
        interval: str = "1d",
        min_bars: int = 0,
    ) -> Dict[str, pd.DataFrame]:
        root = Path(self._data_dir)
        tf_dir = root / interval
        normalized = {
            p.name.replace(f"_{interval}.csv", ""): p
            for p in tf_dir.glob(f"*_{interval}.csv")
        } if tf_dir.is_dir() else {}
        if interval == "1d":
            candidates = list(root.glob("*.csv"))
            daily_dir = root / "daily"
            if daily_dir.is_dir():
                candidates += list(daily_dir.glob("*.csv"))
            for file_path in candidates:
                normalized.setdefault(file_path.stem, file_path)
        frames: Dict[str, pd.DataFrame] = {}
        for symbol in sorted(normalized):
            df = self.load_frame(symbol, interval=interval, min_bars=min_bars)
            if not df.empty:
                if "date" in df.columns:
                    df = df.set_index("date")
                frames[symbol] = df
        return frames

    def load_ohlcv_array_map(
        self,
        *,
        interval: str = "1d",
        min_bars: int = 0,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        frames = self.load_ohlcv_frame_map(interval=interval, min_bars=min_bars)
        out: Dict[str, Dict[str, np.ndarray]] = {}
        for symbol, df in frames.items():
            if any(col not in df.columns for col in ("close", "open", "high", "low")):
                continue
            out[symbol] = {
                "c": np.ascontiguousarray(df["close"].values, dtype=np.float64),
                "o": np.ascontiguousarray(df["open"].values, dtype=np.float64),
                "h": np.ascontiguousarray(df["high"].values, dtype=np.float64),
                "l": np.ascontiguousarray(df["low"].values, dtype=np.float64),
            }
            if "volume" in df.columns:
                out[symbol]["v"] = np.ascontiguousarray(df["volume"].values, dtype=np.float64)
        return out

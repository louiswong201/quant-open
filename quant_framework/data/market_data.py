"""Unified market data contract for all execution paths.

Eliminates the divergence where different paths (backtest, live, kernel)
receive data in different formats. MarketData is the SINGLE data type
that flows from data layer to execution engine.

Design:
  - Frozen dataclass (immutable after construction)
  - All arrays are contiguous float64 (Numba/Rust compatible)
  - Validation at construction time (fail early, not mid-backtest)
  - Factory methods for common data sources (CSV, DataFrame, DataManager)
  - Timestamps always UTC-aware

Usage:
    md = MarketData.from_dataframe(df, symbol="BTC", interval="4h")
    md = MarketData.from_csv("data/BTC.csv", symbol="BTC")
    result = engine.run(md, strategy)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_INTERVALS = {"1m", "5m", "15m", "1h", "4h", "1d"}
_BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}


@dataclass(frozen=True)
class MarketData:
    """Unified market data container for backtest and live trading.

    All arrays have shape (T,) for single-symbol or (T, N) for multi-symbol.
    Immutable after construction to prevent accidental mutation.
    """

    closes: np.ndarray          # (T,) or (T, N) close prices
    opens: np.ndarray           # (T,) or (T, N) open prices
    highs: np.ndarray           # (T,) or (T, N) high prices
    lows: np.ndarray            # (T,) or (T, N) low prices
    volumes: np.ndarray         # (T,) or (T, N) bar volumes
    symbols: Tuple[str, ...]    # (N,) symbol names
    interval: str = "1d"        # Bar interval
    funding_rates: Optional[np.ndarray] = None  # (T,) or (T, N) funding rates
    timestamps: Optional[np.ndarray] = None     # (T,) UTC timestamps
    rolling_vol: Optional[np.ndarray] = None    # (T,) or (T, N) pre-computed vol
    open_interest: Optional[np.ndarray] = None        # (T,) or (T, N) open interest
    liquidation_volume: Optional[np.ndarray] = None   # (T,) or (T, N) liquidation volume
    borrow_rate: Optional[np.ndarray] = None          # (T,) or (T, N) borrow rate

    def __post_init__(self) -> None:
        """Validate data integrity at construction time."""
        n = len(self.closes)
        for name, arr in [("opens", self.opens), ("highs", self.highs),
                          ("lows", self.lows), ("volumes", self.volumes)]:
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != closes length {n}")

        if self.interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {_INTERVALS}, got '{self.interval}'")

        # Make arrays read-only
        for arr in [self.closes, self.opens, self.highs, self.lows, self.volumes]:
            if hasattr(arr, 'flags'):
                arr.flags.writeable = False

    @property
    def n_bars(self) -> int:
        return len(self.closes)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def bars_per_day(self) -> int:
        return _BARS_PER_DAY.get(self.interval, 1)

    def validate(self) -> List[str]:
        """Run data quality checks. Returns list of warnings/errors."""
        issues = []
        n = self.n_bars

        # NaN check
        for name, arr in [("closes", self.closes), ("opens", self.opens),
                          ("highs", self.highs), ("lows", self.lows)]:
            nan_pct = np.isnan(arr).mean() * 100
            if nan_pct > 5:
                issues.append(f"CRITICAL: {name} has {nan_pct:.1f}% NaN")
            elif nan_pct > 0:
                issues.append(f"WARNING: {name} has {nan_pct:.1f}% NaN")

        # OHLC consistency
        if self.closes.ndim == 1:
            bad_high = np.sum(self.highs < np.maximum(self.opens, self.closes))
            bad_low = np.sum(self.lows > np.minimum(self.opens, self.closes))
            if bad_high > 0:
                issues.append(f"WARNING: {bad_high} bars with high < max(open, close)")
            if bad_low > 0:
                issues.append(f"WARNING: {bad_low} bars with low > min(open, close)")

        # Zero volume
        if self.closes.ndim == 1:
            zero_vol_pct = (self.volumes == 0).mean() * 100
            if zero_vol_pct > 10:
                issues.append(f"CRITICAL: {zero_vol_pct:.1f}% zero volume bars")

        # Timestamp monotonicity
        if self.timestamps is not None:
            diffs = np.diff(self.timestamps)
            if np.any(diffs <= 0):
                issues.append("CRITICAL: timestamps not strictly monotonic increasing")

        # Stale prices (5+ consecutive identical closes)
        if self.closes.ndim == 1 and n > 5:
            diffs = np.diff(self.closes)
            max_run = 0
            run = 0
            for d in diffs:
                if abs(d) < 1e-10:
                    run += 1
                    max_run = max(max_run, run)
                else:
                    run = 0
            if max_run >= 5:
                issues.append(f"WARNING: {max_run} consecutive identical closes (stale data)")

        return issues

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        symbol: str = "ASSET",
        interval: str = "1d",
    ) -> MarketData:
        """Create from a single-symbol DataFrame with OHLCV columns."""
        closes = np.ascontiguousarray(df["close"].values, dtype=np.float64)
        opens = np.ascontiguousarray(df.get("open", df["close"]).values, dtype=np.float64)
        highs = np.ascontiguousarray(df.get("high", df["close"]).values, dtype=np.float64)
        lows = np.ascontiguousarray(df.get("low", df["close"]).values, dtype=np.float64)
        volumes = np.ascontiguousarray(df.get("volume", np.zeros(len(df))).values, dtype=np.float64)

        funding = None
        if "funding_rate" in df.columns:
            funding = np.ascontiguousarray(df["funding_rate"].values, dtype=np.float64)

        if hasattr(df.index, 'tz') and df.index.tz is None and pd.api.types.is_datetime64_any_dtype(df.index):
            # Localize naive timestamps to UTC
            try:
                df = df.copy()
                df.index = df.index.tz_localize('UTC')
            except Exception:
                pass  # Already localized or non-datetime index

        timestamps = None
        if hasattr(df.index, 'values') and pd.api.types.is_datetime64_any_dtype(df.index):
            timestamps = df.index.values.astype(np.int64)

        return cls(
            closes=closes, opens=opens, highs=highs, lows=lows,
            volumes=volumes, symbols=(symbol,), interval=interval,
            funding_rates=funding, timestamps=timestamps,
        )

    @classmethod
    def from_dict(
        cls,
        data_dict: Dict[str, pd.DataFrame],
        interval: str = "1d",
    ) -> MarketData:
        """Create from multi-symbol Dict[symbol, DataFrame]."""
        symbols = list(data_dict.keys())
        lengths = {s: len(df) for s, df in data_dict.items()}
        if len(set(lengths.values())) > 1:
            logger.warning("Symbol length mismatch: %s — truncating to %d bars", lengths, min(lengths.values()))
        n = min(len(df) for df in data_dict.values())

        closes = np.column_stack([
            np.ascontiguousarray(data_dict[s]["close"].values[:n], dtype=np.float64)
            for s in symbols
        ])
        opens = np.column_stack([
            np.ascontiguousarray(data_dict[s].get("open", data_dict[s]["close"]).values[:n], dtype=np.float64)
            for s in symbols
        ])
        highs = np.column_stack([
            np.ascontiguousarray(data_dict[s].get("high", data_dict[s]["close"]).values[:n], dtype=np.float64)
            for s in symbols
        ])
        lows = np.column_stack([
            np.ascontiguousarray(data_dict[s].get("low", data_dict[s]["close"]).values[:n], dtype=np.float64)
            for s in symbols
        ])
        volumes = np.column_stack([
            np.ascontiguousarray(data_dict[s].get("volume", np.zeros(n)).values[:n], dtype=np.float64)
            for s in symbols
        ])

        return cls(
            closes=closes, opens=opens, highs=highs, lows=lows,
            volumes=volumes, symbols=tuple(symbols), interval=interval,
        )

    @classmethod
    def from_csv(
        cls,
        path: str,
        symbol: str = "ASSET",
        interval: str = "1d",
        date_col: str = "date",
    ) -> MarketData:
        """Load from CSV file with OHLCV columns."""
        df = pd.read_csv(path, parse_dates=[date_col] if date_col else False)
        if date_col and date_col in df.columns:
            df = df.set_index(date_col)
        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = c.lower()
            if cl in ("close", "open", "high", "low", "volume", "funding_rate"):
                col_map[c] = cl
        df = df.rename(columns=col_map)
        return cls.from_dataframe(df, symbol=symbol, interval=interval)

    def to_dict_of_dataframes(self) -> Dict[str, pd.DataFrame]:
        """Convert back to Dict[symbol, DataFrame] for backward compatibility."""
        result = {}
        if self.closes.ndim == 1:
            idx = pd.RangeIndex(self.n_bars) if self.timestamps is None else pd.DatetimeIndex(self.timestamps)
            result[self.symbols[0]] = pd.DataFrame({
                "open": self.opens, "high": self.highs,
                "low": self.lows, "close": self.closes,
                "volume": self.volumes,
            }, index=idx)
        else:
            for j, sym in enumerate(self.symbols):
                idx = pd.RangeIndex(self.n_bars)
                result[sym] = pd.DataFrame({
                    "open": self.opens[:, j], "high": self.highs[:, j],
                    "low": self.lows[:, j], "close": self.closes[:, j],
                    "volume": self.volumes[:, j],
                }, index=idx)
        return result

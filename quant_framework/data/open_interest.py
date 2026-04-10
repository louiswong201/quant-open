"""Open Interest data loader for crypto perpetual futures.

Loads historical OI from CSV/Parquet and aligns to bar timestamps.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class OpenInterestLoader:
    """Load and align open interest data to OHLCV bar timestamps."""

    def __init__(self, data_dir: str = "data/oi"):
        self._data_dir = Path(data_dir)

    def load(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """Load OI data for symbol. Returns DataFrame with 'oi' column."""
        for ext in (".parquet", ".csv"):
            path = self._data_dir / f"{symbol}_oi{ext}"
            if path.exists():
                if ext == ".parquet":
                    df = pd.read_parquet(path)
                else:
                    df = pd.read_csv(path, parse_dates=["date"])
                if "date" in df.columns:
                    df = df.set_index("date")
                if start_date:
                    df = df[df.index >= start_date]
                if end_date:
                    df = df[df.index <= end_date]
                logger.info("Loaded OI for %s: %d rows", symbol, len(df))
                return df
        logger.debug("No OI data found for %s in %s", symbol, self._data_dir)
        return None

    @staticmethod
    def align_to_bars(
        oi_df: pd.DataFrame,
        bar_timestamps: np.ndarray,
        column: str = "oi",
    ) -> np.ndarray:
        """Align OI data to bar timestamps via forward-fill."""
        if oi_df is None or len(oi_df) == 0:
            return np.full(len(bar_timestamps), np.nan)

        oi_ts = oi_df.index.values.astype(np.int64)
        oi_vals = oi_df[column].values.astype(np.float64)
        bar_dt = bar_timestamps.astype(np.int64) if bar_timestamps.dtype != np.int64 else bar_timestamps

        idx = np.searchsorted(oi_ts, bar_dt, side="right") - 1
        idx = np.clip(idx, 0, len(oi_vals) - 1)
        result = oi_vals[idx].copy()
        result[bar_dt < oi_ts[0]] = np.nan
        return result

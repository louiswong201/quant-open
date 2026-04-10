"""Aggregated liquidation data loader for crypto futures.

Tracks forced liquidation volume per bar, useful for detecting
cascade events and market stress.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LiquidationLoader:
    """Load aggregated liquidation data per bar."""

    def __init__(self, data_dir: str = "data/liquidations"):
        self._data_dir = Path(data_dir)

    def load(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """Load liquidation data. Columns: liq_long_vol, liq_short_vol, liq_total_usd."""
        for ext in (".parquet", ".csv"):
            path = self._data_dir / f"{symbol}_liquidations{ext}"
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
                logger.info("Loaded liquidation data for %s: %d rows", symbol, len(df))
                return df
        logger.debug("No liquidation data found for %s", symbol)
        return None

    @staticmethod
    def align_to_bars(
        liq_df: pd.DataFrame,
        bar_timestamps: np.ndarray,
        column: str = "liq_total_usd",
    ) -> np.ndarray:
        """Align liquidation data to bar timestamps. Uses sum aggregation for intra-bar."""
        if liq_df is None or len(liq_df) == 0:
            return np.zeros(len(bar_timestamps))

        liq_ts = liq_df.index.values.astype(np.int64)
        liq_vals = liq_df[column].values.astype(np.float64)
        bar_dt = bar_timestamps.astype(np.int64) if bar_timestamps.dtype != np.int64 else bar_timestamps

        result = np.zeros(len(bar_dt))
        for j in range(len(bar_dt)):
            # Sum liquidations within this bar
            if j == 0:
                mask = liq_ts <= bar_dt[j]
            else:
                mask = (liq_ts > bar_dt[j - 1]) & (liq_ts <= bar_dt[j])
            result[j] = np.sum(liq_vals[mask])
        return result

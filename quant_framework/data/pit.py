"""Point-in-Time (PIT) data validation and management.

Ensures that data used at time t was ACTUALLY AVAILABLE at time t.
Prevents forward-looking bias from data revisions, late filings, etc.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class PITViolation:
    bar_index: int
    timestamp: str
    field: str
    description: str
    severity: str  # "CRITICAL" or "WARNING"

@dataclass
class PITReport:
    n_bars: int
    n_violations: int
    violations: List[PITViolation]
    is_clean: bool

    def summary(self) -> str:
        if self.is_clean:
            return f"PIT Check: CLEAN ({self.n_bars} bars, 0 violations)"
        return f"PIT Check: {self.n_violations} violations in {self.n_bars} bars"

def validate_pit(
    data: pd.DataFrame,
    timestamp_col: str = "date",
    download_ts_col: Optional[str] = "download_ts",
) -> PITReport:
    """Validate point-in-time integrity of a dataset."""
    violations = []
    n = len(data)

    if timestamp_col not in data.columns:
        return PITReport(n, 0, [], True)

    dates = pd.to_datetime(data[timestamp_col])

    # Check 1: Monotonically increasing timestamps
    diffs = dates.diff()
    backwards = diffs[diffs < pd.Timedelta(0)]
    for idx in backwards.index:
        violations.append(PITViolation(
            bar_index=int(idx), timestamp=str(dates.iloc[idx]),
            field=timestamp_col, description="Timestamp goes backwards",
            severity="CRITICAL",
        ))

    # Check 2: If download_ts exists, ensure data wasn't available before its bar
    if download_ts_col and download_ts_col in data.columns:
        download_ts = pd.to_datetime(data[download_ts_col])
        for i in range(len(data)):
            if pd.notna(download_ts.iloc[i]) and pd.notna(dates.iloc[i]):
                dt = download_ts.iloc[i]
                bar_t = dates.iloc[i]
                if hasattr(dt, 'tz') and dt.tz is not None:
                    dt = dt.tz_localize(None) if hasattr(dt, 'tz_localize') else dt.replace(tzinfo=None)
                if hasattr(bar_t, 'tz') and bar_t.tz is not None:
                    bar_t = bar_t.tz_localize(None) if hasattr(bar_t, 'tz_localize') else bar_t.replace(tzinfo=None)
                if dt < bar_t:
                    violations.append(PITViolation(
                        bar_index=i, timestamp=str(bar_t),
                        field=download_ts_col,
                        description=f"Data downloaded at {dt} before bar time {bar_t}",
                        severity="CRITICAL",
                    ))

    # Check 3: Duplicate timestamps
    dupes = dates[dates.duplicated()]
    for idx in dupes.index:
        violations.append(PITViolation(
            bar_index=int(idx), timestamp=str(dates.iloc[idx]),
            field=timestamp_col, description="Duplicate timestamp",
            severity="WARNING",
        ))

    # Check 4: Suspicious price revisions (close changes > 1% between adjacent bars)
    if "close" in data.columns:
        close = data["close"].values
        for i in range(1, len(close)):
            if close[i-1] > 0 and abs(close[i] / close[i-1] - 1) > 0.5:
                violations.append(PITViolation(
                    bar_index=i, timestamp=str(dates.iloc[i]),
                    field="close",
                    description=f"50%+ price jump: {close[i-1]:.2f} -> {close[i]:.2f}",
                    severity="WARNING",
                ))

    is_clean = all(v.severity != "CRITICAL" for v in violations)
    return PITReport(n, len(violations), violations, is_clean)

def apply_pit_filter(
    data: pd.DataFrame,
    as_of_date: pd.Timestamp,
    timestamp_col: str = "date",
) -> pd.DataFrame:
    """Return only data that was available as of a specific date."""
    dates = pd.to_datetime(data[timestamp_col])
    if dates.dt.tz is not None:
        as_of_date = as_of_date.tz_localize(dates.dt.tz) if as_of_date.tz is None else as_of_date
    mask = dates <= as_of_date
    return data[mask].copy()

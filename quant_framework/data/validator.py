"""Data quality validation — mandatory gate before any backtest or live signal.

Checks:
  1. Gap detection: missing bars, weekday gaps (equities), any gaps (crypto 24/7)
  2. Bad tick filter: price spikes > N sigma from rolling median
  3. Stale data: zero-volume bars, repeated close prices
  4. OHLC consistency: high >= max(open, close), low <= min(open, close)
  5. NaN audit: count and location of missing values
  6. Volume anomaly: bars with volume = 0 or extreme outliers

Usage::

    from quant_framework.data.validator import DataValidator

    v = DataValidator(asset_class="crypto")
    report = v.validate(df)   # df has columns: date, open, high, low, close, volume
    if report.has_critical:
        raise ValueError(f"Data quality: {report.summary}")
    # Optionally auto-clean:
    df_clean = v.clean(df)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DataQualityIssue:
    """Single data quality finding."""
    severity: str  # "CRITICAL" | "WARNING" | "INFO"
    category: str  # "gap" | "bad_tick" | "stale" | "ohlc" | "nan" | "volume"
    message: str
    bar_indices: List[int] = field(default_factory=list)

    @property
    def is_critical(self) -> bool:
        return self.severity == "CRITICAL"


@dataclass
class ValidationReport:
    """Aggregated data quality report."""
    symbol: str
    n_bars: int
    issues: List[DataQualityIssue] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(i.is_critical for i in self.issues)

    @property
    def n_critical(self) -> int:
        return sum(1 for i in self.issues if i.is_critical)

    @property
    def n_warnings(self) -> int:
        return sum(1 for i in self.issues if i.severity == "WARNING")

    @property
    def summary(self) -> str:
        if not self.issues:
            return f"{self.symbol}: {self.n_bars} bars — CLEAN"
        crit = self.n_critical
        warn = self.n_warnings
        parts = []
        if crit:
            parts.append(f"{crit} CRITICAL")
        if warn:
            parts.append(f"{warn} WARNING")
        return f"{self.symbol}: {self.n_bars} bars — {', '.join(parts)}"


class DataValidator:
    """Production-grade data quality validator.

    Parameters
    ----------
    asset_class : str
        "crypto" (24/7, no expected gaps) or "equity" (market hours only).
    bad_tick_sigma : float
        Price change > bad_tick_sigma * rolling_std is flagged as bad tick.
    max_stale_bars : int
        N consecutive bars with identical close → stale data warning.
    max_zero_volume_pct : float
        If >N% of bars have zero volume, flag as critical.
    rolling_window : int
        Window for rolling statistics (median, std) used in bad tick detection.
    """

    def __init__(
        self,
        asset_class: str = "crypto",
        bad_tick_sigma: float = 5.0,
        max_stale_bars: int = 5,
        max_zero_volume_pct: float = 0.10,
        rolling_window: int = 20,
    ) -> None:
        self.asset_class = asset_class
        self.bad_tick_sigma = bad_tick_sigma
        self.max_stale_bars = max_stale_bars
        self.max_zero_volume_pct = max_zero_volume_pct
        self.rolling_window = rolling_window

    def validate(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> ValidationReport:
        """Run all quality checks on OHLCV DataFrame.

        Expected columns: date (or index), open, high, low, close, volume.
        """
        report = ValidationReport(symbol=symbol, n_bars=len(df))

        if df.empty:
            report.issues.append(DataQualityIssue(
                "CRITICAL", "nan", "Empty DataFrame — no data to validate"))
            return report

        # Normalize column names
        cols = {c.lower().strip(): c for c in df.columns}
        close = df[cols.get("close", "close")].values.astype(np.float64)
        open_ = df[cols.get("open", "open")].values.astype(np.float64)
        high = df[cols.get("high", "high")].values.astype(np.float64)
        low = df[cols.get("low", "low")].values.astype(np.float64)
        volume = df[cols.get("volume", "volume")].values.astype(np.float64) if "volume" in cols else None

        # 1. NaN audit
        report.issues.extend(self._check_nans(close, open_, high, low, volume))

        # 2. OHLC consistency
        report.issues.extend(self._check_ohlc_consistency(open_, high, low, close))

        # 3. Bad tick detection
        report.issues.extend(self._check_bad_ticks(close))

        # 4. Stale data
        report.issues.extend(self._check_stale(close, volume))

        # 5. Volume anomalies
        if volume is not None:
            report.issues.extend(self._check_volume(volume))

        # 6. Gap detection
        if "date" in cols:
            dates = pd.to_datetime(df[cols["date"]])
            report.issues.extend(self._check_gaps(dates))
        elif hasattr(df.index, 'to_pydatetime'):
            try:
                dates = pd.to_datetime(df.index)
                report.issues.extend(self._check_gaps(dates))
            except Exception:
                pass

        if report.has_critical:
            logger.warning("DATA QUALITY [%s]: %s", symbol, report.summary)
        elif report.n_warnings > 0:
            logger.info("DATA QUALITY [%s]: %s", symbol, report.summary)

        return report

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Auto-clean common data issues. Returns cleaned copy.

        - Forward-fills NaN in OHLC (max 1 bar)
        - Clips bad ticks to rolling median ± N sigma
        - Replaces zero volume with NaN (so strategies can detect)
        """
        df = df.copy()
        cols = {c.lower().strip(): c for c in df.columns}

        # Forward-fill NaN (max 1 bar to avoid inventing data)
        for col_key in ("open", "high", "low", "close"):
            if col_key in cols:
                df[cols[col_key]] = df[cols[col_key]].ffill(limit=1)

        # Clip bad ticks
        if "close" in cols:
            close_col = cols["close"]
            close = df[close_col].astype(np.float64)
            rolling_med = close.rolling(self.rolling_window, min_periods=1).median()
            rolling_std = close.rolling(self.rolling_window, min_periods=1).std().fillna(close.std())
            rolling_std = rolling_std.clip(lower=1e-10)
            upper = rolling_med + self.bad_tick_sigma * rolling_std
            lower = rolling_med - self.bad_tick_sigma * rolling_std
            df[close_col] = close.clip(lower=lower, upper=upper)

        # Replace zero volume with NaN
        if "volume" in cols:
            vol_col = cols["volume"]
            df.loc[df[vol_col] <= 0, vol_col] = np.nan

        return df

    # ── Internal checks ──────────────────────────────────────

    def _check_nans(self, close, open_, high, low, volume) -> List[DataQualityIssue]:
        issues = []
        for name, arr in [("close", close), ("open", open_), ("high", high), ("low", low)]:
            nan_mask = ~np.isfinite(arr)
            n_nan = int(np.sum(nan_mask))
            if n_nan > 0:
                pct = n_nan / len(arr)
                sev = "CRITICAL" if pct > 0.05 else "WARNING"
                issues.append(DataQualityIssue(
                    sev, "nan",
                    f"{name}: {n_nan} NaN/Inf values ({pct:.1%})",
                    bar_indices=list(np.where(nan_mask)[0][:20])))
        if volume is not None:
            nan_mask = ~np.isfinite(volume)
            n_nan = int(np.sum(nan_mask))
            if n_nan > 0:
                issues.append(DataQualityIssue(
                    "WARNING", "nan",
                    f"volume: {n_nan} NaN/Inf values",
                    bar_indices=list(np.where(nan_mask)[0][:10])))
        return issues

    def _check_ohlc_consistency(self, open_, high, low, close) -> List[DataQualityIssue]:
        issues = []
        n = len(close)
        if n == 0:
            return issues

        # high >= max(open, close) and low <= min(open, close)
        valid = np.isfinite(open_) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
        high_ok = high[valid] >= np.maximum(open_[valid], close[valid]) - 1e-10
        low_ok = low[valid] <= np.minimum(open_[valid], close[valid]) + 1e-10
        hl_ok = high[valid] >= low[valid] - 1e-10

        n_high_bad = int(np.sum(~high_ok))
        n_low_bad = int(np.sum(~low_ok))
        n_hl_bad = int(np.sum(~hl_ok))

        if n_high_bad > 0:
            issues.append(DataQualityIssue(
                "CRITICAL", "ohlc",
                f"{n_high_bad} bars where high < max(open, close)"))
        if n_low_bad > 0:
            issues.append(DataQualityIssue(
                "CRITICAL", "ohlc",
                f"{n_low_bad} bars where low > min(open, close)"))
        if n_hl_bad > 0:
            issues.append(DataQualityIssue(
                "CRITICAL", "ohlc",
                f"{n_hl_bad} bars where high < low"))

        # Negative prices
        n_neg = int(np.sum(close[valid] <= 0))
        if n_neg > 0:
            issues.append(DataQualityIssue(
                "CRITICAL", "ohlc",
                f"{n_neg} bars with non-positive close price"))

        return issues

    def _check_bad_ticks(self, close) -> List[DataQualityIssue]:
        issues = []
        n = len(close)
        if n < self.rolling_window + 1:
            return issues

        valid = np.isfinite(close)
        if not np.any(valid):
            return issues

        # Use returns for bad tick detection
        returns = np.diff(close)
        returns = np.where(np.isfinite(returns), returns, 0.0)

        # Rolling std of returns
        if len(returns) < self.rolling_window:
            return issues

        # Simple expanding then rolling std
        rolling_std = pd.Series(returns).rolling(self.rolling_window, min_periods=5).std().values
        fallback_std = np.nanstd(returns) if np.nanstd(returns) > 1e-14 else 1e-8
        rolling_std = np.where(np.isfinite(rolling_std) & (rolling_std > 1e-14), rolling_std, fallback_std)

        bad_mask = np.abs(returns) > self.bad_tick_sigma * rolling_std
        n_bad = int(np.sum(bad_mask))
        if n_bad > 0:
            pct = n_bad / len(returns)
            sev = "CRITICAL" if pct > 0.01 else "WARNING"
            issues.append(DataQualityIssue(
                sev, "bad_tick",
                f"{n_bad} suspected bad ticks (>{self.bad_tick_sigma}σ moves, {pct:.2%} of bars)",
                bar_indices=list(np.where(bad_mask)[0][:20] + 1)))  # +1 for returns offset
        return issues

    def _check_stale(self, close, volume) -> List[DataQualityIssue]:
        issues = []
        n = len(close)
        if n < self.max_stale_bars + 1:
            return issues

        # Consecutive identical closes
        diffs = np.diff(close)
        max_run = 0
        current_run = 0
        for d in diffs:
            if abs(d) < 1e-14:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0

        if max_run >= self.max_stale_bars:
            issues.append(DataQualityIssue(
                "WARNING", "stale",
                f"{max_run} consecutive bars with identical close — possible stale data"))

        # Zero volume bars
        if volume is not None:
            n_zero = int(np.sum((volume <= 0) & np.isfinite(volume)))
            if n_zero > 0:
                pct = n_zero / n
                sev = "CRITICAL" if pct > self.max_zero_volume_pct else "WARNING"
                issues.append(DataQualityIssue(
                    sev, "stale",
                    f"{n_zero} zero-volume bars ({pct:.1%})"))

        return issues

    def _check_volume(self, volume) -> List[DataQualityIssue]:
        issues = []
        valid = volume[np.isfinite(volume) & (volume > 0)]
        if len(valid) < 20:
            return issues

        # Extreme volume outliers (> 10x median)
        median_vol = np.median(valid)
        if median_vol > 0:
            extreme = valid > 10 * median_vol
            n_extreme = int(np.sum(extreme))
            if n_extreme > 0:
                issues.append(DataQualityIssue(
                    "INFO", "volume",
                    f"{n_extreme} bars with volume > 10x median ({median_vol:.0f})"))
        return issues

    def _check_gaps(self, dates: pd.DatetimeIndex) -> List[DataQualityIssue]:
        issues = []
        if len(dates) < 2:
            return issues

        diffs = dates.diff()[1:]
        median_diff = diffs.median()

        if self.asset_class == "crypto":
            # Crypto 24/7: any gap > 2x median is suspicious
            threshold = median_diff * 2.5
        else:
            # Equity: gaps on weekends/holidays expected, but >3 trading days unusual
            threshold = median_diff * 4

        gaps = diffs > threshold
        n_gaps = int(gaps.sum())
        if n_gaps > 0:
            pct = n_gaps / len(diffs)
            sev = "WARNING" if n_gaps < 5 else "CRITICAL"
            gap_dates = dates[1:][gaps]
            issues.append(DataQualityIssue(
                sev, "gap",
                f"{n_gaps} data gaps detected (>{threshold})",
                bar_indices=list(np.where(gaps.values)[0][:20])))
        return issues


def validate_pit(df: pd.DataFrame, signal_date: Optional[str] = None) -> dict:
    """Check point-in-time integrity of a DataFrame.

    Verifies that a 'download_ts' column exists and that no data was
    downloaded after the signal_date (which would be future information leakage).

    Returns dict with: has_pit_column, n_leaking_rows, is_clean.
    """
    result = {"has_pit_column": False, "n_leaking_rows": 0, "is_clean": True}

    if "download_ts" not in df.columns:
        result["has_pit_column"] = False
        result["is_clean"] = signal_date is None  # Clean only if no signal_date check needed
        return result

    result["has_pit_column"] = True

    if signal_date is not None:
        sig_ts = pd.Timestamp(signal_date)
        dl_ts = pd.to_datetime(df["download_ts"])
        leaking = (dl_ts > sig_ts).sum()
        result["n_leaking_rows"] = int(leaking)
        result["is_clean"] = leaking == 0

    return result

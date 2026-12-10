"""
Regression tests for the feature store: a re-sent live bar must not
advance online state, and offline loads must read the requested interval.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from quant_framework.features.offline_materializer import OfflineMaterializer
from quant_framework.features.online_engine import OnlineFeatureEngine

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _ohlcv(n: int, seed: int = 0, freq: str = "D", start: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, n)))
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.lognormal(8.0, 0.5, n),
    })


class TestOnlineFeatureEngine:
    def _arrays(self, df, n):
        return {k: df[k].values[:n].astype(np.float64) for k in ("open", "high", "low", "close", "volume")}

    def test_resent_bar_does_not_advance_state(self):
        df = _ohlcv(400)
        a = lambda n: self._arrays(df, n)
        ts = lambda n: T0 + timedelta(days=n - 1)

        e = OnlineFeatureEngine()
        e.update("BTC", "1d", a(300), event_time=ts(300))
        s1 = e.update("BTC", "1d", a(301), event_time=ts(301)).values
        s2 = e.update("BTC", "1d", a(301), event_time=ts(301)).values
        assert s2 == s1
        s3 = e.update("BTC", "1d", a(302), event_time=ts(302)).values

        ref = OnlineFeatureEngine()
        ref.update("BTC", "1d", a(300), event_time=ts(300))
        ref.update("BTC", "1d", a(301), event_time=ts(301))
        assert s3 == ref.update("BTC", "1d", a(302), event_time=ts(302)).values

    def test_out_of_order_bar_is_ignored(self):
        df = _ohlcv(400, seed=1)
        a = lambda n: self._arrays(df, n)
        e = OnlineFeatureEngine()
        e.update("ETH", "1h", a(300), event_time=T0 + timedelta(hours=299))
        s1 = e.update("ETH", "1h", a(301), event_time=T0 + timedelta(hours=300)).values
        stale = e.update("ETH", "1h", a(300), event_time=T0 + timedelta(hours=299)).values
        assert stale == s1
        assert e.latest("ETH", "1h").values == s1


class TestOfflineMaterializer:
    def _write(self, root, df, interval, symbol="BTC"):
        d = root / interval
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / f"{symbol}_{interval}.csv", index=False)

    def test_reads_downloader_1d_layout(self, tmp_path):
        daily = _ohlcv(120, seed=2)
        self._write(tmp_path, daily, "1d")
        om = OfflineMaterializer(tmp_path)
        df = om.load_frame("BTC", interval="1d")
        assert len(df) == len(daily)
        np.testing.assert_allclose(df["close"].values, daily["close"].values)
        assert "BTC" in om.load_ohlcv_frame_map(interval="1d")
        assert len(om.load_ohlcv_arrays("BTC", interval="1d")["c"]) == len(daily)

    def test_intraday_request_ignores_flat_daily_file(self, tmp_path):
        daily = _ohlcv(90, seed=3)
        daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
        hourly = _ohlcv(500, seed=4, freq="h", start=50.0)
        daily.to_csv(tmp_path / "BTC.csv", index=False)
        self._write(tmp_path, hourly, "1h")
        om = OfflineMaterializer(tmp_path)

        df = om.load_frame("BTC", interval="1h")
        assert len(df) == len(hourly)
        np.testing.assert_allclose(df["close"].values, hourly["close"].values)
        assert len(om.load_ohlcv_arrays("BTC", interval="1h")["c"]) == len(hourly)
        assert len(om.load_frame("BTC", interval="1d")) == len(daily)

    def test_missing_interval_returns_empty(self, tmp_path):
        _ohlcv(90, seed=5).to_csv(tmp_path / "BTC.csv", index=False)
        om = OfflineMaterializer(tmp_path)
        assert om.load_frame("BTC", interval="4h").empty
        assert om.load_ohlcv_arrays("BTC", interval="4h") == {}

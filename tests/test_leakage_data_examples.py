"""
Regression tests for the data downloader and the multi-TF example: no
still-forming bar is written, a geo-blocked Binance host falls back to the
public mirror, the coin list matches the backtest pipeline, stock bars are
not merged across sessions, and the example reads what the downloader writes.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import quant_framework

REPO_ROOT = Path(quant_framework.__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"


def _load_example(name: str):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dl():
    return _load_example("download_multi_tf_data")


class _Resp:
    def __init__(self, status: int, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


def _klines(now_ms: int, n: int = 3) -> list:
    """n hourly klines; the last one opened in the current hour and is still forming."""
    hour = 3_600_000
    current_open = now_ms - now_ms % hour
    out = []
    for j in range(n - 1, -1, -1):
        t = current_open - j * hour
        out.append([t, "100", "101", "99", "100.5", "10", t + hour - 1, "0", 1, "0", "0", "0"])
    return out


class TestBinanceDownload:
    def test_still_forming_kline_is_dropped(self, dl, monkeypatch):
        now_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
        payload = _klines(now_ms)
        seen = []

        def fake_get(url, params=None, timeout=None):
            seen.append(url)
            return _Resp(200, payload)

        monkeypatch.setattr(dl.requests, "get", fake_get)
        df = dl.download_binance("BTCUSDT", "1h", 1)
        assert seen and "/fapi/v1/klines" in seen[0]

        assert len(df) == len(payload) - 1
        last_close = df["date"].iloc[-1] + pd.Timedelta(hours=1)
        assert last_close <= pd.Timestamp.now(tz="UTC")

    def test_http_451_falls_back_to_public_mirror(self, dl, monkeypatch):
        now_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
        payload = _klines(now_ms)
        hosts = []

        def fake_get(url, params=None, timeout=None):
            hosts.append(url.split("/fapi/")[0] if "/fapi/" in url else url.split("/api/")[0])
            if "fapi.binance.com" in url:
                return _Resp(451, {"code": 0, "msg": "Service unavailable from a restricted location"})
            return _Resp(200, payload)

        monkeypatch.setattr(dl.requests, "get", fake_get)
        if hasattr(dl, "BINANCE_HOSTS"):
            monkeypatch.setattr(dl, "BINANCE_HOSTS", ["https://fapi.binance.com", "https://www.binance.com"])
        df = dl.download_binance("BTCUSDT", "1h", 1)

        assert not df.empty
        assert hosts[-1] == "https://www.binance.com"

    def test_other_http_errors_still_raise(self, dl, monkeypatch):
        monkeypatch.setattr(dl.requests, "get", lambda url, params=None, timeout=None: _Resp(500))
        with pytest.raises(requests.HTTPError):
            dl.download_binance("BTCUSDT", "1h", 1)

    def test_downloads_the_coins_the_backtest_pipeline_uses(self, dl):
        tree = ast.parse((REPO_ROOT / "scripts" / "comprehensive_backtest.py").read_text())
        pipeline = next(
            ast.literal_eval(node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "CRYPTO_SYMBOLS" for t in node.targets)
        )
        downloaded = {s.replace("USDT", "") for s in dl.CRYPTO_SYMBOLS}
        assert set(pipeline) <= downloaded


class TestStockBars:
    def _hourly_sessions(self, days: int = 3) -> pd.DataFrame:
        rows = []
        for d in pd.bdate_range("2024-03-04", periods=days):
            for k, hhmm in enumerate(["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]):
                rows.append({
                    "date": f"{d.date()} {hhmm}:00-05:00",
                    "open": 100.0 + k, "high": 101.0 + k, "low": 99.0 + k,
                    "close": 100.5 + k, "volume": 1000.0,
                })
        return pd.DataFrame(rows)

    def test_4h_resample_never_spans_two_sessions(self, dl, tmp_path):
        src = tmp_path / "SPY_1h.csv"
        self._hourly_sessions().to_csv(src, index=False)
        out = dl.resample_ohlcv(src, 4)

        # 7 regular-session hourly bars per day -> one 4-bar and one 3-bar 4h bar
        assert len(out) == 6
        assert out["date"].str[11:16].tolist() == ["09:30", "13:30"] * 3
        assert out["open"].tolist() == [100.0, 104.0] * 3
        assert out["close"].tolist() == [103.5, 106.5] * 3

    def test_live_bar_is_dropped(self, dl):
        if not hasattr(dl, "drop_unclosed"):
            pytest.fail("downloader keeps the still-forming yfinance bar (no closed-bar filter)")
        df = pd.DataFrame({"date": pd.to_datetime(["2024-03-04 14:30", "2024-03-04 15:30"]).tz_localize("America/New_York"),
                           "close": [1.0, 2.0]})
        now = pd.Timestamp("2024-03-04 15:45", tz="America/New_York")
        kept = dl.drop_unclosed(df, pd.Timedelta(hours=1), now=now)
        assert kept["close"].tolist() == [1.0]


class TestMultiTfExample:
    def test_loads_daily_bars_from_downloader_layout(self, tmp_path, monkeypatch):
        ex = _load_example("multi_tf_backtest_example")
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 50)))
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=50, freq="D", tz="UTC"),
            "open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1.0,
        })
        for interval in ("1h", "4h", "1d"):
            (tmp_path / interval).mkdir()
            df.to_csv(tmp_path / interval / f"BTC_{interval}.csv", index=False)
        monkeypatch.setattr(ex, "DATA_DIR", tmp_path)

        loaded = ex.load_tf_data("BTC", "1d")
        assert loaded is not None and len(loaded) == 50

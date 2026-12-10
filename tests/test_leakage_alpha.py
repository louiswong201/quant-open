"""
Look-ahead regression tests for alpha factors (VPIN, lead-lag ratio).

A factor is causal when its value at bar t only depends on bars <= t:
values before a cut point T must be identical whether the series is
truncated at T, continues normally, or continues with unrelated data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_framework
from quant_framework.alpha.cross_asset import _lead_lag_ratio_numba, _to_returns
from quant_framework.alpha.order_flow import _vpin_numba

try:
    import quant_core
except ImportError:
    quant_core = None

DATA_DIR = Path(quant_framework.__file__).resolve().parents[1] / "data"
needs_rust = pytest.mark.skipif(quant_core is None, reason="quant_core not built")


def _synthetic(n: int = 800, seed: int = 7):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    volume = rng.lognormal(10.0, 0.6, n)
    return close, volume


def _load(symbol: str, interval: str):
    path = DATA_DIR / interval / f"{symbol}_{interval}.csv"
    if not path.exists():
        pytest.skip(f"{path} not available")
    df = pd.read_csv(path)
    return (np.ascontiguousarray(df["close"].values, dtype=np.float64),
            np.ascontiguousarray(df["volume"].values, dtype=np.float64))


def _python_vpin(close, volume, n_buckets):
    return _vpin_numba(close, volume, n_buckets)


def _rust_vpin(close, volume, n_buckets):
    return quant_core.rust_vpin(close, volume, n_buckets)


def _assert_causal(fn, close, volume, cuts, n_buckets=50, seed=11):
    full = fn(close, volume, n_buckets)
    rng = np.random.default_rng(seed)
    for t in cuts:
        trunc = fn(close[:t].copy(), volume[:t].copy(), n_buckets)
        np.testing.assert_array_equal(full[:t], trunc, err_msg=f"truncated at T={t}")

        c_pert, v_pert = close.copy(), volume.copy()
        c_pert[t:] = close[t - 1] * np.exp(np.cumsum(rng.normal(0.0, 0.05, len(close) - t)))
        v_pert[t:] = volume[t:] * rng.uniform(0.1, 10.0, len(close) - t)
        pert = fn(c_pert, v_pert, n_buckets)
        np.testing.assert_array_equal(full[:t], pert[:t], err_msg=f"future perturbed at T={t}")


class TestVPINCausality:
    def test_python_vpin_truncation_and_perturbation(self):
        close, volume = _synthetic()
        _assert_causal(_python_vpin, close, volume, cuts=[60, 200, 455, 799])

    @needs_rust
    def test_rust_vpin_truncation_and_perturbation(self):
        close, volume = _synthetic()
        _assert_causal(_rust_vpin, close, volume, cuts=[60, 200, 455, 799])

    def test_trailing_incomplete_bucket_is_not_emitted(self):
        # A volume spike makes the expanding bucket size large; the quiet
        # bars after it cannot fill a bucket, so the last bar has no value.
        close = 100.0 + np.arange(40, dtype=np.float64)
        volume = np.concatenate([np.full(20, 10.0), [10_000.0], np.full(19, 10.0)])
        out = _python_vpin(close, volume, 5)
        assert np.isnan(out[-1])
        assert np.all(np.isnan(out[21:]))
        if quant_core is not None:
            np.testing.assert_array_equal(out, _rust_vpin(close, volume, 5))

    def test_values_are_bounded(self):
        close, volume = _synthetic()
        out = _python_vpin(close, volume, 50)
        valid = out[~np.isnan(out)]
        assert len(valid) > 0
        assert np.all((valid >= 0.0) & (valid <= 1.0))


@needs_rust
class TestVPINParity:
    @pytest.mark.parametrize("n_buckets", [5, 50, 200])
    def test_python_matches_rust_synthetic(self, n_buckets):
        close, volume = _synthetic(seed=n_buckets)
        np.testing.assert_array_equal(
            _python_vpin(close, volume, n_buckets), _rust_vpin(close, volume, n_buckets))

    def test_python_matches_rust_short_window(self):
        # MicrostructureMomentum evaluates VPIN on a ~110-bar trailing window.
        close, volume = _synthetic(n=110, seed=3)
        np.testing.assert_array_equal(_python_vpin(close, volume, 50), _rust_vpin(close, volume, 50))


class TestVPINRealData:
    @pytest.mark.parametrize("symbol,interval", [("BTC", "1h"), ("ETH", "1h"), ("BTC", "4h"), ("ETH", "4h")])
    def test_python_vpin_causal(self, symbol, interval):
        close, volume = _load(symbol, interval)
        n = len(close)
        _assert_causal(_python_vpin, close, volume, cuts=[n // 4, n // 2, n - 1])

    @needs_rust
    @pytest.mark.parametrize("symbol,interval", [("BTC", "1h"), ("ETH", "1h"), ("BTC", "4h"), ("ETH", "4h")])
    def test_rust_vpin_causal_and_matches_python(self, symbol, interval):
        close, volume = _load(symbol, interval)
        n = len(close)
        _assert_causal(_rust_vpin, close, volume, cuts=[n // 4, n // 2, n - 1])
        np.testing.assert_array_equal(_python_vpin(close, volume, 50), _rust_vpin(close, volume, 50))


class TestLeadLagRatio:
    def _pair(self, n=400, seed=5):
        rng = np.random.default_rng(seed)
        a = rng.normal(0.0, 0.01, n)
        b = np.empty(n)
        b[0] = 0.0
        b[1:] = -0.6 * a[:-1] + rng.normal(0.0, 0.01, n - 1)
        close_a = 100.0 * np.exp(np.cumsum(a))
        close_b = 50.0 * np.exp(np.cumsum(b))
        return close_a, close_b

    def test_ratio_is_non_negative(self):
        close_a, close_b = self._pair()
        out = _lead_lag_ratio_numba(_to_returns(close_a), _to_returns(close_b), 30)
        valid = out[~np.isnan(out)]
        assert len(valid) > 0
        assert np.all(valid >= 0.0)

    def test_zero_denominator_is_nan(self):
        flat = np.full(60, 100.0)
        out = _lead_lag_ratio_numba(_to_returns(flat), _to_returns(flat), 20)
        assert np.all(np.isnan(out))

    @needs_rust
    def test_python_matches_rust(self):
        close_a, close_b = self._pair()
        py = _lead_lag_ratio_numba(_to_returns(close_a), _to_returns(close_b), 30)
        rs = quant_core.rust_lead_lag_ratio(close_a, close_b, 30)
        np.testing.assert_array_equal(py, rs)

        flat = np.full(60, 100.0)
        np.testing.assert_array_equal(
            _lead_lag_ratio_numba(_to_returns(flat), _to_returns(flat), 20),
            quant_core.rust_lead_lag_ratio(flat, flat, 20))

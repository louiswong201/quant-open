"""Nested outer folds re-select on the prefix and never see the outer test."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import quant_framework
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.robust_scan import RobustScanResult

_SCRIPT = Path(quant_framework.__file__).resolve().parents[1] / "scripts" / "comprehensive_backtest.py"


def _load():
    spec = importlib.util.spec_from_file_location("comprehensive_backtest_nested", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cb = _load()


def _series(n=800, seed=3):
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0004, 0.012, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC"),
        "open": open_,
        "high": np.maximum(open_, close) * 1.003,
        "low": np.minimum(open_, close) * 0.997,
        "close": close,
        "volume": 1000.0,
        "funding_rate": np.zeros(n),
    })
    arrays = cb.df_to_arrays(df)
    return df, arrays


def test_nested_selection_never_receives_outer_test_bars(monkeypatch):
    df, arrays = _series()
    dates = {"AAA": pd.DatetimeIndex(df["date"]), "BBB": pd.DatetimeIndex(df["date"])}
    data = {"AAA": arrays, "BBB": {k: v.copy() for k, v in arrays.items()}}
    seen = []

    def fake_scan(symbols, data, config, **kwargs):
        n = len(next(iter(data.values()))["c"])
        seen.append(n)
        return RobustScanResult(
            per_symbol={
                sym: {"MA": {
                    "params": (5, 20), "oos_ret": 10.0, "sharpe": 1.2, "dsr_p": 0.99,
                    "wf_score": 1.2, "ann_ret": 10.0, "oos_dd": 5.0, "oos_trades": 20,
                    "mc_mean": 1.0, "mc_pct_positive": 0.8, "bootstrap_mean": 1.0,
                }}
                for sym in symbols
            },
            total_combos=1,
            n_trials=10,
            role="selection",
        )

    monkeypatch.setattr(cb, "run_robust_scan", fake_scan)
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    nested = cb.nested_outer_folds(
        data, dates, cfg, fast=True, windows=[(0.3, 0.5, 0.7), (0.5, 0.7, 0.9)],
    )
    assert len(seen) == 2
    for fold, prefix_n in zip(nested["folds"], seen):
        assert prefix_n == fold["prefix_end"]
        assert prefix_n < fold["test_start"]
        assert fold["n_pass"] == 2
        for sleeve in fold["sleeves"].values():
            assert sleeve["equity"].index[0] >= dates["AAA"][fold["test_start"]]
            assert sleeve["equity"].index[-1] <= dates["AAA"][fold["test_end"] - 1]


def test_outer_test_prices_do_not_change_that_fold_selection(monkeypatch):
    df, arrays = _series()
    dates = {"AAA": pd.DatetimeIndex(df["date"])}
    data = {"AAA": arrays}
    chosen = []

    def fake_scan(symbols, data, config, **kwargs):
        # Record the last prefix close so a later shock past the prefix is visible
        # only if the scan was given those bars.
        chosen.append(float(data["AAA"]["c"][-1]))
        return RobustScanResult(
            per_symbol={"AAA": {"MA": {
                "params": (5, 20), "oos_ret": 10.0, "sharpe": 1.2, "dsr_p": 0.99,
                "wf_score": 1.2, "ann_ret": 10.0, "oos_dd": 5.0, "oos_trades": 20,
                "mc_mean": 1.0, "mc_pct_positive": 0.8, "bootstrap_mean": 1.0,
            }}},
            total_combos=1, n_trials=4, role="selection",
        )

    monkeypatch.setattr(cb, "run_robust_scan", fake_scan)
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    windows = [(0.4, 0.6, 0.8)]
    cb.nested_outer_folds(data, dates, cfg, fast=True, windows=windows)
    shocked = {"AAA": {k: v.copy() for k, v in arrays.items()}}
    shocked["AAA"]["c"][int(len(df) * 0.6):] *= 1.5
    shocked["AAA"]["h"][int(len(df) * 0.6):] *= 1.5
    cb.nested_outer_folds(shocked, dates, cfg, fast=True, windows=windows)
    assert chosen[0] == chosen[1]

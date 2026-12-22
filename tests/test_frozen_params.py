"""Frozen Phase-2 configs, no holdout re-search, grid-sized DSR."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_framework
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernels import DEFAULT_PARAM_GRIDS
from quant_framework.backtest.robust_scan import (
    RobustScanResult,
    planned_grid_trials,
    run_robust_scan,
    split_selection_eval_windows,
)

_SCRIPT = Path(quant_framework.__file__).resolve().parents[1] / "scripts" / "comprehensive_backtest.py"


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("comprehensive_backtest_frozen", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cb = _load_pipeline()


def _ohlcv_df(n=800, seed=3, start="2024-01-01"):
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.015, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n, freq="4h", tz="UTC"),
        "open": open_,
        "high": np.maximum(open_, close) * 1.004,
        "low": np.minimum(open_, close) * 0.996,
        "close": close,
        "volume": rng.uniform(1e3, 2e3, n),
        "funding_rate": np.zeros(n),
    })


def _arrays(df):
    out = {k: np.ascontiguousarray(df[col].values, dtype=np.float64)
           for k, col in (("c", "close"), ("o", "open"), ("h", "high"), ("l", "low"))}
    if "funding_rate" in df.columns:
        out["funding"] = np.ascontiguousarray(df["funding_rate"].values, dtype=np.float64)
    else:
        out["funding"] = np.zeros(len(df), dtype=np.float64)
    return out


def _synth(n=600, seed=1):
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    return {
        "c": np.ascontiguousarray(close),
        "o": np.ascontiguousarray(open_),
        "h": np.ascontiguousarray(np.maximum(open_, close) * 1.002),
        "l": np.ascontiguousarray(np.minimum(open_, close) * 0.998),
        "funding": np.zeros(n, dtype=np.float64),
    }


def _selected(symbol="TEST", strategy="MA", params=(5, 20), score=1.0):
    return cb.SelectedStrategy(
        symbol=symbol, strategy=strategy, params=params, oos_ret=0.0, sharpe=score,
        dsr_p=0.96, wf_score=score, ann_ret=0.0, oos_dd=0.0, oos_trades=10,
        mc_mean=0.0, mc_pct_positive=1.0, bootstrap_mean=0.0,
    )


def _info(sharpe, dsr_p, trades=30, mc_pos=0.8, params=(5, 20)):
    return {
        "params": params, "oos_ret": 10.0, "sharpe": sharpe, "dsr_p": dsr_p,
        "wf_score": sharpe, "ann_ret": 10.0, "oos_dd": 5.0, "oos_trades": trades,
        "mc_mean": 1.0, "mc_pct_positive": mc_pos, "bootstrap_mean": 1.0,
    }


def test_phase2_default_dsr_gate_is_fail_closed_at_095():
    assert cb.DEFAULT_MIN_DSR_P == 0.95
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(1.2, dsr_p=0.94)}})
    assert cb.phase2_select(scan).strategies == []
    scan_ok = RobustScanResult(per_symbol={"BTC": {"MA": _info(1.2, dsr_p=0.95)}})
    assert [s.strategy for s in cb.phase2_select(scan_ok).strategies] == ["MA"]


def test_phase2_old_010_dsr_no_longer_passes_strict():
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(1.2, dsr_p=0.50)}})
    assert cb.phase2_select(scan).strategies == []
    relaxed = cb.phase2_select(scan, allow_relaxed=True)
    assert relaxed.mode == "relaxed"


def test_phase3_frozen_params_ignore_eval_window_prices(monkeypatch):
    """Holdout prices may change the score; they must not change the params."""
    df = _ohlcv_df(n=900)
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    split = split_selection_eval_windows()
    frozen = (8, 34)
    seen = []
    real = cb.frozen_eval_equity

    def spy(strategy, params, D, dates, config, splits):
        seen.append(tuple(params))
        return real(strategy, params, D, dates, config, splits)

    monkeypatch.setattr(cb, "frozen_eval_equity", spy)
    (res,) = cb.phase3_detailed(
        [_selected(params=frozen)], {"TEST": _arrays(df)},
        {"TEST": pd.DatetimeIndex(df["date"])}, cfg, window_split=split,
    )
    shocked = df.copy()
    cut = int(len(df) * split.evaluation_test_start_frac)
    shocked.loc[cut:, "close"] *= 1.25
    shocked.loc[cut:, "high"] *= 1.25
    (res2,) = cb.phase3_detailed(
        [_selected(params=frozen)], {"TEST": _arrays(shocked)},
        {"TEST": pd.DatetimeIndex(shocked["date"])}, cfg, window_split=split,
    )
    assert seen == [frozen, frozen]
    assert tuple(res.params) == tuple(res2.params) == frozen
    assert res.equity.iloc[-1] != res2.equity.iloc[-1]


def test_phase3_warmup_does_not_score_selection_bars():
    df = _ohlcv_df(n=1000)
    n = len(df)
    dates = pd.DatetimeIndex(df["date"])
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    split = split_selection_eval_windows()
    (res,) = cb.phase3_detailed(
        [_selected()], {"TEST": _arrays(df)}, {"TEST": dates}, cfg, window_split=split,
    )
    first_eval_test = int(n * split.evaluation_windows[0][1])
    assert res.equity.index[0] == dates[first_eval_test]
    assert res.equity.index[-1] == dates[-1]
    assert res.equity.index[0] >= dates[int(n * split.eval_start_frac)]


def _detailed(symbol, strategy, equity, score_order=0):
    return cb.DetailedResult(
        symbol=symbol, strategy=strategy, params=(1,), metrics={},
        equity=equity, n_trades=1,
    )


def test_phase4_does_not_reselect_sleeves_from_holdout_sharpe():
    n = 600
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    rng = np.random.RandomState(0)
    # AAA winner from Phase 2 is MA; RSI looks better on the first holdout half.
    aaa_ma = np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    aaa_rsi = aaa_ma.copy()
    aaa_rsi[n // 2:] *= np.linspace(1.0, 1.4, n - n // 2)
    bbb = np.cumprod(1 + rng.normal(0.0001, 0.012, n))
    detailed = [
        _detailed("AAA", "MA", pd.Series(aaa_ma, index=idx)),
        _detailed("AAA", "RSI", pd.Series(aaa_rsi, index=idx)),
        _detailed("BBB", "MA", pd.Series(bbb, index=idx)),
    ]
    ports = cb.phase4_portfolio(detailed, 2190.0, n_blocks=2)
    assert ports
    for p in ports:
        assert p.strategy_map["AAA"] == "MA"
        assert all(rb["strategies"]["AAA"] == "MA" for rb in p.rebalances)


def test_planned_grid_trials_counts_windows_and_symbols():
    n = planned_grid_trials(["MA", "MESA"], None, n_windows=3, n_symbols=9)
    expect = (len(DEFAULT_PARAM_GRIDS["MA"]) + len(DEFAULT_PARAM_GRIDS["MESA"])) * 3 * 9
    assert n == expect


def test_robust_scan_dsr_uses_grid_trial_count():
    split = split_selection_eval_windows()
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    grids = {"MA": [(5, 20), (10, 30)], "MESA": [(0.5, 0.05)]}
    data = {"AAA": _synth(seed=1), "BBB": _synth(seed=2)}
    result = run_robust_scan(
        ["AAA", "BBB"], data, cfg,
        strategies=["MA", "MESA"],
        param_grids=grids,
        wf_windows=list(split.selection_windows),
        n_mc_paths=0, n_shuffle_paths=0, n_bootstrap_paths=0,
        role="selection",
        eval_start_frac=split.eval_start_frac,
        parallel_symbols="serial",
    )
    planned = planned_grid_trials(["MA", "MESA"], grids, len(split.selection_windows), 2)
    assert result.n_trials == max(result.total_combos, planned)
    assert result.n_trials >= 3 * 2 * 2  # 3 combos × 3 windows × 2 symbols, minus any failed cnt
    for strats in result.per_symbol.values():
        for info in strats.values():
            assert info["n_trials"] == result.n_trials
            assert "_dsr_n_obs" not in info
            # Grid-sized deflation cannot look like the old ~2-strategy trial count.
            assert info["n_trials"] > 2

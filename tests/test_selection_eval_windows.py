"""Selection vs evaluation walk-forward window separation."""

from __future__ import annotations

import numpy as np
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.robust_scan import (
    COMPACT_WF_WINDOWS,
    DEFAULT_EVAL_START_FRAC,
    DEFAULT_WF_WINDOWS,
    cpcv_splits,
    run_cpcv_scan,
    run_robust_scan,
    split_selection_eval_windows,
    truncate_data_to_frac,
)


def test_default_split_keeps_selection_before_evaluation():
    split = split_selection_eval_windows()
    assert split.eval_start_frac == DEFAULT_EVAL_START_FRAC
    assert split.selection_windows == (
        (0.30, 0.40, 0.50),
        (0.40, 0.50, 0.60),
        (0.50, 0.60, 0.70),
    )
    assert split.evaluation_windows == (
        (0.70, 0.80, 0.90),
        (0.80, 0.90, 1.00),
    )
    assert split.selection_end_frac == pytest.approx(0.70)
    assert split.evaluation_test_start_frac == pytest.approx(0.80)
    # Nested buffer between last selection test and first eval test.
    assert split.selection_end_frac < split.evaluation_test_start_frac


def test_split_fail_closed_when_either_side_empty():
    with pytest.raises(ValueError, match="No selection windows"):
        split_selection_eval_windows(DEFAULT_WF_WINDOWS, eval_start_frac=0.20)
    with pytest.raises(ValueError, match="No evaluation windows"):
        split_selection_eval_windows(DEFAULT_WF_WINDOWS, eval_start_frac=0.95)
    with pytest.raises(ValueError, match="eval_start_frac"):
        split_selection_eval_windows(eval_start_frac=0.0)


def test_split_rejects_overlapping_test_intervals():
    # Selection te=0.65 ≤ 0.70; evaluation tr=0.70, but tests [0.55,0.65) ∩ [0.60,0.90).
    bad = [(0.30, 0.55, 0.65), (0.70, 0.60, 0.90)]
    with pytest.raises(ValueError, match="overlaps"):
        split_selection_eval_windows(bad, eval_start_frac=0.70)


def test_compact_windows_split_cleanly():
    split = split_selection_eval_windows(COMPACT_WF_WINDOWS, eval_start_frac=0.60)
    assert split.selection_windows == ((0.30, 0.45, 0.60),)
    assert split.evaluation_windows == ((0.70, 0.85, 1.00),)


def test_truncate_data_to_frac_fail_closed():
    data = {"BTC": {k: np.arange(100.0, 200.0) for k in ("c", "o", "h", "l")}}
    out = truncate_data_to_frac(data, 0.7)
    assert len(out["BTC"]["c"]) == 70
    with pytest.raises(ValueError, match="need >= 50"):
        truncate_data_to_frac(data, 0.1)


def _synth(n=600, seed=1):
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return {
        "c": np.ascontiguousarray(close),
        "o": np.ascontiguousarray(open_),
        "h": np.ascontiguousarray(high),
        "l": np.ascontiguousarray(low),
        "funding": np.zeros(n, dtype=np.float64),
    }


def test_run_robust_scan_records_selection_role():
    split = split_selection_eval_windows()
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    result = run_robust_scan(
        ["AAA"], {"AAA": _synth()}, cfg,
        strategies=["MA"],
        wf_windows=list(split.selection_windows),
        n_mc_paths=2, n_shuffle_paths=0, n_bootstrap_paths=0,
        role="selection",
        eval_start_frac=split.eval_start_frac,
        parallel_symbols="serial",
    )
    assert result.role == "selection"
    assert result.eval_start_frac == split.eval_start_frac
    assert result.wf_windows == split.selection_windows
    assert "MA" in result.per_symbol["AAA"]


def test_cpcv_end_frac_never_sees_holdout_bars(monkeypatch):
    """end_frac truncates before groups are formed (selection/eval coupling)."""
    full = {"AAA": _synth(600)}
    seen = {}
    # ``quant_framework.backtest.robust_scan`` is shadowed by the
    # ``robust_scan`` function re-export; patch via the function globals.
    real_splits = run_cpcv_scan.__globals__["cpcv_splits"]

    def spy(n_bars, *a, **k):
        seen["n_bars"] = n_bars
        return real_splits(n_bars, *a, **k)

    monkeypatch.setitem(run_cpcv_scan.__globals__, "cpcv_splits", spy)
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    run_cpcv_scan(
        ["AAA"], full, cfg,
        strategies=["MA"],
        n_groups=4, n_test_groups=1, embargo=2,
        n_mc_paths=0, end_frac=0.70,
    )
    assert seen["n_bars"] == 420  # int(600 * 0.70)

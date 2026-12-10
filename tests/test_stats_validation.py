"""MinTRL, the trustworthiness verdict, the bootstrap test's name and the cost breakeven."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from quant_framework.research import validation
from quant_framework.research.validation import (
    DSRResult,
    ValidationReport,
    cost_elasticity_analysis,
    validate_strategy,
)


def _min_trl(sr_annual, skew, raw_kurt, alpha, ann):
    sr = sr_annual / math.sqrt(ann)
    z = stats.norm.ppf(1 - alpha)
    return math.ceil(1 + (1 - skew * sr + (raw_kurt - 1) / 4 * sr ** 2) * (z / sr) ** 2)


def test_minimum_track_record_length_formula():
    # Bailey & Lopez de Prado (2012): SR 1.0 a year on daily data, skew -0.5,
    # kurtosis 6 (raw) -> 708 observations.
    assert _min_trl(1.0, -0.5, 6.0, 0.05, 252) == 708
    assert validation.minimum_backtest_length(1.0, -0.5, 6.0, 0.05, 252) == 708

    from quant_framework.research.validation import minimum_track_record_length

    assert minimum_track_record_length(1.0, -0.5, 6.0, 0.05, 252) == 708
    assert minimum_track_record_length(-0.2) == 999999


def test_validate_strategy_passes_raw_kurtosis_to_min_trl():
    rng = np.random.default_rng(12)
    rets = 0.004 + 0.02 * rng.standard_t(4, size=600)
    report = validate_strategy(rets, n_trials=1, ann_factor=252, n_permutations=20)
    skew = stats.skew(rets)
    raw_kurt = stats.kurtosis(rets, fisher=False)
    expected = _min_trl(report.dsr.observed_sharpe, skew, raw_kurt, 0.05, 252)
    assert report.min_btl_required == expected


def _dsr(significant):
    return DSRResult(
        observed_sharpe=2.0, deflated_sharpe=1.0, p_value=0.01 if significant else 0.5,
        is_significant=significant, significance_level=0.05, n_trials=1,
        se_sharpe=0.5, skewness=0.0, kurtosis=0.0, hac_adjustment=1.0,
    )


def test_one_passing_test_is_not_trustworthy():
    assert not ValidationReport(dsr=_dsr(True)).is_trustworthy
    assert not ValidationReport(dsr=_dsr(True), min_btl_met=False).is_trustworthy


def test_bootstrap_test_has_an_accurate_name():
    from quant_framework.research import stationary_bootstrap_test

    assert validation.permutation_test is stationary_bootstrap_test
    rng = np.random.default_rng(2)
    result = stationary_bootstrap_test(rng.normal(0.001, 0.01, 200), n_permutations=20)
    assert "Bootstrap" in result.summary()


def _dickey_fuller_t(y):
    dy, lag = np.diff(y), y[:-1]
    lag_c = lag - lag.mean()
    b = np.sum(lag_c * (dy - dy.mean())) / np.sum(lag_c ** 2)
    resid = dy - dy.mean() - b * lag_c
    se = math.sqrt(np.sum(resid ** 2) / (len(dy) - 2) / np.sum(lag_c ** 2))
    return b / se


def test_stationarity_test_is_scale_free():
    rng = np.random.default_rng(13)
    walk = np.cumsum(rng.normal(size=500))
    expected = _dickey_fuller_t(walk)
    assert expected > -2.86
    for scale in (1.0, 1e-8):
        out = validation.stationarity_test(walk * scale)
        assert out["adf_stat"] == pytest.approx(expected, rel=1e-6), scale
        assert not out["stationary"], scale


def _cost_inputs(mean_gross, mean_cost, n=500, seed=0):
    rng = np.random.default_rng(seed)
    gross = rng.normal(0.0, 0.01, n)
    gross += mean_gross - gross.mean()
    cost = rng.uniform(0.5, 1.5, n)
    cost *= mean_cost / cost.mean()
    return gross, cost, np.ones(n)


def test_cost_breakeven_is_exact_beyond_the_tested_multipliers():
    # The mean return covers 25x the costs: the old code reported 20x (twice
    # the largest multiplier tried) and a 1900% margin.
    gross, cost, nav = _cost_inputs(0.0025, 0.0001)
    result = cost_elasticity_analysis(gross, cost, nav)
    assert result.breakeven_multiplier == pytest.approx(25.0)
    assert result.safety_margin == pytest.approx(24.0)


def test_cost_breakeven_of_a_strategy_losing_before_costs_is_zero():
    gross, cost, nav = _cost_inputs(-0.0005, 0.0001)
    result = cost_elasticity_analysis(gross, cost, nav)
    assert result.breakeven_multiplier == 0.0
    assert result.safety_margin == 0.0

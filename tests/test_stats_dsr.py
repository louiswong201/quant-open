"""Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

Reference values are computed by hand from eqs. (2)-(3) of the paper with
per-period Sharpe ratios: SR0 = sqrt(V) * ((1-g) Z(1-1/N) + g Z(1-1/(N e)))
and DSR = Phi((SR - SR0) sqrt(T-1) / sqrt(1 - skew SR + (kurt-1)/4 SR^2)).
"""

import math

import numpy as np
import pytest
from scipy import stats

from quant_framework.analysis.performance import PerformanceAnalyzer
from quant_framework.analysis.performance import deflated_sharpe_ratio as dsr_pvalue
from quant_framework.backtest.robust_scan import deflated_sharpe, robust_score
from quant_framework.research.validation import deflated_sharpe_ratio as dsr_test

GAMMA = 0.5772156649015329


def _reference_dsr(sr, n_obs, n_trials, var, skew=0.0, kurt=3.0):
    sr0 = 0.0
    if n_trials > 1:
        sr0 = math.sqrt(var) * ((1 - GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                                + GAMMA * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))


def test_paper_numerical_example():
    # BLP (2014) section 6: annualised SR 2.5 over 5 years of daily data
    # (250/yr), skew -3, kurtosis 10, best of N=100 trials whose annualised
    # Sharpes have variance 0.5  =>  SR0 ~ 0.1132 per day and DSR ~ 0.90.
    from quant_framework.analysis.performance import (
        deflated_sharpe_probability,
        expected_max_sharpe,
    )

    assert expected_max_sharpe(100, 0.5 / 250) == pytest.approx(0.1132, abs=5e-4)
    dsr = deflated_sharpe_probability(
        2.5, 1250, n_trials=100, sr_variance=0.5, skewness=-3.0, kurtosis=10.0,
        periods_per_year=250,
    )
    assert dsr == pytest.approx(0.90, abs=0.005)
    assert dsr == pytest.approx(
        _reference_dsr(2.5 / math.sqrt(250), 1250, 100, 0.5 / 250, -3.0, 10.0), abs=1e-12)

    p_per_period = dsr_pvalue(2.5 / math.sqrt(250), 100, 1250, -3.0, 7.0, sr_variance=0.5 / 250)
    p_annual = dsr_pvalue(2.5, 100, 1250, -3.0, 7.0, sr_variance=0.5, periods_per_year=250)
    assert p_per_period == pytest.approx(1.0 - dsr, abs=1e-12)
    assert p_annual == pytest.approx(1.0 - dsr, abs=1e-12)


def test_single_trial_reduces_to_psr():
    # One trial: no selection bias, the test is PSR against SR* = 0. A
    # negative Sharpe must not be significant.
    assert dsr_pvalue(-0.05, 1, 1000) == pytest.approx(1 - _reference_dsr(-0.05, 1000, 1, 0.0))
    assert dsr_pvalue(-0.05, 1, 1000) > 0.9
    assert dsr_pvalue(0.05, 1, 1000) == pytest.approx(1 - _reference_dsr(0.05, 1000, 1, 0.0))


def test_validation_dsr_matches_textbook_and_deflates_with_trials():
    x = np.random.default_rng(3).normal(0.0004, 0.01, 2000)
    sr = x.mean() / x.std(ddof=1)
    skew, kurt = stats.skew(x), stats.kurtosis(x, fisher=False)
    p_values = []
    for n_trials in (1, 10, 1000):
        res = dsr_test(x, n_trials=n_trials, ann_factor=252.0)
        expected = 1 - _reference_dsr(sr, len(x), n_trials, 1 / (len(x) - 1), skew, kurt)
        assert res.p_value == pytest.approx(expected, abs=1e-9)
        assert res.observed_sharpe == pytest.approx(sr * math.sqrt(252))
        p_values.append(res.p_value)
    assert p_values[0] < p_values[1] < p_values[2]


def test_validation_dsr_uses_trial_sharpe_variance():
    x = np.random.default_rng(4).normal(0.001, 0.01, 1500)
    trial_sharpes = [0.2, -0.5, 1.1, 0.4, -0.1, 0.8]
    res = dsr_test(x, n_trials=6, ann_factor=252.0, trial_sharpes=trial_sharpes)
    sr = x.mean() / x.std(ddof=1)
    expected = 1 - _reference_dsr(
        sr, len(x), 6, np.var(trial_sharpes, ddof=1) / 252,
        stats.skew(x), stats.kurtosis(x, fisher=False))
    assert res.p_value == pytest.approx(expected, abs=1e-9)


def test_robust_scan_dsr_is_a_smooth_probability():
    # Annualised Sharpes (252 bars/yr) from 2000 bars, best of 10 candidates.
    values = [deflated_sharpe(s, 10, 2000) for s in (0.5, 1.0, 1.5)]
    expected = [_reference_dsr(s / math.sqrt(252), 2000, 10, 1 / 1999) for s in (0.5, 1.0, 1.5)]
    assert values == pytest.approx(expected, abs=1e-9)
    assert 0.2 < values[0] < values[1] < values[2] < 1.0


def test_robust_scan_dsr_respects_bar_frequency():
    hourly = deflated_sharpe(1.0, 10, 2000, bars_per_year=8760)
    daily = deflated_sharpe(1.0, 10, 2000, bars_per_year=252)
    # The same annualised Sharpe over 2000 hourly bars (~3 months) is far
    # weaker evidence than over 2000 daily bars (~8 years).
    assert hourly < 0.2 < 0.8 < daily


def test_dsr_properties():
    from quant_framework.analysis.performance import deflated_sharpe_probability

    rng = np.random.default_rng(0)
    for _ in range(200):
        n_obs = int(rng.integers(50, 5000))
        skew = float(rng.uniform(-2, 2))
        kurt = float(1 + skew ** 2 + rng.uniform(0, 10))
        var = float(rng.uniform(0.0, 0.01))
        srs = np.sort(rng.uniform(-0.2, 0.2, 8))
        trials = [1, 2, 5, 20, 100, 1000]
        grid = np.array([[deflated_sharpe_probability(s, n_obs, n, var, skew, kurt)
                          for n in trials] for s in srs])
        assert np.all((grid >= 0.0) & (grid <= 1.0))
        assert np.all(np.diff(grid, axis=0) >= -1e-12)  # non-decreasing in SR
        assert np.all(np.diff(grid, axis=1) <= 1e-12)   # non-increasing in N
        psr = [_reference_dsr(s, n_obs, 1, var, skew, kurt) for s in srs]
        assert grid[:, 0] == pytest.approx(psr, abs=1e-12)


def test_performance_analyzer_dsr_is_not_degenerate():
    rets = np.random.default_rng(5).normal(-0.0005, 0.01, 1000)
    pv = 100.0 * np.cumprod(1 + rets)
    analyzer = PerformanceAnalyzer(risk_free_rate=0.0, periods_per_year=252.0)
    p = analyzer.analyze(pv, rets, 100.0, n_trials=1)["deflated_sharpe_pvalue"]
    sr = rets.mean() / rets.std(ddof=1)
    expected = 1 - _reference_dsr(sr, len(rets), 1, 0.0, stats.skew(rets), stats.kurtosis(rets, fisher=False))
    assert p == pytest.approx(expected, abs=1e-9)
    assert p > 0.5


def test_rejected_score_has_no_dsr_credit():
    # dsr_p is a probability where higher is better, so a strategy rejected
    # for having too few trades must not receive the maximum value.
    _score, _ann, _sharpe, dsr_p = robust_score(25.0, 5.0, 0, 1000)
    assert dsr_p == 0.0

"""Sortino ratio, Cornish-Fisher VaR guard and research-portfolio returns."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from quant_framework.analysis.performance import (
    conditional_var,
    sortino_ratio,
    value_at_risk,
)
from quant_framework.research.portfolio import compute_correlation_matrix, portfolio_metrics


def _sortino_reference(rets, mar_annual, ppy):
    target = mar_annual / ppy
    downside_sq = [min(r - target, 0.0) ** 2 for r in rets]
    down_dev = math.sqrt(sum(downside_sq) / len(rets) * ppy)
    return (sum(rets) / len(rets) - target) * ppy / down_dev


def test_sortino_uses_downside_deviation_over_all_periods():
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0004, 0.01, 500)
    for rf, ppy in ((0.0, 252.0), (0.04, 252.0), (0.02, 365.0)):
        assert sortino_ratio(rets, rf, ppy) == pytest.approx(
            _sortino_reference(list(rets), rf, ppy), rel=1e-12)


def test_sortino_with_equal_sized_losses_is_finite_and_positive():
    # Every loss is -1%: the standard deviation of the losses is zero, but
    # the downside deviation is not.
    rets = np.array([0.02, -0.01] * 50)
    expected = 0.005 * 252 / math.sqrt(0.5 * 0.01 ** 2 * 252)
    assert sortino_ratio(rets, 0.0, 252.0) == pytest.approx(expected, rel=1e-12)


def test_sortino_minimum_acceptable_return_defaults_to_risk_free_rate():
    rng = np.random.default_rng(4)
    rets = rng.normal(0.001, 0.02, 300)
    assert sortino_ratio(rets, 0.05, 252.0) == sortino_ratio(rets, 0.0, 252.0, mar=0.05)
    assert sortino_ratio(rets, 0.0, 252.0, mar=0.10) == pytest.approx(
        _sortino_reference(list(rets), 0.10, 252.0), rel=1e-12)


def test_var_falls_back_to_historical_outside_cornish_fisher_domain():
    # Student-t(3) sample with skew 3.1 and excess kurtosis 60: the expansion
    # puts the 5% quantile at a gain of about +1.2%.
    rng = np.random.default_rng(9)
    rets = 0.0005 + 0.01 * rng.standard_t(3, size=2000)
    var95 = value_at_risk(rets, 0.95)
    assert var95 == pytest.approx(np.percentile(rets, 5.0), rel=1e-12)
    assert var95 < 0.0
    assert conditional_var(rets, 0.95) == pytest.approx(
        rets[rets <= var95].mean(), rel=1e-12)


def test_var_keeps_cornish_fisher_inside_its_domain():
    rng = np.random.default_rng(8)
    rets = rng.normal(0.0005, 0.01, 2000)
    mu, sigma = rets.mean(), rets.std(ddof=1)
    z = (rets - mu) / sigma
    s, k = np.mean(z ** 3), np.mean(z ** 4) - 3.0
    q = norm.ppf(0.05)
    q_cf = (q + (q ** 2 - 1) * s / 6 + (q ** 3 - 3 * q) * k / 24
            - (2 * q ** 3 - 5 * q) * s ** 2 / 36)
    assert value_at_risk(rets, 0.95) == pytest.approx(mu + q_cf * sigma, rel=1e-12)


class _HealthDB:
    """Minimal stand-in for ResearchDB: newest snapshot first, ret_pct cumulative."""

    def __init__(self, cumulative_pct):
        self._series = cumulative_pct

    def get_all_latest_health(self):
        return [{"symbol": sym, "strategy": strat} for sym, strat in self._series]

    def get_health_trend(self, symbol, strategy, days=90):
        return [{"ret_pct": v} for v in reversed(self._series[(symbol, strategy)])]


def test_correlation_returns_are_period_returns_of_cumulative_snapshots():
    rng = np.random.default_rng(5)
    period = rng.normal(0.002, 0.02, 40)
    growth = np.cumprod(1.0 + period)
    # Same strategy, but B has already quadrupled its equity: its cumulative
    # percentage moves four times as much for the same period returns.
    db = _HealthDB({
        ("AAA", "x"): list(100.0 * (growth - 1.0)),
        ("BBB", "x"): list(100.0 * (4.0 * growth - 1.0)),
    })
    corr, returns = compute_correlation_matrix(db)
    np.testing.assert_allclose(returns["AAA/x"], period[1:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(returns["BBB/x"], period[1:], rtol=0, atol=1e-12)
    assert corr.loc["AAA/x", "BBB/x"] == pytest.approx(1.0)


def test_portfolio_sortino_matches_sortino_ratio():
    rng = np.random.default_rng(6)
    returns = {"a": rng.normal(0.001, 0.01, 250), "b": rng.normal(0.0005, 0.02, 250)}
    weights = {"a": 0.6, "b": 0.4}
    port = 0.6 * returns["a"] + 0.4 * returns["b"]
    out = portfolio_metrics(returns, weights, bars_per_year=365)
    assert out["portfolio_sortino"] == pytest.approx(
        round(_sortino_reference(list(port), 0.0, 365.0), 4), abs=1e-12)

"""Multiple-testing corrections: BY adjusted p-values, HLZ hurdles, pre-registration."""

import numpy as np
import pytest
from scipy import stats

from quant_framework.research.multiple_testing import (
    PreRegistration,
    benjamini_yekutieli,
    harvey_liu_zhu_threshold,
)


def _by_reference(p, alpha):
    m = len(p)
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    order = np.argsort(p)
    adj = np.minimum(p[order] * m * c_m / np.arange(1, m + 1), 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = adj
    return out


def test_by_adjusted_pvalues_and_decisions():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = np.concatenate([rng.uniform(0, 0.002, 5), rng.uniform(0, 1, 25)])
        names = [f"s{i}" for i in range(len(p))]
        rep = benjamini_yekutieli(dict(zip(names, p)), alpha=0.05)
        got = {r.name: r for r in rep.results}
        ref = _by_reference(p, 0.05)
        for name, want in zip(names, ref):
            assert got[name].adjusted_p == pytest.approx(want, rel=1e-12)
            assert got[name].significant == (want <= 0.05)
        assert rep.alpha == 0.05
        assert {r.method for r in rep.results} == {"by"}


def test_bonferroni_hurdle_controls_fwer():
    assert harvey_liu_zhu_threshold(100) == pytest.approx(stats.norm.ppf(1 - 0.05 / 200))
    rng = np.random.default_rng(1)
    t = rng.standard_normal((4000, 50))
    fwer = np.mean(np.any(np.abs(t) >= harvey_liu_zhu_threshold(50), axis=1))
    assert fwer <= 0.06


def test_holm_hurdle_matches_step_down_and_controls_fwer():
    t = np.array([5.0, 3.6, 3.3, 2.0, 0.5])
    # Holm limits for m=5: 0.01, 0.0125, 0.0167, 0.025, 0.05 on two-sided p.
    p = 2 * stats.norm.sf(t)
    assert p[0] <= 0.01 and p[1] <= 0.0125 and p[2] <= 0.05 / 3 and p[3] > 0.025
    assert harvey_liu_zhu_threshold(5, method="holm", t_stats=t) == pytest.approx(3.3)

    rng = np.random.default_rng(2)
    hits = 0
    for row in rng.standard_normal((2000, 30)):
        hurdle = harvey_liu_zhu_threshold(30, method="holm", t_stats=row)
        hits += np.any(np.abs(row) >= hurdle)
    assert hits / 2000 <= 0.06


def test_bhy_hurdle_controls_fdr_and_matches_benjamini_yekutieli():
    rng = np.random.default_rng(3)
    fdp = []
    for _ in range(1000):
        t = rng.standard_normal(50)
        t[:10] += 4.0
        hurdle = harvey_liu_zhu_threshold(50, method="bhy", t_stats=t)
        rejected = np.abs(t) >= hurdle
        fdp.append(rejected[10:].sum() / max(rejected.sum(), 1))
        p = 2 * stats.norm.sf(np.abs(t))
        rep = benjamini_yekutieli({i: pv for i, pv in enumerate(p)}, alpha=0.05)
        assert {r.name for r in rep.results if r.significant} == set(np.flatnonzero(rejected))
    assert np.mean(fdp) <= 0.05


def test_preregistration_is_locked_after_freeze():
    with pytest.raises(ValueError):
        PreRegistration(hypotheses={"a": "Sharpe > 0"}, correction_method="holm_bonf")
    plan = PreRegistration(hypotheses={"a": "Sharpe > 0", "b": "Sharpe > 0"},
                           correction_method="holm_bonferroni")
    plan.freeze()
    with pytest.raises(TypeError):
        plan.hypotheses["c"] = "Sharpe > 0"
    with pytest.raises(AttributeError):
        plan.alpha = 0.5
    with pytest.raises(AttributeError):
        plan.frozen = False
    plan.record_result("a", 0.001)
    plan.record_result("b", 0.04)
    assert plan.evaluate().method == "holm_bonferroni"

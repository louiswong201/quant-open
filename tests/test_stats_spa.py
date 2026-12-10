"""Hansen (2005) SPA test: consistent recentring (SPA_c) by default, statistic floored at 0."""

import math

import numpy as np
import pytest

from quant_framework.research.validation import hansens_spa_test


def _models(seed=0, n=300):
    # One model with a small edge and ten slightly inferior ones whose means
    # lie between -sqrt(omega/n * 2 log log n) and 0: SPA_c recentres them to
    # zero (they may still be on the null boundary), SPA_l leaves them negative.
    rng = np.random.default_rng(seed)
    x = 0.01 * rng.standard_normal((n, 11))
    x -= x.mean(axis=0)
    x[:, 0] += 0.0012
    x[:, 1:] -= 0.0004
    return x


def _reference_spa_c(x, n_bootstrap, block_size, seed):
    n, k = x.shape
    d_bar = x.mean(axis=0)
    omega = np.empty(k)
    for j in range(k):
        dm = x[:, j] - d_bar[j]
        var = dm @ dm / n
        for lag in range(1, block_size + 1):
            var += 2.0 * (1.0 - lag / (block_size + 1)) * (dm[lag:] @ dm[:-lag]) / n
        omega[j] = var
    se = np.sqrt(omega / n)
    stat = max(0.0, float(np.max(d_bar / se)))
    keep = d_bar >= -se * math.sqrt(2.0 * math.log(math.log(n)))
    mu = np.where(keep, d_bar, 0.0)
    rng = np.random.RandomState(seed)
    hits = 0
    for _ in range(n_bootstrap):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = rng.randint(0, n)
        for t in range(1, n):
            idx[t] = rng.randint(0, n) if rng.random() < 1.0 / block_size else (idx[t - 1] + 1) % n
        boot = max(0.0, float(np.max((x[idx].mean(axis=0) - mu) / se)))
        hits += boot >= stat
    return stat, max(hits / n_bootstrap, 1.0 / (n_bootstrap + 1))


def test_default_is_the_consistent_spa_c_pvalue():
    x = _models()
    stat, p_ref = _reference_spa_c(x, n_bootstrap=200, block_size=10, seed=7)
    res = hansens_spa_test(x, n_bootstrap=200, block_size=10, seed=7)
    assert res.test_statistic == pytest.approx(stat)
    assert res.p_value == pytest.approx(p_ref)
    assert res.variant == "c"


def test_spa_variants_are_ordered_lower_consistent_upper():
    x = _models()
    p = {v: hansens_spa_test(x, n_bootstrap=300, seed=1, variant=v).p_value for v in "lcu"}
    assert p["l"] < p["c"] <= p["u"]


def test_statistic_is_floored_at_zero():
    rng = np.random.default_rng(3)
    x = 0.01 * rng.standard_normal((200, 4)) - 0.005
    res = hansens_spa_test(x, n_bootstrap=100, seed=1)
    assert res.test_statistic == 0.0
    assert res.p_value == 1.0
    assert not res.is_significant


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        hansens_spa_test(_models(), n_bootstrap=10, variant="x")

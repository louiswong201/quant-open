"""CPCV backtest paths and the Probability of Backtest Overfitting (Bailey et al. 2017)."""

import math

import numpy as np
import pytest

from quant_framework.research.validation import combinatorial_purged_cv


def _trials(seed, n_obs=600, n_trials=20, edge=0.0):
    rng = np.random.default_rng(seed)
    returns = 0.01 * rng.standard_normal((n_obs, n_trials))
    returns[:, 0] += edge * 0.01
    return returns


def _pbo(returns, n_partitions=10):
    from quant_framework.research.validation import probability_of_backtest_overfitting
    return probability_of_backtest_overfitting(returns, n_partitions=n_partitions)


def test_pbo_of_selection_among_noise_is_about_one_half():
    pbos = [_pbo(_trials(seed)).pbo for seed in range(12)]
    assert 0.4 <= np.mean(pbos) <= 0.7


def test_pbo_of_a_persistent_edge_among_noise_is_low():
    res = _pbo(_trials(0, edge=0.2))
    assert res.pbo <= 0.05
    assert res.prob_oos_loss == 0.0
    assert res.n_combinations == math.comb(10, 5)
    assert len(res.logits) == len(res.oos_sharpes) == res.n_combinations


def test_pbo_logit_follows_the_out_of_sample_rank():
    # Two blocks: trial 1 wins in the first half and is worst in the second
    # (and vice versa), so the in-sample winner always ranks last out of
    # sample: omega = 1 / 4, lambda = ln(1 / 3).
    returns = np.zeros((40, 3))
    returns[:20] = [0.0, 0.01, 0.005]
    returns[20:] = [0.01, -0.01, 0.005]
    returns += np.random.default_rng(0).standard_normal((40, 3)) * 1e-4
    res = _pbo(returns, n_partitions=2)
    assert res.n_combinations == 2
    assert res.pbo == 1.0
    assert res.logits[0] == pytest.approx(math.log(1 / 3))


def test_cpcv_assembles_c_n_minus_1_k_minus_1_paths():
    single = 0.01 * np.random.default_rng(1).standard_normal(1200) + 0.0005
    res = combinatorial_purged_cv(single, n_groups=6, n_test_groups=2, embargo_bars=10)
    assert res.n_paths == 5
    assert res.n_splits == 15
    # One trial: every path re-assembles the full series.
    full = single.mean() / single.std(ddof=1) * math.sqrt(252)
    assert res.oos_sharpes == pytest.approx([full] * 5)
    assert math.isnan(res.prob_overfit)


def test_cpcv_prob_overfit_separates_noise_from_edge():
    noise = [combinatorial_purged_cv(_trials(s, n_obs=1200), embargo_bars=10).prob_overfit
             for s in range(12)]
    assert np.mean(noise) >= 0.4
    edge = combinatorial_purged_cv(_trials(0, n_obs=1200, edge=0.2), embargo_bars=10)
    assert edge.prob_overfit == 0.0
    assert set(edge.selected_trials) == {0}
    assert edge.mean_oos_sharpe > 2.0


def test_cpcv_selects_on_purged_training_groups():
    # Trial 1 only earns in the 20 bars on either side of groups 2-3, which
    # an embargo of 20 removes from that split's training set.
    returns = _trials(2, n_obs=600, n_trials=2)
    returns[:, 0] += 0.002
    returns[180:200, 1] += 0.05
    returns[400:420, 1] += 0.05
    split = [(a, b) for a in range(6) for b in range(a + 1, 6)].index((2, 3))
    assert combinatorial_purged_cv(returns, embargo_bars=0).selected_trials[split] == 1
    assert combinatorial_purged_cv(returns, embargo_bars=20).selected_trials[split] == 0

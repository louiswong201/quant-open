"""Weight bounds and equal-risk-contribution weights in portfolio construction."""
from __future__ import annotations

import numpy as np
import pytest

from quant_framework.backtest.portfolio_construction import (
    PortfolioConstructor,
    _inverse_vol_weights,
    _risk_parity_weights,
)


def _risk_contributions(w, cov):
    rc = w * (cov @ w)
    return rc / rc.sum()


def test_equal_risk_contribution_weights():
    from quant_framework.backtest.portfolio_construction import equal_risk_contribution_weights

    cov = np.diag([0.01, 0.02, 0.04]) ** 2
    np.testing.assert_allclose(
        equal_risk_contribution_weights(cov), [4 / 7, 2 / 7, 1 / 7], rtol=0, atol=1e-10)

    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T / 6 + 0.05 * np.eye(6)
    w = equal_risk_contribution_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    np.testing.assert_allclose(_risk_contributions(w, cov), 1 / 6, rtol=0, atol=1e-9)
    np.testing.assert_allclose(_risk_parity_weights(cov, max_weight=1.0), w, atol=1e-12)


def test_weight_bounds_hold_after_normalisation():
    # Inverse-vol and ERC weights are both (0.63, 0.21, 0.16) here: clipping
    # 0.63 to 0.40 and then renormalising gives 0.52.
    cov = np.diag([0.01, 0.03, 0.04]) ** 2
    expected = [0.40, 0.60 * 4 / 7, 0.60 * 3 / 7]
    for weights in (_inverse_vol_weights(cov, 0.40, 0.0), _risk_parity_weights(cov, 0.40, 0.0)):
        np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-9)

    rng = np.random.default_rng(1)
    returns = rng.normal(0, 1, size=(300, 3)) * np.array([0.01, 0.03, 0.04])
    for method in ("inv_vol", "risk_parity", "mvo", "min_cvar"):
        pc = PortfolioConstructor(method=method, lookback_bars=252, max_weight=0.40,
                                  shrinkage="sample")
        w = pc.compute_weights(returns, bar_index=300)
        assert w.sum() == pytest.approx(1.0), method
        assert w.max() <= 0.40 + 1e-9, (method, w)

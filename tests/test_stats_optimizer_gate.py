"""``composite_gate_score`` must read robust_scan output in its own units.

robust_scan reports ``dsr_p`` as a probability (higher is better),
``oos_ret`` and ``oos_dd`` in percent and ``mc_pct_positive`` as a fraction.
"""

import pytest

from quant_framework.research.optimizer import composite_gate_score

BASE = {
    "sharpe": 1.5, "dsr_p": 0.6, "wf_score": 1.5,
    "oos_ret": 20.0, "mc_pct_positive": 0.6, "oos_dd": 20.0,
}


def _gate(**overrides):
    return composite_gate_score({**BASE, **overrides}, neighborhood_score=0.5)


def test_higher_dsr_probability_raises_the_gate():
    assert _gate(dsr_p=0.95) > _gate(dsr_p=0.6) > _gate(dsr_p=0.05)


def test_oos_return_in_percent_is_not_saturated():
    assert _gate(oos_ret=40.0) > _gate(oos_ret=10.0) > _gate(oos_ret=0.0)


def test_oos_drawdown_in_percent_is_scored():
    assert _gate(oos_dd=5.0) > _gate(oos_dd=25.0) > _gate(oos_dd=45.0)


def test_monte_carlo_fraction_is_scored():
    # montecarlo weight 0.15 x (0.9 - 0.1)
    assert _gate(mc_pct_positive=0.9) - _gate(mc_pct_positive=0.1) == pytest.approx(0.12, abs=1e-3)


def test_wf_score_is_sharpe_scaled():
    # walkforward weight 0.20 x wf share 0.7: a wf_score of 3 earns full credit.
    assert _gate(wf_score=3.0) - _gate(wf_score=0.0) == pytest.approx(0.14, abs=1e-3)

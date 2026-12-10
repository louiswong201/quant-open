"""Expected drawdowns and drawdown-targeting fraction of the Kelly helper."""
from __future__ import annotations

import math

import numpy as np
import pytest

from quant_framework.backtest.kelly import kelly_fraction


def test_kelly_expected_drawdowns():
    k = kelly_fraction(0.10, 0.20, max_leverage=3.0, target_max_dd=0.25)
    assert k.full_kelly == pytest.approx(2.5)
    assert k.expected_dd_full == pytest.approx(0.5)
    assert k.expected_dd_half == pytest.approx(0.25)
    assert k.dd_target_kelly == pytest.approx(k.half_kelly)

    capped = kelly_fraction(0.10, 0.20, max_leverage=1.0)
    assert capped.expected_dd_full == pytest.approx(0.2)

    # Long-run mean drawdown from the running peak of log-normal wealth
    # betting c times Kelly: c / 2. Weekly sampling misses part of each
    # peak, which lowers the simulated value by about 0.02.
    rng = np.random.default_rng(11)
    mu, sigma, dt, n = 0.10, 0.20, 1.0 / 52, 2_000_000
    shocks = rng.standard_normal(n)
    for c, expected in ((1.0, k.expected_dd_full), (0.5, k.expected_dd_half)):
        f = c * mu / sigma ** 2
        log_w = np.cumsum((f * mu - 0.5 * (f * sigma) ** 2) * dt + f * sigma * math.sqrt(dt) * shocks)
        drawdown = 1.0 - np.exp(log_w - np.maximum.accumulate(log_w))
        assert drawdown.mean() == pytest.approx(expected, abs=0.04), c

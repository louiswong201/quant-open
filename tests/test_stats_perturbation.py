"""OHLC perturbation helpers used by the robustness layers of robust_scan."""

import numpy as np
import pytest

from quant_framework.backtest.robust_scan import (
    block_bootstrap_ohlc,
    perturb_ohlc,
    shuffle_ohlc,
)


def _ohlc(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(n))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + 0.002 * rng.standard_normal(n))
    high = np.maximum(close, open_) * (1.0 + np.abs(0.003 * rng.standard_normal(n)))
    low = np.minimum(close, open_) * (1.0 - np.abs(0.003 * rng.standard_normal(n)))
    return close, open_, high, low


CALLS = [
    lambda c, o, h, l, s: perturb_ohlc(c, o, h, l, 0.002, s),
    lambda c, o, h, l, s: shuffle_ohlc(c, o, h, l, s),
    lambda c, o, h, l, s: block_bootstrap_ohlc(c, o, h, l, 20, s),
]


@pytest.mark.parametrize("call", CALLS)
def test_helpers_do_not_reseed_global_rng(call):
    np.random.seed(123)
    expected = np.random.random(3)
    np.random.seed(123)
    call(*_ohlc(), 7)
    assert np.array_equal(np.random.random(3), expected)


@pytest.mark.parametrize("call", CALLS)
def test_helpers_are_reproducible_and_valid(call):
    c, o, h, l = _ohlc()
    a = call(c, o, h, l, 11)
    b = call(c, o, h, l, 11)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    cp, op, hp, lp = a
    assert np.all(hp >= np.maximum(cp, op) - 1e-12)
    assert np.all(lp <= np.minimum(cp, op) + 1e-12)


def test_shuffle_only_swaps_open_and_close():
    c, o, h, l = _ohlc()
    cp, op, hp, lp = shuffle_ohlc(c, o, h, l, 3)
    assert np.array_equal(hp, h) and np.array_equal(lp, l)
    swapped = cp != c
    assert np.array_equal(cp[swapped], o[swapped]) and np.array_equal(op[swapped], c[swapped])
    assert 0.35 < swapped.mean() < 0.65


def test_block_bootstrap_joins_blocks_without_price_jumps():
    # Every bar of this series moves exactly +1 % from the previous close
    # (bar 0 from its open), so every bootstrapped bar must as well — also
    # where a resampled block starts at bar 0.
    n = 30
    close = 100.0 * 1.01 ** np.arange(n)
    open_ = close / 1.01
    for seed in range(100):
        cp, _, _, _ = block_bootstrap_ohlc(close, open_, close, open_, 5, seed)
        assert np.allclose(cp[1:] / cp[:-1], 1.01, rtol=0, atol=1e-12), seed

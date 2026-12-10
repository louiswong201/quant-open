"""Ledoit-Wolf constant-correlation shrinkage intensity."""
from __future__ import annotations

import numpy as np

from quant_framework.backtest.covariance import ledoit_wolf_shrinkage


def _ledoit_wolf_reference(x):
    """Ledoit & Wolf (2004, "Honey, I Shrunk the Sample Covariance Matrix")
    constant-correlation shrinkage intensity, written out term by term."""
    t, n = x.shape
    y = x - x.mean(axis=0)
    s = y.T @ y / t
    sd = np.sqrt(np.diag(s))
    r_bar = sum(s[i, j] / (sd[i] * sd[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    f = r_bar * np.outer(sd, sd)
    np.fill_diagonal(f, np.diag(s))
    pi = sum(np.mean((y[:, i] * y[:, j] - s[i, j]) ** 2) for i in range(n) for j in range(n))

    def theta(i, j):  # asymptotic covariance of s_ii and s_ij
        return np.mean((y[:, i] ** 2 - s[i, i]) * (y[:, i] * y[:, j] - s[i, j]))

    rho = sum(np.mean((y[:, i] ** 2 - s[i, i]) ** 2) for i in range(n))
    rho += sum(r_bar / 2 * (sd[j] / sd[i] * theta(i, j) + sd[i] / sd[j] * theta(j, i))
               for i in range(n) for j in range(n) if i != j)
    gamma = ((f - s) ** 2).sum()
    delta = max(0.0, min(1.0, (pi - rho) / gamma / t))
    return delta, f * t / (t - 1), s * t / (t - 1)


def test_ledoit_wolf_intensity_matches_reference():
    for seed in (0, 3):
        rng = np.random.default_rng(seed)
        common = rng.standard_t(4, size=(80, 1))
        x = 0.5 * common + rng.standard_t(5, size=(80, 6)) * np.linspace(0.5, 2.0, 6)
        delta, f, s = _ledoit_wolf_reference(x)
        assert 0.0 < delta < 1.0
        np.testing.assert_allclose(
            ledoit_wolf_shrinkage(x), delta * f + (1 - delta) * s, rtol=1e-10, atol=0)

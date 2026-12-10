"""Kelly criterion and fractional Kelly for optimal position sizing.

f* = (μ - r) / σ² (single asset)
f* = Σ^{-1} (μ - r) (multi-asset)

In practice, use Half Kelly (f*/2) or Drawdown-targeting Kelly.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class KellyResult:
    full_kelly: float         # Optimal fraction (can be > 1 = leveraged)
    half_kelly: float         # Conservative: full/2
    dd_target_kelly: float    # Fraction whose expected drawdown is target_max_dd
    expected_growth: float    # Log-optimal growth rate at full Kelly
    expected_dd_full: float   # Expected drawdown at full Kelly (see kelly_fraction)
    expected_dd_half: float   # Expected drawdown at half Kelly


def _expected_drawdown(kelly_multiple: float) -> float:
    """Expected drawdown when betting ``kelly_multiple`` times the Kelly fraction.

    For continuous (log-normal) returns, wealth ever falls to a fraction x of
    its current level with probability x^(2/c - 1) (Thorp 2006), which is
    also the long-run distribution of the drawdown from the running peak.
    Its mean decline is c/2; at c >= 2 growth is not positive and losses are
    eventually total.
    """
    return min(abs(kelly_multiple) / 2.0, 1.0)


def kelly_fraction(
    mean_return: float,
    volatility: float,
    risk_free_rate: float = 0.0,
    max_leverage: float = 3.0,
    target_max_dd: float = 0.25,
) -> KellyResult:
    """Compute Kelly fraction for a single strategy/asset.

    ``expected_dd_*`` are the expected drawdowns of :func:`_expected_drawdown`
    (0.5 at full Kelly, 0.25 at half Kelly before leverage caps), and
    ``dd_target_kelly`` is the fraction whose expected drawdown equals
    ``target_max_dd``, never more than full Kelly.
    """
    if volatility < 1e-10:
        return KellyResult(0, 0, 0, 0, 0, 0)

    excess = mean_return - risk_free_rate
    optimal = excess / (volatility ** 2)
    full = np.clip(optimal, -max_leverage, max_leverage)
    half = full / 2.0

    # Growth rate: g = μf - σ²f²/2
    growth = excess * full - 0.5 * (volatility ** 2) * (full ** 2)

    if abs(optimal) < 1e-12:
        dd_full = dd_half = dd_kelly = 0.0
    else:
        dd_full = _expected_drawdown(full / optimal)
        dd_half = _expected_drawdown(half / optimal)
        dd_kelly = min(2.0 * target_max_dd, 1.0) * abs(optimal)
    dd_kelly = np.clip(dd_kelly, 0, max_leverage)

    return KellyResult(
        full_kelly=float(full), half_kelly=float(half),
        dd_target_kelly=float(dd_kelly), expected_growth=float(growth),
        expected_dd_full=float(dd_full),
        expected_dd_half=float(dd_half),
    )

def multi_asset_kelly(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    risk_free_rate: float = 0.0,
    max_leverage: float = 3.0,
    fraction: float = 0.5,
) -> np.ndarray:
    """Multi-asset Kelly: f* = fraction × Σ^{-1} (μ - r)."""
    mu = np.asarray(expected_returns) - risk_free_rate
    try:
        Sigma_inv = np.linalg.pinv(covariance)
    except np.linalg.LinAlgError:
        return np.zeros(len(mu))

    f = fraction * Sigma_inv @ mu
    # Cap leverage
    total_leverage = np.sum(np.abs(f))
    if total_leverage > max_leverage:
        f *= max_leverage / total_leverage
    return f

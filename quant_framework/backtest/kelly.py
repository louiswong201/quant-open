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
    dd_target_kelly: float    # Fraction targeting a specific max DD
    expected_growth: float    # Log-optimal growth rate at full Kelly
    expected_dd_full: float   # Expected max DD at full Kelly
    expected_dd_half: float   # Expected max DD at half Kelly

def kelly_fraction(
    mean_return: float,
    volatility: float,
    risk_free_rate: float = 0.0,
    max_leverage: float = 3.0,
    target_max_dd: float = 0.25,
) -> KellyResult:
    """Compute Kelly fraction for a single strategy/asset."""
    if volatility < 1e-10:
        return KellyResult(0, 0, 0, 0, 0, 0)

    excess = mean_return - risk_free_rate
    full = excess / (volatility ** 2)
    full = np.clip(full, -max_leverage, max_leverage)
    half = full / 2.0

    # Growth rate: g = μf - σ²f²/2
    growth = excess * full - 0.5 * (volatility ** 2) * (full ** 2)

    # Expected max DD ≈ 2σ²f / μ (for continuous case)
    dd_full = 2 * (volatility ** 2) * abs(full) / max(abs(excess), 1e-10)
    dd_half = 2 * (volatility ** 2) * abs(half) / max(abs(excess), 1e-10)

    # DD-targeting Kelly: find f such that expected DD = target
    # DD ≈ 2σ²f/μ = target → f = target*μ / (2σ²)
    dd_kelly = target_max_dd * abs(excess) / (2 * volatility ** 2)
    dd_kelly = np.clip(dd_kelly, 0, max_leverage)

    return KellyResult(
        full_kelly=float(full), half_kelly=float(half),
        dd_target_kelly=float(dd_kelly), expected_growth=float(growth),
        expected_dd_full=float(min(dd_full, 1.0)),
        expected_dd_half=float(min(dd_half, 1.0)),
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

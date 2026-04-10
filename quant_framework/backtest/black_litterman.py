"""Black-Litterman portfolio construction.

Combines market equilibrium returns with tactical views (alpha signals)
to produce stable, meaningful portfolio weights.

Avoids the extreme concentration of pure MVO and the return-blindness
of pure risk parity. This is the standard at multi-strategy firms.

Reference:
- Black & Litterman (1992): "Global Portfolio Optimization"
- He & Litterman (1999): "The Intuition Behind BL"
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class BLResult:
    weights: np.ndarray         # Optimal portfolio weights
    expected_returns: np.ndarray # BL combined (posterior) expected returns
    equilibrium_returns: np.ndarray  # Market-implied (prior) returns
    view_returns: np.ndarray    # Tactical views
    posterior_cov: np.ndarray   # Posterior covariance matrix
    risk_aversion: float

def black_litterman(
    covariance: np.ndarray,
    market_weights: np.ndarray,
    views: Optional[np.ndarray] = None,
    view_confidences: Optional[np.ndarray] = None,
    pick_matrix: Optional[np.ndarray] = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> BLResult:
    """Compute Black-Litterman optimal weights.

    Args:
        covariance: (N, N) asset covariance matrix
        market_weights: (N,) equilibrium (market-cap or risk-parity) weights
        views: (K,) vector of K view returns (e.g., [0.05, -0.02])
        view_confidences: (K,) confidence in each view (0 to 1, higher = more confident)
        pick_matrix: (K, N) matrix linking views to assets
        risk_aversion: Risk aversion parameter (λ). Higher = more conservative.
        tau: Scaling factor for prior uncertainty. ~0.025 to 0.05.

    Returns:
        BLResult with optimal weights and expected returns
    """
    Sigma = np.asarray(covariance, dtype=np.float64)
    w_mkt = np.asarray(market_weights, dtype=np.float64)
    N = len(w_mkt)

    # Step 1: Equilibrium (implied) returns
    pi = risk_aversion * Sigma @ w_mkt

    if views is None or pick_matrix is None:
        # No views: return equilibrium weights
        return BLResult(
            weights=w_mkt, expected_returns=pi,
            equilibrium_returns=pi, view_returns=np.array([]),
            posterior_cov=Sigma, risk_aversion=risk_aversion,
        )

    Q = np.asarray(views, dtype=np.float64)
    P = np.asarray(pick_matrix, dtype=np.float64)
    K = len(Q)

    # Step 2: View uncertainty (Omega)
    if view_confidences is not None:
        conf = np.asarray(view_confidences, dtype=np.float64)
        conf = np.clip(conf, 0.01, 0.99)
        # Omega diagonal: lower confidence → higher uncertainty
        omega_diag = np.array([
            tau * (P[k] @ Sigma @ P[k]) * (1.0 - c) / c
            for k, c in enumerate(conf)
        ])
    else:
        omega_diag = tau * np.array([P[k] @ Sigma @ P[k] for k in range(K)])
    Omega = np.diag(omega_diag)

    # Step 3: Posterior expected returns
    tau_Sigma = tau * Sigma
    inv_tau_Sigma = np.linalg.pinv(tau_Sigma)
    inv_Omega = np.linalg.pinv(Omega)

    # BL master formula: E[R] = [(τΣ)^{-1} + P'Ω^{-1}P]^{-1} [(τΣ)^{-1}π + P'Ω^{-1}Q]
    M = inv_tau_Sigma + P.T @ inv_Omega @ P
    M_inv = np.linalg.pinv(M)
    posterior_mu = M_inv @ (inv_tau_Sigma @ pi + P.T @ inv_Omega @ Q)
    posterior_cov = Sigma + M_inv

    # Step 4: Optimal weights from posterior
    w_star = (1.0 / risk_aversion) * np.linalg.pinv(posterior_cov) @ posterior_mu

    # Normalize to sum to ~1 (long-only adjustment)
    w_sum = np.sum(np.abs(w_star))
    if w_sum > 1e-10:
        w_star = w_star / w_sum

    return BLResult(
        weights=w_star, expected_returns=posterior_mu,
        equilibrium_returns=pi, view_returns=Q,
        posterior_cov=posterior_cov, risk_aversion=risk_aversion,
    )

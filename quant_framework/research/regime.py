"""Regime detection for adaptive portfolio management.

Identifies market regimes (bull/bear/range) using:
1. Gaussian Hidden Markov Model (HMM) — probabilistic state estimation
2. CUSUM changepoint detection — structural break identification
3. Regime-conditional statistics — per-regime Sharpe, vol, correlation

Critical for crypto: markets have 3-4 distinct regimes with different
optimal strategies and position sizing.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class RegimeState:
    label: int          # 0, 1, 2, ...
    name: str           # "bull", "bear", "range"
    mean_return: float
    volatility: float
    probability: float  # Steady-state probability
    avg_duration: float # Average bars in this regime

@dataclass
class RegimeResult:
    n_regimes: int
    states: List[RegimeState]
    regime_sequence: np.ndarray    # (T,) int array of regime labels
    regime_probs: np.ndarray       # (T, n_regimes) probability matrix
    transition_matrix: np.ndarray  # (n_regimes, n_regimes) transition probs
    log_likelihood: float
    bic: float

    def current_regime(self) -> int:
        return int(self.regime_sequence[-1])

    def current_probs(self) -> np.ndarray:
        return self.regime_probs[-1]

    def summary(self) -> str:
        lines = [f"Regime Detection: {self.n_regimes} regimes (BIC={self.bic:.1f})"]
        for s in self.states:
            lines.append(f"  {s.name}: μ={s.mean_return*100:.3f}%/bar vol={s.volatility*100:.2f}% prob={s.probability:.2f} dur={s.avg_duration:.0f} bars")
        lines.append(f"  Current regime: {self.states[self.current_regime()].name} (p={self.current_probs()[self.current_regime()]:.2f})")
        return "\n".join(lines)


def fit_gaussian_hmm(
    returns: np.ndarray,
    n_regimes: int = 2,
    n_iter: int = 100,
    seed: int = 42,
) -> RegimeResult:
    """Fit Gaussian HMM using Expectation-Maximization (Baum-Welch).

    Pure numpy implementation — no hmmlearn dependency.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = len(r)
    K = n_regimes
    rng = np.random.RandomState(seed)

    # Initialize parameters
    sorted_r = np.sort(r)
    quantiles = [sorted_r[int(T * (i + 0.5) / K)] for i in range(K)]
    mu = np.array(quantiles)
    sigma = np.full(K, np.std(r, ddof=1))
    # Transition matrix: high self-transition (sticky regimes)
    A = np.full((K, K), 0.05 / (K - 1))
    np.fill_diagonal(A, 0.95)
    pi = np.ones(K) / K

    # EM iterations
    log_lik = -np.inf
    for iteration in range(n_iter):
        # E-step: Forward-Backward
        # Emission probabilities
        B = np.zeros((T, K))
        for k in range(K):
            B[:, k] = sp_stats.norm.pdf(r, mu[k], max(sigma[k], 1e-10))
        B = np.maximum(B, 1e-300)

        # Forward pass (scaled)
        alpha = np.zeros((T, K))
        scale = np.zeros(T)
        alpha[0] = pi * B[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= max(scale[0], 1e-300)
        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ A) * B[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= max(scale[t], 1e-300)

        new_log_lik = np.sum(np.log(np.maximum(scale, 1e-300)))

        # Backward pass (scaled)
        beta = np.zeros((T, K))
        beta[T-1] = 1.0
        for t in range(T-2, -1, -1):
            beta[t] = A @ (B[t+1] * beta[t+1])
            beta[t] /= max(scale[t+1], 1e-300)

        # Posterior probabilities
        gamma = alpha * beta
        gamma_sum = gamma.sum(axis=1, keepdims=True)
        gamma /= np.maximum(gamma_sum, 1e-300)

        # Xi (transition posteriors)
        xi_sum = np.zeros((K, K))
        for t in range(T-1):
            xi_t = np.outer(alpha[t], B[t+1] * beta[t+1]) * A
            xi_t /= max(xi_t.sum(), 1e-300)
            xi_sum += xi_t

        # M-step
        gamma_sum_k = gamma.sum(axis=0)
        gamma_sum_k = np.maximum(gamma_sum_k, 1e-10)

        pi = gamma[0] / max(gamma[0].sum(), 1e-300)

        for k in range(K):
            mu[k] = np.sum(gamma[:, k] * r) / gamma_sum_k[k]
            diff = r - mu[k]
            sigma[k] = np.sqrt(np.sum(gamma[:, k] * diff**2) / gamma_sum_k[k])
            sigma[k] = max(sigma[k], 1e-6)

        A_new = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-300)
        A = A_new

        # Check convergence
        if abs(new_log_lik - log_lik) < 1e-6 and iteration > 10:
            break
        log_lik = new_log_lik

    # Viterbi decoding (most likely state sequence)
    log_B = np.log(np.maximum(B, 1e-300))
    log_A = np.log(np.maximum(A, 1e-300))
    log_pi = np.log(np.maximum(pi, 1e-300))

    V = np.zeros((T, K))
    ptr = np.zeros((T, K), dtype=int)
    V[0] = log_pi + log_B[0]
    for t in range(1, T):
        for k in range(K):
            scores = V[t-1] + log_A[:, k]
            ptr[t, k] = np.argmax(scores)
            V[t, k] = scores[ptr[t, k]] + log_B[t, k]

    # Backtrack
    path = np.zeros(T, dtype=int)
    path[T-1] = np.argmax(V[T-1])
    for t in range(T-2, -1, -1):
        path[t] = ptr[t+1, path[t+1]]

    # Sort regimes by mean return (regime 0 = lowest return = "bear")
    order = np.argsort(mu)
    mu = mu[order]
    sigma = sigma[order]
    A = A[order][:, order]
    pi = pi[order]
    gamma = gamma[:, order]
    remap = np.argsort(order)
    path = np.array([remap[s] for s in path])

    # Build result
    regime_names = {2: ["bear", "bull"], 3: ["bear", "range", "bull"]}
    names = regime_names.get(K, [f"regime_{i}" for i in range(K)])

    states = []
    for k in range(K):
        # Average duration = 1 / (1 - A[k,k])
        avg_dur = 1.0 / max(1.0 - A[k, k], 1e-6)
        states.append(RegimeState(
            label=k, name=names[k],
            mean_return=float(mu[k]),
            volatility=float(sigma[k]),
            probability=float(pi[k]),
            avg_duration=float(avg_dur),
        ))

    n_params = K * 3 + K * (K - 1)  # mu, sigma, pi + transitions
    bic = n_params * np.log(T) - 2 * log_lik

    return RegimeResult(
        n_regimes=K, states=states,
        regime_sequence=path, regime_probs=gamma,
        transition_matrix=A, log_likelihood=log_lik, bic=bic,
    )


def cusum_changepoints(
    returns: np.ndarray,
    threshold: float = 5.0,
) -> List[int]:
    """Detect structural breaks using CUSUM (cumulative sum control chart).

    Returns indices where regime changes are detected.
    threshold controls sensitivity (higher = fewer breaks).
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    mu = np.mean(r)
    sigma = np.std(r, ddof=1)
    if sigma < 1e-14:
        return []

    s_pos = np.zeros(n)
    s_neg = np.zeros(n)
    changepoints = []

    for t in range(1, n):
        z = (r[t] - mu) / sigma
        s_pos[t] = max(0, s_pos[t-1] + z - 0.5)
        s_neg[t] = max(0, s_neg[t-1] - z - 0.5)
        if s_pos[t] > threshold or s_neg[t] > threshold:
            changepoints.append(t)
            s_pos[t] = 0
            s_neg[t] = 0

    return changepoints

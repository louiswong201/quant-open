"""Shrinkage covariance estimators for portfolio construction.

Implements Ledoit-Wolf (2004) analytical shrinkage toward constant-correlation
target and Oracle Approximating Shrinkage (OAS, Chen et al. 2010).

Both estimators are pure-numpy with no sklearn dependency, ensuring
deterministic results and minimal overhead inside the backtest loop.

References
----------
- Ledoit & Wolf (2004) "A well-conditioned estimator for large-dimensional
  covariance matrices" Journal of Multivariate Analysis 88(2):365-411
- Chen, Wiesel, Eldar & Hero (2010) "Shrinkage Algorithms for MMSE
  Covariance Estimation" IEEE Trans. Signal Processing 58(10):5016-5029
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ledoit_wolf_shrinkage",
    "oracle_approximating_shrinkage",
    "sample_covariance",
    "constant_correlation_target",
]


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance matrix (T, N) -> (N, N).

    Uses ddof=1 (Bessel correction) for unbiased estimation.
    Handles single-asset (1D array or N=1 column) edge case gracefully.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim == 1:
        returns = returns.reshape(-1, 1)
    T, N = returns.shape
    if T < 2:
        return np.eye(N, dtype=np.float64)
    X = returns - returns.mean(axis=0)
    return (X.T @ X) / (T - 1)


def constant_correlation_target(returns: np.ndarray) -> np.ndarray:
    """Constant-correlation shrinkage target (Ledoit-Wolf 2004, Eq. 2).

    Target F: diagonal = sample variances, off-diagonal = avg_corr * sqrt(var_i * var_j).
    This preserves individual volatilities while regularizing the correlation structure.
    Better than identity target for portfolio construction (identity ignores volatility).
    """
    T, N = returns.shape
    S = sample_covariance(returns)
    var = np.diag(S).copy()
    # Clamp tiny variances to avoid division by zero
    var_safe = np.maximum(var, 1e-20)
    std = np.sqrt(var_safe)

    # Average pairwise correlation (excluding diagonal)
    corr = S / np.outer(std, std)
    np.fill_diagonal(corr, 0.0)
    n_pairs = N * (N - 1) if N > 1 else 1
    avg_corr = corr.sum() / n_pairs

    # Target: constant correlation matrix with sample variances
    F = avg_corr * np.outer(std, std)
    np.fill_diagonal(F, var)
    return F


def ledoit_wolf_shrinkage(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) analytical shrinkage toward constant-correlation target.

    Computes the optimal shrinkage intensity analytically (no cross-validation needed).
    Returns the shrunk covariance matrix: delta*F + (1-delta)*S.

    Parameters
    ----------
    returns : np.ndarray
        (T, N) matrix of asset returns. T=observations, N=assets.

    Returns
    -------
    np.ndarray
        (N, N) positive semi-definite shrunk covariance matrix.
    """
    returns = np.asarray(returns, dtype=np.float64)
    T, N = returns.shape

    if T < 2 or N < 2:
        return sample_covariance(returns)

    # De-mean
    X = returns - returns.mean(axis=0)

    # Sample covariance (1/T scaling for shrinkage formula, not ddof=1)
    S = (X.T @ X) / T

    # Shrinkage target: constant correlation
    var = np.diag(S).copy()
    var_safe = np.maximum(var, 1e-20)
    std = np.sqrt(var_safe)
    corr = S / np.outer(std, std)
    np.fill_diagonal(corr, 0.0)
    n_pairs = N * (N - 1)
    r_bar = corr.sum() / n_pairs if n_pairs > 0 else 0.0

    F = r_bar * np.outer(std, std)
    np.fill_diagonal(F, var)

    # --- Compute optimal shrinkage intensity (Ledoit-Wolf Lemma 3.1) ---
    # pi_hat: sum of asymptotic variances of entries of S
    # rho_hat: sum of asymptotic covariances of entries of F and S
    # gamma_hat: squared Frobenius norm of (S - F)

    # pi_hat: sum_ij of Var(s_ij)
    # Var(s_ij) ≈ (1/T) * E[(x_i*x_j - s_ij)^2]
    Xsq = X ** 2
    pi_mat = (Xsq.T @ Xsq) / T - S ** 2
    pi_hat = pi_mat.sum()

    # gamma_hat: ||S - F||_F^2
    D = S - F
    gamma_hat = (D * D).sum()

    # rho_hat: for constant-correlation target
    # rho_diag: sum of diagonal elements of pi (same as pi for diag)
    rho_diag = np.diag(pi_mat).sum()

    # rho_off: sum over i≠j of (pi_ij * std_j/std_i + pi_ji * std_i/std_j) / 2
    # Approximation: rho_off ≈ r_bar/2 * sum_{i≠j} (sqrt(var_j/var_i) + sqrt(var_i/var_j)) * pi_ij_term
    # Simplified (Ledoit-Wolf 2004 Theorem 1):
    # Vectorized theta_mat computation (replaces O(N^2) Python loop)
    # For each pair (i,j), compute: r_bar * 0.5 * (sqrt(var_j/var_i) + sqrt(var_i/var_j)) * term_ij
    # where term_ij = mean((x_i * x_j)^2) - s_ij^2

    X2 = X ** 2  # (T, N)
    cross_sq = (X2.T @ X2) / T  # (N, N): E[(X_i X_j)^2] for i,j
    term_mat = cross_sq - S ** 2  # (N, N)

    # sqrt(var_j/var_i) + sqrt(var_i/var_j) matrix
    ratio = np.sqrt(np.outer(var_safe, 1.0 / var_safe))  # (N, N): sqrt(var_i/var_j)
    sym_ratio = 0.5 * (ratio + ratio.T)  # symmetric: 0.5*(sqrt(vj/vi) + sqrt(vi/vj))

    theta_mat = r_bar * sym_ratio * term_mat
    np.fill_diagonal(theta_mat, 0.0)  # Exclude diagonal

    rho_hat = rho_diag + theta_mat.sum()

    # kappa = (pi - rho) / gamma
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 1e-20 else 0.0

    # Optimal shrinkage: delta = max(0, min(1, kappa/T))
    delta = max(0.0, min(1.0, kappa / T))

    # Shrunk covariance (use ddof=1 scaled S for final result)
    S_unbiased = S * T / (T - 1)
    F_unbiased = F * T / (T - 1)
    sigma = delta * F_unbiased + (1.0 - delta) * S_unbiased

    # PSD guarantee: floor negative eigenvalues
    eig_vals = np.linalg.eigvalsh(sigma)
    if eig_vals.min() < 0:
        sigma += (-eig_vals.min() + 1e-10) * np.eye(sigma.shape[0])

    return sigma


def oracle_approximating_shrinkage(returns: np.ndarray) -> np.ndarray:
    """Oracle Approximating Shrinkage (OAS) toward scaled identity.

    Chen, Wiesel, Eldar & Hero (2010). Simpler than Ledoit-Wolf,
    shrinks toward mu*I where mu = trace(S)/N.

    Parameters
    ----------
    returns : np.ndarray
        (T, N) matrix of asset returns.

    Returns
    -------
    np.ndarray
        (N, N) shrunk covariance matrix.
    """
    returns = np.asarray(returns, dtype=np.float64)
    T, N = returns.shape

    if T < 2 or N < 2:
        return sample_covariance(returns)

    S = sample_covariance(returns)
    mu = np.trace(S) / N

    # OAS shrinkage intensity (Chen et al. 2010, Theorem 1)
    S2 = S @ S
    trS2 = np.trace(S2)
    trS_sq = np.trace(S) ** 2

    # rho = [(1-2/N)*trS2 + trS^2] / [(T+1-2/N)*(trS2 - trS^2/N)]
    num = (1.0 - 2.0 / N) * trS2 + trS_sq
    den = (T + 1.0 - 2.0 / N) * (trS2 - trS_sq / N)

    if abs(den) < 1e-20:
        rho = 1.0
    else:
        rho = max(0.0, min(1.0, num / den))

    return rho * mu * np.eye(N) + (1.0 - rho) * S


# =====================================================================
# Large-scale accelerated estimators (N >= 100 assets)
# =====================================================================


def factor_model_covariance(
    returns: np.ndarray,
    n_factors: int = 10,
    shrinkage: float = 0.0,
) -> np.ndarray:
    """Low-rank factor model covariance via randomized SVD.

    For N >> 100 assets, full N x N covariance is expensive and poorly
    conditioned. A factor model approximation: Sigma ≈ B @ B.T + D
    where B is (N, k) factor loadings and D is diagonal idiosyncratic risk.

    Uses scipy.sparse.linalg.svds (randomized, O(T*N*k)) instead of
    full SVD (O(T*N*min(T,N))).

    Parameters
    ----------
    returns : np.ndarray
        (T, N) matrix of returns.
    n_factors : int
        Number of factors (rank of approximation). Default 10.
        Rule of thumb: min(N//5, 20) for diversified portfolios.
    shrinkage : float
        Optional Ledoit-Wolf shrinkage on top of factor model.
        0.0 = pure factor model, 1.0 = full shrinkage.

    Returns
    -------
    np.ndarray
        (N, N) factor-model covariance matrix.

    References
    ----------
    Halko, Martinsson & Tropp (2011) "Finding Structure with Randomness"
    """
    from scipy.sparse.linalg import svds

    returns = np.asarray(returns, dtype=np.float64)
    T, N = returns.shape

    if T < 2 or N < 2:
        return sample_covariance(returns)

    # Limit factors to rank of data
    k = min(n_factors, min(T, N) - 1)
    if k < 1:
        return sample_covariance(returns)

    X = returns - returns.mean(axis=0)

    # Randomized SVD (much faster than full for large N)
    try:
        U, s, Vt = svds(X / np.sqrt(T - 1), k=k)
    except Exception:
        # Fallback to full SVD if sparse fails
        U, s, Vt = np.linalg.svd(X / np.sqrt(T - 1), full_matrices=False)
        U, s, Vt = U[:, :k], s[:k], Vt[:k, :]

    # Factor loadings: B = V.T * diag(s)
    B = Vt.T * s  # (N, k)

    # Low-rank covariance: B @ B.T
    cov_factor = B @ B.T

    # Idiosyncratic variance: diagonal residual
    S_full = sample_covariance(returns)
    D = np.diag(np.maximum(np.diag(S_full) - np.diag(cov_factor), 1e-10))

    # Factor model: Sigma = B @ B.T + D
    sigma = cov_factor + D

    # Optional shrinkage blend
    if shrinkage > 0:
        sigma_lw = ledoit_wolf_shrinkage(returns)
        sigma = (1.0 - shrinkage) * sigma + shrinkage * sigma_lw

    return sigma


def adaptive_covariance(
    returns: np.ndarray,
    n_assets_threshold: int = 80,
    n_factors: int = 10,
) -> np.ndarray:
    """Automatically select the best covariance estimator based on universe size.

    - N < threshold: Ledoit-Wolf analytical shrinkage (exact, O(N^2*T))
    - N >= threshold: Factor model + Ledoit-Wolf blend (approximate, O(N*k*T))

    This is the recommended default for production portfolio construction.

    Parameters
    ----------
    returns : np.ndarray
        (T, N) return matrix.
    n_assets_threshold : int
        Switch to factor model above this many assets.
    n_factors : int
        Number of factors for large-universe approximation.
    """
    T, N = returns.shape
    if N < n_assets_threshold:
        return ledoit_wolf_shrinkage(returns)
    else:
        return factor_model_covariance(returns, n_factors=n_factors, shrinkage=0.3)

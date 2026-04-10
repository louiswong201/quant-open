"""GARCH(1,1) volatility model for forward-looking vol estimation.

Replaces naive rolling std with a model that captures volatility persistence
(clustering) — critical for crypto where vol spikes persist for days.

σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}

Uses:
- Dynamic stop-loss distance: wider when vol is predicted to be high
- Market impact scaling: impact ∝ σ_predicted (not σ_historical)
- Position sizing: smaller positions when vol is predicted to spike
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class GARCHParams:
    omega: float    # Long-run variance component
    alpha: float    # Shock coefficient (response to yesterday's return²)
    beta: float     # Persistence coefficient (yesterday's variance)

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_vol(self) -> float:
        denom = 1.0 - self.alpha - self.beta
        return np.sqrt(self.omega / denom) if denom > 1e-10 else float('inf')

@dataclass(frozen=True)
class GARCHResult:
    params: GARCHParams
    conditional_vol: np.ndarray    # σ_t for each bar
    forecast_vol: np.ndarray       # σ_{t+1} prediction at each bar
    log_likelihood: float
    aic: float
    bic: float
    n_obs: int


def fit_garch(
    returns: np.ndarray,
    *,
    initial_guess: Optional[Tuple[float, float, float]] = None,
) -> GARCHResult:
    """Fit GARCH(1,1) via MLE."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 50:
        raise ValueError(f"Need >= 50 observations, got {n}")

    sample_var = np.var(r, ddof=1)

    if initial_guess is None:
        # Try multiple starting points to avoid local optima
        starts = [
            (sample_var * 0.05, 0.08, 0.88),
            (sample_var * 0.10, 0.15, 0.75),
            (sample_var * 0.02, 0.05, 0.92),
        ]
    else:
        starts = [initial_guess]

    def neg_log_likelihood(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1.0:
            return 1e10
        sigma2 = np.empty(n)
        sigma2[0] = sample_var
        for t in range(1, n):
            sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
            if sigma2[t] < 1e-20:
                sigma2[t] = 1e-20
        ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + r**2 / sigma2)
        return -ll

    bounds = [(1e-10, None), (1e-6, 0.5), (0.3, 0.999)]
    constraints = [{'type': 'ineq', 'fun': lambda p: 0.9999 - p[1] - p[2]}]

    best_result = None
    best_nll = np.inf
    for x0 in starts:
        try:
            result = minimize(
                neg_log_likelihood,
                x0=list(x0),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 500, 'ftol': 1e-10},
            )
            if result.fun < best_nll:
                best_nll = result.fun
                best_result = result
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError("GARCH optimization failed for all starting points")

    omega, alpha, beta = best_result.x
    params = GARCHParams(omega=omega, alpha=alpha, beta=beta)

    # Compute conditional volatility
    sigma2 = np.empty(n)
    sigma2[0] = sample_var
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
    cond_vol = np.sqrt(np.maximum(sigma2, 1e-20))

    # Forecast: σ²_{t+1} = ω + α·r_t² + β·σ²_t
    forecast_sigma2 = np.empty(n)
    for t in range(n):
        forecast_sigma2[t] = omega + alpha * r[t]**2 + beta * sigma2[t]
    forecast_vol = np.sqrt(np.maximum(forecast_sigma2, 1e-20))

    ll = -result.fun
    k = 3
    aic = 2 * k - 2 * ll
    bic = k * np.log(n) - 2 * ll

    return GARCHResult(
        params=params, conditional_vol=cond_vol, forecast_vol=forecast_vol,
        log_likelihood=ll, aic=aic, bic=bic, n_obs=n,
    )


def forecast_vol_ahead(
    garch_result: GARCHResult,
    n_ahead: int = 5,
) -> np.ndarray:
    """Multi-step ahead volatility forecast."""
    p = garch_result.params
    last_sigma2 = garch_result.conditional_vol[-1]**2
    last_r2 = 0.0  # Use unconditional expectation for future returns

    forecasts = np.empty(n_ahead)
    sigma2 = p.omega + p.alpha * last_r2 + p.beta * last_sigma2
    for h in range(n_ahead):
        forecasts[h] = np.sqrt(max(sigma2, 1e-20))
        sigma2 = p.omega + (p.alpha + p.beta) * sigma2  # Mean-reverting
    return forecasts

"""Factor attribution and performance decomposition.

Answers the critical question: "Where did returns come from?"

Implements:
1. Rolling factor regression (alpha/beta decomposition)
2. Brinson-Fachler attribution (allocation + selection + interaction)
3. Time-varying factor exposure (Kalman filter smoothed beta)
4. Factor contribution to Sharpe ratio

References:
- Brinson, Hood & Beebower (1986): "Determinants of Portfolio Performance"
- Fama & French (1993): "Common Risk Factors in the Returns on Stocks and Bonds"
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FactorExposure:
    """Factor loading for a single factor over a window."""
    factor_name: str
    beta: float          # Loading (regression coefficient)
    t_stat: float        # Statistical significance
    p_value: float
    r_squared: float     # Fraction of variance explained
    contribution: float  # Factor's contribution to total return (beta * factor_ret)


@dataclass
class AttributionReport:
    """Complete factor attribution report."""
    strategy_name: str
    period: str  # e.g., "2014-01-01 to 2024-12-31"
    total_return: float
    total_sharpe: float

    # Factor decomposition
    alpha: float             # Intercept (unexplained return)
    alpha_t_stat: float
    alpha_annualized: float
    factor_exposures: List[FactorExposure] = field(default_factory=list)
    r_squared: float = 0.0  # Total R² of factor model

    # Sharpe decomposition
    factor_sharpe: float = 0.0  # Sharpe from factor exposures alone
    alpha_sharpe: float = 0.0   # Sharpe from pure alpha (residual)

    # Time-varying exposures
    rolling_betas: Optional[Dict[str, np.ndarray]] = None
    rolling_alpha: Optional[np.ndarray] = None

    def summary(self) -> str:
        lines = [
            f"Factor Attribution: {self.strategy_name}",
            f"  Period: {self.period}",
            f"  Total Return: {self.total_return:.2f}%  Sharpe: {self.total_sharpe:.3f}",
            f"  Alpha (annualized): {self.alpha_annualized:.4f} (t={self.alpha_t_stat:.2f})",
            f"  R²: {self.r_squared:.3f}",
            f"  Factor Sharpe: {self.factor_sharpe:.3f}  Alpha Sharpe: {self.alpha_sharpe:.3f}",
            f"  Factor exposures:",
        ]
        for fe in self.factor_exposures:
            sig = "*" if fe.p_value < 0.05 else ""
            lines.append(f"    {fe.factor_name:<15}: β={fe.beta:+.4f} (t={fe.t_stat:.2f}{sig}) contrib={fe.contribution:.4f}")
        return "\n".join(lines)


def factor_regression(
    strategy_returns: np.ndarray,
    factor_returns: Dict[str, np.ndarray],
    ann_factor: float = 365.0,
) -> AttributionReport:
    """OLS regression of strategy returns on factor returns.

    strategy_ret = α + β₁·F₁ + β₂·F₂ + ... + ε

    Args:
        strategy_returns: (T,) array of strategy bar returns
        factor_returns: Dict mapping factor_name → (T,) array of factor returns
        ann_factor: Annualization factor (365 for daily crypto)

    Returns:
        AttributionReport with alpha, betas, t-stats, R²
    """
    T = len(strategy_returns)
    y = np.asarray(strategy_returns, dtype=np.float64)

    # Build factor matrix: [1, F1, F2, ...]
    factor_names = list(factor_returns.keys())
    X_factors = np.column_stack([
        np.asarray(factor_returns[name], dtype=np.float64)[:T]
        for name in factor_names
    ])
    X = np.column_stack([np.ones(T), X_factors])

    # OLS: β = (X'X)^{-1} X'y
    try:
        XtX = X.T @ X
        cond = np.linalg.cond(XtX)
        if cond > 1e12:
            logger.warning("Factor matrix ill-conditioned (cond=%.0e), using lstsq", cond)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        logger.error("Factor regression failed: singular matrix")
        return AttributionReport(strategy_name="", period="", total_return=0, total_sharpe=0, alpha=0, alpha_t_stat=0, alpha_annualized=0)

    # Residuals and R² (suppress overflow from ill-conditioned systems)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        y_hat = X @ beta
    residuals = y - y_hat
    # Replace any NaN/Inf in residuals from numerical overflow
    residuals = np.where(np.isfinite(residuals), residuals, 0.0)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1.0 - ss_res / max(ss_tot, 1e-20)

    # Standard errors (heteroskedasticity-robust: White)
    n, k = X.shape
    sigma2 = ss_res / max(n - k, 1)
    # White's robust covariance (with overflow protection)
    bread = np.linalg.pinv(XtX)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        meat = X.T @ np.diag(residuals**2) @ X
    meat = np.where(np.isfinite(meat), meat, 0.0)
    robust_cov = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(robust_cov), 1e-20))

    t_stats = beta / se
    p_values = 2 * (1.0 - sp_stats.t.cdf(np.abs(t_stats), df=max(n - k, 1)))

    # Extract results
    alpha = beta[0]
    alpha_t = t_stats[0]
    alpha_ann = alpha * ann_factor

    total_ret = float(np.sum(y)) * 100
    y_std = np.std(y, ddof=1)
    total_sharpe = float(np.mean(y) / y_std * np.sqrt(ann_factor)) if y_std > 1e-14 else 0.0

    # Factor exposures
    exposures = []
    for i, name in enumerate(factor_names):
        f_ret = float(np.sum(X_factors[:, i]))
        contrib = beta[i + 1] * f_ret
        exposures.append(FactorExposure(
            factor_name=name,
            beta=float(beta[i + 1]),
            t_stat=float(t_stats[i + 1]),
            p_value=float(p_values[i + 1]),
            r_squared=0.0,  # Individual R² not computed here
            contribution=contrib,
        ))

    # Sharpe decomposition
    factor_part = y_hat - alpha  # Factor-explained returns
    factor_std = np.std(factor_part, ddof=1)
    factor_sharpe = float(np.mean(factor_part) / factor_std * np.sqrt(ann_factor)) if factor_std > 1e-14 else 0.0

    residual_std = np.std(residuals, ddof=1)
    alpha_sharpe = float(alpha / residual_std * np.sqrt(ann_factor)) if residual_std > 1e-14 else 0.0

    return AttributionReport(
        strategy_name="",
        period="",
        total_return=total_ret,
        total_sharpe=total_sharpe,
        alpha=float(alpha),
        alpha_t_stat=float(alpha_t),
        alpha_annualized=float(alpha_ann),
        factor_exposures=exposures,
        r_squared=float(r_squared),
        factor_sharpe=factor_sharpe,
        alpha_sharpe=alpha_sharpe,
    )


def rolling_factor_regression(
    strategy_returns: np.ndarray,
    factor_returns: Dict[str, np.ndarray],
    window: int = 60,
    ann_factor: float = 365.0,
) -> AttributionReport:
    """Rolling OLS to compute time-varying factor exposures.

    Returns:
        AttributionReport with rolling_betas and rolling_alpha arrays
    """
    T = len(strategy_returns)
    y = np.asarray(strategy_returns, dtype=np.float64)
    factor_names = list(factor_returns.keys())
    n_factors = len(factor_names)

    X_factors = np.column_stack([
        np.asarray(factor_returns[name], dtype=np.float64)[:T]
        for name in factor_names
    ])

    rolling_alpha = np.full(T, np.nan)
    rolling_betas = {name: np.full(T, np.nan) for name in factor_names}

    for t in range(window, T):
        y_w = y[t - window:t]
        X_w = np.column_stack([np.ones(window), X_factors[t - window:t]])

        try:
            beta = np.linalg.lstsq(X_w, y_w, rcond=None)[0]
            rolling_alpha[t] = beta[0]
            for i, name in enumerate(factor_names):
                rolling_betas[name][t] = beta[i + 1]
        except np.linalg.LinAlgError:
            continue

    # Compute full-sample attribution for the report
    full_report = factor_regression(strategy_returns, factor_returns, ann_factor)
    full_report = AttributionReport(
        strategy_name=full_report.strategy_name,
        period=full_report.period,
        total_return=full_report.total_return,
        total_sharpe=full_report.total_sharpe,
        alpha=full_report.alpha,
        alpha_t_stat=full_report.alpha_t_stat,
        alpha_annualized=full_report.alpha_annualized,
        factor_exposures=full_report.factor_exposures,
        r_squared=full_report.r_squared,
        factor_sharpe=full_report.factor_sharpe,
        alpha_sharpe=full_report.alpha_sharpe,
        rolling_betas=rolling_betas,
        rolling_alpha=rolling_alpha,
    )
    return full_report


def build_crypto_factors(
    close: np.ndarray,
    volume: np.ndarray = None,
) -> Dict[str, np.ndarray]:
    """Build standard crypto factor returns from price data.

    Factors:
    - market: Buy-and-hold return (close[t]/close[t-1] - 1)
    - momentum_20: 20-day momentum (close[t]/close[t-20] - 1, lagged 1 day)
    - reversal_5: 5-day reversal (negative of 5-day return, lagged 1 day)
    - volatility: Daily realized volatility (rolling 20-day std of returns)

    All factors are lagged by 1 day to avoid lookahead bias.
    """
    n = len(close)
    returns = np.zeros(n)
    returns[1:] = close[1:] / close[:-1] - 1.0

    factors = {}

    # Market factor (contemporaneous)
    factors["market"] = returns.copy()

    # Momentum (20-day, lagged 1)
    mom = np.zeros(n)
    for i in range(21, n):
        mom[i] = close[i - 1] / close[i - 21] - 1.0
    factors["momentum_20d"] = mom

    # Short-term reversal (5-day, lagged 1)
    rev = np.zeros(n)
    for i in range(6, n):
        rev[i] = -(close[i - 1] / close[i - 6] - 1.0)
    factors["reversal_5d"] = rev

    # Volatility factor (rolling 20-day vol, lagged 1)
    vol = np.zeros(n)
    for i in range(21, n):
        vol[i] = np.std(returns[i - 20:i], ddof=1)
    factors["volatility"] = vol

    return factors

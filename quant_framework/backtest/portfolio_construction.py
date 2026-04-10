"""Portfolio construction layer: covariance estimation -> weight optimization -> rebalance.

Integrates with the backtest engine to provide dynamic portfolio allocation
across multiple strategies/assets with proper rebalancing cadence.

Supports:
- Ledoit-Wolf / OAS shrinkage covariance estimators
- Risk Parity (equal risk contribution, Maillard-Roncalli-Teiletche 2010)
- Mean-Variance Optimization (Markowitz 1952 with shrinkage)
- Inverse volatility weighting
- Equal weighting
- Rebalance calendar: daily / weekly / monthly / quarterly / custom N-bar

Usage in backtest loop::

    constructor = PortfolioConstructor(
        method="risk_parity",
        rebalance_freq="monthly",
        shrinkage="ledoit_wolf",
        max_weight=0.40,
    )

    for bar_idx in range(burn_in, T):
        if constructor.should_rebalance(bar_idx, dates[bar_idx]):
            weights = constructor.compute_weights(
                returns[:bar_idx],  # only past data, no lookahead
                bar_idx,
            )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .covariance import (
    ledoit_wolf_shrinkage,
    oracle_approximating_shrinkage,
    sample_covariance,
)

logger = logging.getLogger(__name__)

__all__ = ["PortfolioConstructor", "RebalanceCalendar"]


# ---------------------------------------------------------------------------
# Rebalance Calendar
# ---------------------------------------------------------------------------


class RebalanceCalendar:
    """Determines which bars trigger a portfolio rebalance.

    Supports fixed-frequency schedules and custom bar intervals.

    Parameters
    ----------
    freq : str
        "daily", "weekly", "monthly", "quarterly", or "every_N" (e.g., "every_30").
    """

    def __init__(self, freq: str = "monthly") -> None:
        self._freq = freq.lower().strip()
        self._last_rebalance_bar: int = -999
        self._last_rebalance_month: int = -1
        self._last_rebalance_week: int = -1
        self._last_rebalance_quarter: int = -1

        # Parse "every_N" pattern
        self._fixed_interval: Optional[int] = None
        if self._freq.startswith("every_"):
            try:
                self._fixed_interval = int(self._freq.split("_")[1])
            except (IndexError, ValueError):
                raise ValueError(f"Invalid rebalance_freq: '{freq}'. Use 'every_N' with integer N.")

    def should_rebalance(self, bar_index: int, date: pd.Timestamp) -> bool:
        """Return True if this bar should trigger rebalancing."""
        if bar_index == 0:
            # Always rebalance on first bar
            self._update_state(bar_index, date)
            return True

        if self._freq == "daily":
            self._update_state(bar_index, date)
            return True

        if self._freq == "weekly":
            week = date.isocalendar()[1]
            if week != self._last_rebalance_week:
                self._update_state(bar_index, date)
                return True
            return False

        if self._freq == "monthly":
            month = date.month
            if month != self._last_rebalance_month:
                self._update_state(bar_index, date)
                return True
            return False

        if self._freq == "quarterly":
            quarter = (date.month - 1) // 3
            if quarter != self._last_rebalance_quarter:
                self._update_state(bar_index, date)
                return True
            return False

        if self._fixed_interval is not None:
            if (bar_index - self._last_rebalance_bar) >= self._fixed_interval:
                self._update_state(bar_index, date)
                return True
            return False

        raise ValueError(f"Unknown rebalance frequency: '{self._freq}'")

    def _update_state(self, bar_index: int, date: pd.Timestamp) -> None:
        self._last_rebalance_bar = bar_index
        self._last_rebalance_month = date.month
        self._last_rebalance_week = date.isocalendar()[1]
        self._last_rebalance_quarter = (date.month - 1) // 3


# ---------------------------------------------------------------------------
# Weight Optimization Methods
# ---------------------------------------------------------------------------


def _risk_parity_weights(
    cov: np.ndarray,
    max_weight: float = 0.40,
    min_weight: float = 0.0,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Equal Risk Contribution portfolio (Maillard, Roncalli & Teiletche 2010).

    Each asset contributes equally to total portfolio variance:
        w_i * (Sigma @ w)_i = portfolio_var / N  for all i

    Solved via iterative proportional fitting (Newton-like update).
    """
    N = cov.shape[0]
    if N == 0:
        return np.array([], dtype=np.float64)
    if N == 1:
        return np.array([1.0], dtype=np.float64)

    # Initialize with inverse-vol
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-20))
    w = 1.0 / vol
    w /= w.sum()

    for _ in range(max_iter):
        sigma_w = cov @ w
        risk_contrib = w * sigma_w
        total_risk = risk_contrib.sum()

        if total_risk < 1e-20:
            w = np.ones(N) / N
            break

        target = total_risk / N
        # Newton update: w_new = w * sqrt(target / rc_i)
        rc_safe = np.maximum(risk_contrib, 1e-20)
        w_new = w * np.sqrt(target / rc_safe)
        w_new = np.maximum(w_new, 1e-12)
        w_new /= w_new.sum()

        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new

    # Apply weight constraints
    w = np.clip(w, min_weight, max_weight)
    w_sum = w.sum()
    if w_sum > 0:
        w /= w_sum
    else:
        w = np.ones(N) / N

    return w


def _mvo_weights(
    returns: np.ndarray,
    cov: np.ndarray,
    max_weight: float = 0.40,
    min_weight: float = 0.0,
    target_return: Optional[float] = None,
) -> np.ndarray:
    """Mean-Variance Optimization (constrained, with optional return target).

    Minimizes portfolio variance subject to:
    - weights sum to 1
    - min_weight <= w_i <= max_weight
    - optional: w.T @ mu >= target_return
    """
    from scipy.optimize import minimize

    N = cov.shape[0]
    if N == 0:
        return np.array([], dtype=np.float64)
    if N == 1:
        return np.array([1.0], dtype=np.float64)

    mu = returns.mean(axis=0)

    # Regularize covariance to ensure positive definiteness
    # This prevents extreme weights from ill-conditioned matrices
    # (common with small samples or highly correlated assets)
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 1e-8:
        # Add ridge regularization: cov_reg = cov + lambda * I
        # lambda = max(0, -min_eigval + 1e-6) ensures PD
        ridge = max(0.0, -float(eigvals.min()) + 1e-6)
        cov_reg = cov + ridge * np.eye(N)
    else:
        cov_reg = cov

    def objective(w):
        return float(w @ cov_reg @ w)

    def grad(w):
        return 2.0 * (cov_reg @ w)

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if target_return is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w: w @ mu - target_return,
        })

    bounds = [(min_weight, max_weight)] * N
    w0 = np.ones(N) / N

    result = minimize(
        objective, w0, jac=grad, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )

    w = result.x if result.success else w0
    w = np.clip(w, min_weight, max_weight)
    w_sum = w.sum()
    if w_sum > 0:
        w /= w_sum
    return w


def _min_cvar_weights(
    returns: np.ndarray,
    cov: np.ndarray,
    max_weight: float = 0.40,
    min_weight: float = 0.0,
    confidence: float = 0.95,
) -> np.ndarray:
    """Minimize Conditional Value-at-Risk (CVaR) via linear programming.

    Uses historical simulation: CVaR = mean of worst (1-alpha)% returns.
    Rockafellar & Uryasev (2000) formulation.
    """
    from scipy.optimize import minimize

    T, N = returns.shape
    if N == 0:
        return np.array([], dtype=np.float64)
    if N == 1:
        return np.array([1.0], dtype=np.float64)

    alpha = 1.0 - confidence
    k = max(1, int(T * alpha))  # number of worst observations

    def objective(w):
        port_ret = returns @ w
        sorted_ret = np.sort(port_ret)
        cvar = -sorted_ret[:k].mean()  # negative because we minimize loss
        return cvar

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(min_weight, max_weight)] * N
    w0 = np.ones(N) / N

    result = minimize(
        objective, w0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    w = result.x if result.success else w0
    w = np.clip(w, min_weight, max_weight)
    s = w.sum()
    if s > 0:
        w /= s
    return w


def _inverse_vol_weights(
    cov: np.ndarray,
    max_weight: float = 0.40,
    min_weight: float = 0.0,
) -> np.ndarray:
    """Inverse-volatility weighting: w_i proportional to 1/sigma_i."""
    N = cov.shape[0]
    if N == 0:
        return np.array([], dtype=np.float64)
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-20))
    w = 1.0 / vol
    w = np.clip(w, min_weight, np.inf)
    w /= w.sum()
    w = np.clip(w, min_weight, max_weight)
    w_sum = w.sum()
    if w_sum > 0:
        w /= w_sum
    return w


# ---------------------------------------------------------------------------
# PortfolioConstructor
# ---------------------------------------------------------------------------


@dataclass
class PortfolioConstructorConfig:
    """Configuration for PortfolioConstructor."""
    method: str = "risk_parity"
    rebalance_freq: str = "monthly"
    lookback_bars: int = 252
    shrinkage: str = "ledoit_wolf"
    max_weight: float = 0.40
    min_weight: float = 0.0
    vol_target: Optional[float] = None
    mvo_target_return: Optional[float] = None


class PortfolioConstructor:
    """Production portfolio construction inside the backtest loop.

    Handles covariance estimation, weight optimization, and rebalance scheduling.
    All operations use only past data (no lookahead).

    Parameters
    ----------
    method : str
        "risk_parity", "mvo", "inv_vol", or "equal".
    rebalance_freq : str
        "daily", "weekly", "monthly", "quarterly", or "every_N".
    lookback_bars : int
        Number of past return bars for covariance estimation.
    shrinkage : str
        "ledoit_wolf", "oas", or "sample".
    max_weight : float
        Maximum weight per asset.
    min_weight : float
        Minimum weight per asset.
    vol_target : float, optional
        If set, scale portfolio weights to target this annualized volatility.
    """

    def __init__(
        self,
        method: str = "risk_parity",
        rebalance_freq: str = "monthly",
        lookback_bars: int = 252,
        shrinkage: str = "ledoit_wolf",
        max_weight: float = 0.40,
        min_weight: float = 0.0,
        vol_target: Optional[float] = None,
        mvo_target_return: Optional[float] = None,
        bars_per_year: float = 252.0,
        regime_scaling: bool = False,
        min_trade_threshold: float = 0.01,
    ) -> None:
        self._method = method.lower()
        self._lookback = lookback_bars
        self._shrinkage = shrinkage.lower()
        self._max_weight = max_weight
        self._min_weight = min_weight
        self._vol_target = vol_target
        self._mvo_target_return = mvo_target_return
        self._bars_per_year = bars_per_year
        self._regime_scaling = regime_scaling
        self._min_trade_threshold = min_trade_threshold

        self._calendar = RebalanceCalendar(rebalance_freq)
        self._last_weights: Optional[np.ndarray] = None
        self._rebalance_count: int = 0
        self._weight_history: List[np.ndarray] = []

        valid_methods = ("risk_parity", "mvo", "inv_vol", "equal", "min_cvar")
        if self._method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")
        valid_shrinkage = ("ledoit_wolf", "oas", "sample")
        if self._shrinkage not in valid_shrinkage:
            raise ValueError(f"shrinkage must be one of {valid_shrinkage}, got '{shrinkage}'")

    def should_rebalance(self, bar_index: int, date: pd.Timestamp) -> bool:
        """Check if this bar triggers a rebalance."""
        return self._calendar.should_rebalance(bar_index, date)

    def compute_weights(
        self,
        returns: np.ndarray,
        bar_index: int,
        current_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute portfolio weights using only past data.

        Parameters
        ----------
        returns : np.ndarray
            (T, N) return matrix. Only rows up to bar_index are used (no lookahead).
        bar_index : int
            Current bar index. Used to select the lookback window.
        current_weights : np.ndarray, optional
            Current portfolio weights. If provided, tiny trades below
            min_trade_threshold are suppressed.

        Returns
        -------
        np.ndarray
            (N,) target weights summing to 1.0.
        """
        T, N = returns.shape

        if N == 0:
            return np.array([], dtype=np.float64)
        if N == 1:
            return np.array([1.0], dtype=np.float64)

        # Equal weight: no covariance needed
        if self._method == "equal":
            w = np.ones(N) / N
            self._record(w)
            return w

        # Select lookback window (only past data)
        start = max(0, bar_index - self._lookback)
        end = bar_index
        if end - start < max(N + 1, 20):
            # Not enough data for covariance estimation, use equal weight
            logger.debug(
                "Insufficient data for covariance (%d bars < %d minimum), using equal weights",
                end - start, max(N + 1, 20),
            )
            w = np.ones(N) / N
            self._record(w)
            return w

        window = returns[start:end]

        # Estimate covariance
        cov = self._estimate_covariance(window)

        # Optimize weights
        if self._method == "risk_parity":
            w = _risk_parity_weights(cov, self._max_weight, self._min_weight)
        elif self._method == "mvo":
            w = _mvo_weights(window, cov, self._max_weight, self._min_weight, self._mvo_target_return)
        elif self._method == "inv_vol":
            w = _inverse_vol_weights(cov, self._max_weight, self._min_weight)
        elif self._method == "min_cvar":
            w = _min_cvar_weights(window, cov, self._max_weight, self._min_weight)
        else:
            w = np.ones(N) / N

        # Vol targeting: scale weights so portfolio vol = target
        if self._vol_target is not None and self._vol_target > 0:
            port_var = float(w @ cov @ w)
            port_vol_annual = np.sqrt(port_var * self._bars_per_year)
            if port_vol_annual > 1e-10:
                scale = self._vol_target / port_vol_annual
                w *= scale
                # Re-clip after scaling
                w = np.clip(w, self._min_weight, self._max_weight)
                # Don't re-normalize to 1.0 after vol targeting (leverage is intentional)

        # Regime-adaptive scaling: reduce exposure when realized vol is high
        if self._regime_scaling and self._vol_target is not None:
            realized_vol_20 = np.sqrt(np.var(window[-min(20, len(window)):].mean(axis=1)) * self._bars_per_year)
            if realized_vol_20 > 0 and realized_vol_20 > self._vol_target * 1.5:
                # Scale down proportionally when vol exceeds 1.5x target
                regime_scale = self._vol_target / realized_vol_20
                regime_scale = max(0.3, min(1.0, regime_scale))  # Floor at 30% exposure
                w *= regime_scale
                logger.info("Regime scaling applied: vol=%.3f, target=%.3f, scale=%.3f",
                            realized_vol_20, self._vol_target, regime_scale)

        # Transaction cost aware: skip tiny trades
        if current_weights is not None and self._min_trade_threshold > 0:
            cw = np.asarray(current_weights, dtype=np.float64)
            if len(cw) == len(w):
                delta = np.abs(w - cw)
                # Keep current weight where trade is below threshold
                mask = delta < self._min_trade_threshold
                w[mask] = cw[mask]
                # Re-normalize if needed (only for non-vol-targeted)
                if self._vol_target is None:
                    w_sum = w.sum()
                    if w_sum > 0:
                        w /= w_sum

        self._record(w)
        return w

    def _estimate_covariance(self, returns: np.ndarray) -> np.ndarray:
        """Estimate covariance matrix using configured shrinkage method."""
        if self._shrinkage == "ledoit_wolf":
            return ledoit_wolf_shrinkage(returns)
        elif self._shrinkage == "oas":
            return oracle_approximating_shrinkage(returns)
        else:
            return sample_covariance(returns)

    def _record(self, w: np.ndarray) -> None:
        self._last_weights = w.copy()
        self._weight_history.append(w.copy())
        self._rebalance_count += 1

    @property
    def last_weights(self) -> Optional[np.ndarray]:
        return self._last_weights

    @property
    def rebalance_count(self) -> int:
        return self._rebalance_count

    @property
    def weight_history(self) -> List[np.ndarray]:
        return self._weight_history

    def summary(self) -> dict:
        """Summary statistics for monitoring."""
        if self._last_weights is None:
            return {"method": self._method, "rebalance_count": 0}
        w = self._last_weights
        return {
            "method": self._method,
            "shrinkage": self._shrinkage,
            "rebalance_count": self._rebalance_count,
            "n_assets": len(w),
            "max_weight": float(w.max()),
            "min_weight": float(w.min()),
            "herfindahl": float((w ** 2).sum()),
            "effective_n": float(1.0 / max((w ** 2).sum(), 1e-20)),
        }

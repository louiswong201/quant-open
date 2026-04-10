"""Portfolio-level risk metrics: VaR, CVaR, marginal risk, risk decomposition.

Provides the analytical tools needed for portfolio construction and risk monitoring
at the aggregate level, not just per-trade checks.

Implements:
  1. Historical VaR / CVaR
  2. Parametric (Gaussian) VaR / CVaR
  3. Cornish-Fisher VaR (adjusts for skew/kurtosis)
  4. Marginal VaR (per-asset contribution)
  5. Component VaR (Euler decomposition)
  6. Portfolio risk summary

References:
  - Jorion (2006): "Value at Risk"
  - McNeil, Frey & Embrechts (2015): "Quantitative Risk Management"
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PortfolioRiskReport:
    """Comprehensive portfolio risk report."""
    # VaR / CVaR
    historical_var: float          # Historical VaR (positive = loss)
    historical_cvar: float         # Historical CVaR / Expected Shortfall
    parametric_var: float          # Gaussian VaR
    cornish_fisher_var: float      # Skew/kurtosis adjusted VaR
    confidence: float              # e.g. 0.99

    # Portfolio stats
    portfolio_vol: float           # Annualized portfolio volatility
    portfolio_sharpe: float        # Portfolio Sharpe ratio
    max_drawdown: float            # Maximum drawdown

    # Risk decomposition
    component_var: Dict[str, float]   # Per-asset Euler VaR contribution
    marginal_var: Dict[str, float]    # Per-asset marginal VaR
    risk_concentration: float         # HHI of component VaR (1/n = diversified)

    # Correlation
    avg_correlation: float         # Average pairwise correlation
    max_correlation: float         # Maximum pairwise correlation
    effective_n: float             # Effective number of independent bets

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "PORTFOLIO RISK REPORT",
            "=" * 60,
            f"  Historical VaR({self.confidence:.0%}):  {self.historical_var:.2%}",
            f"  Historical CVaR:          {self.historical_cvar:.2%}",
            f"  Parametric VaR:           {self.parametric_var:.2%}",
            f"  Cornish-Fisher VaR:       {self.cornish_fisher_var:.2%}",
            f"  Portfolio volatility:     {self.portfolio_vol:.2%}",
            f"  Sharpe ratio:             {self.portfolio_sharpe:.2f}",
            f"  Max drawdown:             {self.max_drawdown:.2%}",
            f"  Avg correlation:          {self.avg_correlation:.2f}",
            f"  Effective N:              {self.effective_n:.1f}",
            f"  Risk concentration (HHI): {self.risk_concentration:.2f}",
            "",
            "  Component VaR (top 5):",
        ]
        sorted_cv = sorted(self.component_var.items(), key=lambda x: abs(x[1]), reverse=True)
        for name, cv in sorted_cv[:5]:
            lines.append(f"    {name:>12s}: {cv:.2%}")
        return "\n".join(lines)


def historical_var(
    returns: np.ndarray,
    confidence: float = 0.99,
) -> Tuple[float, float]:
    """Historical VaR and CVaR (Expected Shortfall).

    Args:
        returns: (n_periods,) or (n_periods, n_assets) portfolio returns.
            If 2D, assumes equal-weighted portfolio.
        confidence: Confidence level (e.g. 0.99 for 99% VaR).

    Returns:
        (var, cvar) as positive numbers representing loss.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim == 2:
        port_ret = np.mean(returns, axis=1)
    else:
        port_ret = returns
    valid = port_ret[np.isfinite(port_ret)]
    if len(valid) < 20:
        return 0.0, 0.0

    cutoff = np.percentile(valid, (1.0 - confidence) * 100.0)
    var = -float(cutoff)
    tail = valid[valid <= cutoff]
    cvar = -float(np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


def parametric_var(
    returns: np.ndarray,
    confidence: float = 0.99,
    ann_factor: float = 1.0,
) -> float:
    """Gaussian parametric VaR."""
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]
    if len(valid) < 10:
        return 0.0
    mu = float(np.mean(valid))
    sigma = float(np.std(valid, ddof=1))
    z = float(stats.norm.ppf(1.0 - confidence))
    return float(-(mu + z * sigma) * math.sqrt(ann_factor))


def cornish_fisher_var(
    returns: np.ndarray,
    confidence: float = 0.99,
) -> float:
    """Cornish-Fisher VaR: adjusts the Gaussian quantile for skewness and kurtosis.

    This is critical for crypto where returns have fat tails (kurtosis >> 3).
    """
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]
    if len(valid) < 20:
        return 0.0

    mu = float(np.mean(valid))
    sigma = float(np.std(valid, ddof=1))
    if sigma < 1e-14:
        return 0.0

    S = float(stats.skew(valid, bias=False))
    K = float(stats.kurtosis(valid, bias=False))  # excess kurtosis
    z = float(stats.norm.ppf(1.0 - confidence))

    # Cornish-Fisher expansion
    z_cf = (
        z
        + (z**2 - 1) * S / 6.0
        + (z**3 - 3 * z) * K / 24.0
        - (2 * z**3 - 5 * z) * S**2 / 36.0
    )

    return float(-(mu + z_cf * sigma))


def component_var(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.99,
    asset_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Euler decomposition of portfolio VaR into per-asset contributions.

    The sum of component VaRs equals the total portfolio VaR.
    This is the correct way to attribute risk to individual positions.

    Args:
        weights: (n_assets,) portfolio weight vector.
        cov_matrix: (n_assets, n_assets) return covariance matrix.
        confidence: VaR confidence level.
        asset_names: Optional names for each asset.

    Returns:
        Dict mapping asset name to its VaR contribution.
    """
    w = np.asarray(weights, dtype=np.float64)
    C = np.asarray(cov_matrix, dtype=np.float64)
    n = len(w)

    if asset_names is None:
        asset_names = [f"asset_{i}" for i in range(n)]

    port_var = float(w @ C @ w)
    if port_var < 1e-14:
        return {name: 0.0 for name in asset_names}

    port_vol = math.sqrt(port_var)
    z = abs(float(stats.norm.ppf(1.0 - confidence)))

    # Marginal VaR = z * (Cov @ w) / port_vol
    marginal = z * (C @ w) / port_vol

    # Component VaR = w_i * marginal_i
    comp = w * marginal

    return {name: float(cv) for name, cv in zip(asset_names, comp)}


def marginal_var(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.99,
    asset_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Marginal VaR: sensitivity of portfolio VaR to each asset weight."""
    w = np.asarray(weights, dtype=np.float64)
    C = np.asarray(cov_matrix, dtype=np.float64)
    n = len(w)

    if asset_names is None:
        asset_names = [f"asset_{i}" for i in range(n)]

    port_var = float(w @ C @ w)
    if port_var < 1e-14:
        return {name: 0.0 for name in asset_names}

    port_vol = math.sqrt(port_var)
    z = abs(float(stats.norm.ppf(1.0 - confidence)))
    mvar = z * (C @ w) / port_vol

    return {name: float(mv) for name, mv in zip(asset_names, mvar)}


def portfolio_risk_report(
    returns: np.ndarray,
    weights: Optional[np.ndarray] = None,
    asset_names: Optional[List[str]] = None,
    confidence: float = 0.99,
    ann_factor: float = 365.0,
) -> PortfolioRiskReport:
    """Comprehensive portfolio risk report.

    Args:
        returns: (n_periods, n_assets) matrix of asset returns.
        weights: (n_assets,) portfolio weights. Default: equal weight.
        asset_names: Asset names. Default: asset_0, asset_1, ...
        confidence: VaR confidence level.
        ann_factor: Annualization factor (365 for crypto daily).

    Returns:
        PortfolioRiskReport with all risk metrics.
    """
    R = np.asarray(returns, dtype=np.float64)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    n_periods, n_assets = R.shape

    if weights is None:
        w = np.ones(n_assets) / n_assets
    else:
        w = np.asarray(weights, dtype=np.float64)

    if asset_names is None:
        asset_names = [f"asset_{i}" for i in range(n_assets)]

    # Portfolio returns (filter non-finite rows first, clamp extreme values)
    finite_mask = np.all(np.isfinite(R), axis=1)
    R = R[finite_mask]
    # Clamp extreme returns to prevent overflow in matmul
    R = np.clip(R, -10.0, 10.0)  # ±1000% single-bar return = reasonable max
    n_periods = len(R)
    if n_periods == 0:
        # Return empty report with zeros (match PortfolioRiskReport dataclass fields)
        names = asset_names if asset_names else [f"asset_{i}" for i in range(n_assets)]
        return PortfolioRiskReport(
            historical_var=0.0, historical_cvar=0.0,
            parametric_var=0.0, cornish_fisher_var=0.0,
            confidence=confidence,
            portfolio_vol=0.0, portfolio_sharpe=0.0, max_drawdown=0.0,
            component_var={n: 0.0 for n in names},
            marginal_var={n: 0.0 for n in names},
            risk_concentration=0.0,
            avg_correlation=0.0, max_correlation=0.0, effective_n=float(n_assets),
        )
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        port_ret = R @ w
    port_ret = np.where(np.isfinite(port_ret), port_ret, 0.0)

    # VaR / CVaR
    h_var, h_cvar = historical_var(port_ret, confidence)
    p_var = parametric_var(port_ret, confidence)
    cf_var = cornish_fisher_var(port_ret, confidence)

    # Portfolio vol and Sharpe
    port_vol = float(np.std(port_ret, ddof=1) * math.sqrt(ann_factor))
    port_mu = float(np.mean(port_ret) * ann_factor)
    port_sharpe = port_mu / port_vol if port_vol > 1e-14 else 0.0

    # Max drawdown
    cum = np.cumprod(1.0 + port_ret)
    peak = np.maximum.accumulate(cum)
    dd = (peak - cum) / np.where(peak > 0, peak, 1.0)
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    # Covariance and decomposition
    # Remove NaN rows
    valid_mask = np.all(np.isfinite(R), axis=1)
    R_clean = R[valid_mask]
    if len(R_clean) >= 20 and n_assets > 1:
        cov = np.cov(R_clean, rowvar=False)  # uses ddof=1
        comp = component_var(w, cov, confidence, asset_names)
        mvar = marginal_var(w, cov, confidence, asset_names)

        # Correlation analysis
        corr = np.corrcoef(R_clean, rowvar=False)
        corr_offdiag = corr.copy()
        np.fill_diagonal(corr_offdiag, np.nan)
        avg_corr = float(np.nanmean(corr_offdiag))
        max_corr = float(np.nanmax(np.abs(corr_offdiag)))

        # Effective N (Markowitz & Blay, 2013)
        eig_vals = np.linalg.eigvalsh(corr)
        eig_vals = np.maximum(eig_vals, 1e-10)
        eff_n = float(np.sum(eig_vals) ** 2 / np.sum(eig_vals**2))

        # Risk concentration (HHI of component VaR)
        cv_abs = np.array([abs(v) for v in comp.values()])
        cv_total = cv_abs.sum()
        if cv_total > 1e-14:
            cv_shares = cv_abs / cv_total
            hhi = float(np.sum(cv_shares**2))
        else:
            hhi = 1.0
    else:
        comp = {name: 0.0 for name in asset_names}
        mvar = {name: 0.0 for name in asset_names}
        avg_corr = 0.0
        max_corr = 0.0
        eff_n = float(n_assets)
        hhi = 1.0 / max(n_assets, 1)

    return PortfolioRiskReport(
        historical_var=h_var,
        historical_cvar=h_cvar,
        parametric_var=p_var,
        cornish_fisher_var=cf_var,
        confidence=confidence,
        portfolio_vol=port_vol,
        portfolio_sharpe=port_sharpe,
        max_drawdown=max_dd,
        component_var=comp,
        marginal_var=mvar,
        risk_concentration=hhi,
        avg_correlation=avg_corr,
        max_correlation=max_corr,
        effective_n=eff_n,
    )


# ──────────────── Exponentially-Weighted VaR ────────────────

def ewm_historical_var(
    returns: np.ndarray,
    confidence: float = 0.99,
    halflife: int = 60,
) -> Tuple[float, float]:
    """Exponentially-weighted Historical VaR and CVaR.

    Recent observations receive higher weight, capturing regime changes
    in crypto volatility faster than equally-weighted VaR.

    Uses RiskMetrics-style exponential weights: w_i = (1-λ) * λ^(n-1-i)
    where λ = exp(-ln(2) / halflife).

    Args:
        returns: Portfolio return series.
        confidence: Confidence level (0.99 = 99%).
        halflife: Decay half-life in bars (60 = ~2 months for daily).

    Returns:
        (var, cvar) as positive loss numbers.
    """
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]
    n = len(valid)
    if n < 20:
        return 0.0, 0.0

    lam = np.exp(-np.log(2.0) / max(halflife, 1))
    weights = (1.0 - lam) * lam ** np.arange(n - 1, -1, -1)
    weights /= weights.sum()

    # Weighted quantile via sorted cumulative weights
    sorted_idx = np.argsort(valid)
    sorted_ret = valid[sorted_idx]
    sorted_w = weights[sorted_idx]
    cum_w = np.cumsum(sorted_w)

    alpha = 1.0 - confidence
    cutoff_idx = np.searchsorted(cum_w, alpha)
    cutoff_idx = min(cutoff_idx, n - 1)
    var = -float(sorted_ret[cutoff_idx])

    # CVaR: weighted average of tail returns
    tail_mask = np.arange(n) <= cutoff_idx
    tail_w = sorted_w[tail_mask]
    tail_r = sorted_ret[tail_mask]
    if tail_w.sum() > 1e-14:
        cvar = -float(np.average(tail_r, weights=tail_w))
    else:
        cvar = var

    return var, cvar


# ──────────────── Stress Test Framework ────────────────

@dataclass
class StressScenario:
    """Definition of a stress test scenario."""
    name: str
    shocks: Dict[str, float]  # asset_name → return shock (e.g., {"BTC": -0.30})
    correlation_override: Optional[float] = None  # Override all pairwise corr to this

    def __repr__(self) -> str:
        shocks_str = ", ".join(f"{k}: {v:+.0%}" for k, v in self.shocks.items())
        return f"StressScenario({self.name}: {shocks_str})"


@dataclass
class StressTestResult:
    """Result of applying a stress scenario to a portfolio."""
    scenario: str
    portfolio_pnl_pct: float
    new_leverage: float
    liquidation_risk: bool
    per_asset_pnl: Dict[str, float]
    surviving: bool  # NAV > 0 after stress

    def __repr__(self) -> str:
        status = "SURVIVE" if self.surviving else "WIPEOUT"
        return (f"StressTest({self.scenario}): PnL={self.portfolio_pnl_pct:+.1%}, "
                f"Leverage={self.new_leverage:.2f}x, {status}")


# Pre-built crypto stress scenarios
CRYPTO_STRESS_SCENARIOS = [
    StressScenario("BTC Flash Crash -30%", {"BTC": -0.30, "ETH": -0.35, "default": -0.40}),
    StressScenario("BTC Rally +40%", {"BTC": 0.40, "ETH": 0.50, "default": 0.30}),
    StressScenario("Stablecoin Depeg", {"USDT": -0.10, "USDC": -0.05, "default": -0.15}),
    StressScenario("Exchange Hack (50% haircut)", {"default": -0.50}),
    StressScenario("Fed Rate Shock (-20% across)", {"default": -0.20}),
    StressScenario("Correlation Spike (all → 1.0)", {"default": -0.15}, correlation_override=1.0),
    StressScenario("Liquidity Drought (-10% + 5x spread)", {"default": -0.10}),
]


def run_stress_test(
    positions: Dict[str, float],
    current_prices: Dict[str, float],
    nav: float,
    scenarios: Optional[List[StressScenario]] = None,
    leverage: float = 1.0,
    liquidation_threshold: float = 0.80,
) -> List[StressTestResult]:
    """Run portfolio through stress scenarios.

    For each scenario, applies return shocks to current positions and
    computes resulting PnL, new leverage, and liquidation risk.

    Args:
        positions: {symbol: quantity} current holdings.
        current_prices: {symbol: price} current market prices.
        nav: Current net asset value.
        scenarios: List of stress scenarios. Defaults to CRYPTO_STRESS_SCENARIOS.
        leverage: Current portfolio leverage.
        liquidation_threshold: Margin ratio below which liquidation occurs.

    Returns:
        List of StressTestResult for each scenario.
    """
    if scenarios is None:
        scenarios = CRYPTO_STRESS_SCENARIOS

    results = []
    for scenario in scenarios:
        per_asset_pnl: Dict[str, float] = {}
        total_pnl = 0.0

        for sym, qty in positions.items():
            if abs(qty) < 1e-12:
                continue
            price = current_prices.get(sym, 0.0)
            if price <= 0:
                continue

            # Look up shock: specific asset → "default" fallback
            shock = scenario.shocks.get(sym, scenario.shocks.get("default", 0.0))
            asset_pnl = qty * price * shock
            per_asset_pnl[sym] = asset_pnl
            total_pnl += asset_pnl

        pnl_pct = total_pnl / nav if nav > 0 else 0.0
        new_nav = nav + total_pnl
        surviving = new_nav > 0

        # Compute stressed leverage
        gross_after = sum(
            abs(qty * current_prices.get(sym, 0) * (1 + scenario.shocks.get(sym, scenario.shocks.get("default", 0.0))))
            for sym, qty in positions.items()
            if abs(qty) > 1e-12 and current_prices.get(sym, 0) > 0
        )
        new_leverage = gross_after / new_nav if new_nav > 0 else float('inf')

        # Liquidation risk
        margin_ratio = new_nav / gross_after if gross_after > 0 else 999.0
        liq_risk = margin_ratio < liquidation_threshold if surviving else True

        results.append(StressTestResult(
            scenario=scenario.name,
            portfolio_pnl_pct=pnl_pct,
            new_leverage=new_leverage,
            liquidation_risk=liq_risk,
            per_asset_pnl=per_asset_pnl,
            surviving=surviving,
        ))

    return results


# ──────────────── VaR Backtesting ────────────────


def backtest_var(
    returns: np.ndarray,
    var_predictions: np.ndarray,
    confidence: float = 0.99,
) -> dict:
    """Backtest VaR model accuracy using Kupiec and Christoffersen tests.

    Parameters
    ----------
    returns : np.ndarray
        Actual portfolio returns (T,).
    var_predictions : np.ndarray
        Predicted VaR values (positive = loss magnitude) (T,).
    confidence : float
        VaR confidence level (e.g., 0.99 for 99% VaR).

    Returns
    -------
    dict with: breach_count, breach_rate, expected_rate, kupiec_p,
               christoffersen_p, model_adequate
    """
    from scipy.stats import chi2

    returns = np.asarray(returns, dtype=np.float64)
    var_pred = np.asarray(var_predictions, dtype=np.float64)

    T = len(returns)
    if T < 30:
        return {"error": "Too few observations", "model_adequate": False}

    # Breach indicator: 1 if loss exceeds VaR
    breaches = (returns < -var_pred).astype(np.int64)
    n_breaches = int(breaches.sum())
    breach_rate = n_breaches / T
    expected_rate = 1.0 - confidence

    # === Kupiec POF Test (unconditional coverage) ===
    # H0: true breach rate = expected_rate
    p0 = expected_rate
    p1 = breach_rate if breach_rate > 0 else 1e-10
    p1 = min(p1, 1 - 1e-10)

    if n_breaches == 0 or n_breaches == T:
        kupiec_stat = 0.0
    else:
        lr_num = (p1 ** n_breaches) * ((1 - p1) ** (T - n_breaches))
        lr_den = (p0 ** n_breaches) * ((1 - p0) ** (T - n_breaches))
        kupiec_stat = -2.0 * np.log(max(lr_den / max(lr_num, 1e-300), 1e-300))

    kupiec_p = 1.0 - chi2.cdf(max(kupiec_stat, 0), df=1)

    # === Christoffersen Independence Test ===
    # Tests whether breaches cluster (bad: correlated VaR failures)
    n00, n01, n10, n11 = 0, 0, 0, 0
    for t in range(1, T):
        prev, curr = breaches[t - 1], breaches[t]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    # Independence LR statistic
    if (n00 + n01) > 0 and (n10 + n11) > 0 and (n01 + n11) > 0:
        pi_hat = (n01 + n11) / (T - 1)
        pi_01 = n01 / max(n00 + n01, 1)
        pi_11 = n11 / max(n10 + n11, 1)

        pi_hat = np.clip(pi_hat, 1e-10, 1 - 1e-10)
        pi_01 = np.clip(pi_01, 1e-10, 1 - 1e-10)
        pi_11 = np.clip(pi_11, 1e-10, 1 - 1e-10)

        lr_ind_num = ((1 - pi_hat) ** (n00 + n10)) * (pi_hat ** (n01 + n11))
        lr_ind_den = ((1 - pi_01) ** n00) * (pi_01 ** n01) * ((1 - pi_11) ** n10) * (pi_11 ** n11)

        ind_stat = -2.0 * np.log(max(lr_ind_num / max(lr_ind_den, 1e-300), 1e-300))
    else:
        ind_stat = 0.0

    chris_p = 1.0 - chi2.cdf(max(ind_stat, 0), df=1)

    # Model adequate if both tests pass at 5% significance
    model_adequate = kupiec_p > 0.05 and chris_p > 0.05

    return {
        "n_observations": T,
        "n_breaches": n_breaches,
        "breach_rate": round(breach_rate, 6),
        "expected_rate": round(expected_rate, 6),
        "kupiec_statistic": round(float(kupiec_stat), 4),
        "kupiec_p_value": round(float(kupiec_p), 4),
        "christoffersen_statistic": round(float(ind_stat), 4),
        "christoffersen_p_value": round(float(chris_p), 4),
        "model_adequate": model_adequate,
    }

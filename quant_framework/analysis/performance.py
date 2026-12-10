"""
Production-grade performance analysis — the SINGLE source of truth for all
backtest and live-trading metrics.

All metrics that were previously scattered across examples/ scripts
(deflated_sharpe, max_drawdown, sharpe_ratio, calc_risk_metrics, etc.) are
now consolidated here. External code should import from this module instead
of reimplementing.

Vectorized numpy throughout — no Python for-loops in the hot path.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Core metric functions (stateless, importable individually)
# -----------------------------------------------------------------------

def total_return(equity: np.ndarray) -> float:
    if len(equity) < 2 or equity[0] == 0:
        return 0.0
    return (equity[-1] / equity[0]) - 1.0


def annual_return(equity: np.ndarray, periods_per_year: float = 252.0) -> float:
    n = len(equity)
    if n < 2 or equity[0] <= 0:
        return 0.0
    years = (n - 1) / periods_per_year
    if years <= 0:
        return 0.0
    tr = equity[-1] / equity[0]
    if tr <= 0:
        return -1.0
    return tr ** (1.0 / years) - 1.0


def annual_volatility(
    daily_returns: np.ndarray,
    periods_per_year: float = 252.0,
) -> float:
    if len(daily_returns) < 2:
        return 0.0
    return float(np.std(daily_returns, ddof=1)) * math.sqrt(periods_per_year)


def sharpe_ratio(
    daily_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: float = 252.0,
) -> float:
    vol = annual_volatility(daily_returns, periods_per_year)
    if vol < 1e-12:
        return 0.0
    ann_ret = float(np.mean(daily_returns)) * periods_per_year
    return (ann_ret - risk_free_rate) / vol


def sortino_ratio(
    daily_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: float = 252.0,
    mar: Optional[float] = None,
) -> float:
    """Sortino ratio: penalises only downside volatility.

    Sortino & Price (1994): annualised mean excess return over the minimum
    acceptable return ``mar`` (annual; defaults to ``risk_free_rate``)
    divided by the annualised downside deviation
    ``sqrt(mean(min(r - mar / periods_per_year, 0) ** 2))`` taken over all
    periods. Returns 0.0 when there is no shortfall.
    """
    rets = np.asarray(daily_returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    if len(rets) < 2:
        return 0.0
    target = (risk_free_rate if mar is None else mar) / periods_per_year
    shortfall = np.minimum(rets - target, 0.0)
    down_dev = math.sqrt(float(np.mean(shortfall ** 2)) * periods_per_year)
    if down_dev < 1e-12:
        return 0.0
    return (float(np.mean(rets)) - target) * periods_per_year / down_dev


def max_drawdown(equity: np.ndarray) -> Tuple[float, int, int, int]:
    """Returns (max_dd, peak_idx, trough_idx, recovery_idx).

    max_dd is negative (e.g. -0.25 = -25% drawdown).
    """
    if len(equity) < 2:
        return 0.0, 0, 0, 0
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / np.where(running_max > 0, running_max, 1.0)
    trough_idx = int(np.argmin(dd))
    peak_idx = int(np.argmax(equity[:trough_idx + 1])) if trough_idx > 0 else 0
    max_dd_val = float(dd[trough_idx])

    recovery_idx = len(equity) - 1
    for k in range(trough_idx + 1, len(equity)):
        if equity[k] >= equity[peak_idx]:
            recovery_idx = k
            break

    return max_dd_val, peak_idx, trough_idx, recovery_idx


def max_drawdown_duration(equity: np.ndarray) -> int:
    """Longest underwater period (bars)."""
    if len(equity) < 2:
        return 0
    running_max = np.maximum.accumulate(equity)
    underwater = running_max > equity
    longest = 0
    current = 0
    for uw in underwater:
        if uw:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def calmar_ratio(equity: np.ndarray, periods_per_year: float = 252.0) -> float:
    ann_ret = annual_return(equity, periods_per_year)
    dd, *_ = max_drawdown(equity)
    if abs(dd) < 1e-12:
        return 0.0
    return ann_ret / abs(dd)


def omega_ratio(
    daily_returns: np.ndarray,
    threshold: float = 0.0,
) -> float:
    """Omega ratio: probability-weighted gains / losses relative to threshold."""
    excess = daily_returns - threshold
    gains = float(np.sum(excess[excess > 0]))
    losses = float(np.abs(np.sum(excess[excess < 0])))
    if losses < 1e-12:
        return 0.0
    return gains / losses


def _cornish_fisher_valid(skew: float, excess_kurt: float, z: float) -> bool:
    """True when the Cornish-Fisher quantile is increasing on [-|z|, |z|].

    The expansion's derivative in z is ``a z^2 + (S/3) z + c`` (Maillard
    2012, "A User's Guide to the Cornish Fisher Expansion"). Where it turns
    negative, quantiles are out of order and the "VaR" can even be a gain;
    for symmetric returns this happens around the median as soon as the
    excess kurtosis exceeds 8.
    """
    a = excess_kurt / 8.0 - skew ** 2 / 6.0
    b = skew / 3.0
    c = 1.0 - excess_kurt / 8.0 + 5.0 * skew ** 2 / 36.0
    lim = abs(z)
    points = [-lim, lim]
    if a != 0.0 and abs(b / (2.0 * a)) <= lim:
        points.append(-b / (2.0 * a))
    return all(a * u * u + b * u + c > 0.0 for u in points)


def value_at_risk(
    daily_returns: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """Cornish-Fisher VaR — adjusts for skewness and kurtosis (fat tails).

    Falls back to the historical percentile if there is too little data for
    moments, or when the sample skewness/kurtosis make the expansion
    non-monotone up to the requested quantile (see
    :func:`_cornish_fisher_valid`), as is common for fat-tailed strategy
    returns: there it can understate the loss or even return a gain.
    """
    rets = daily_returns[np.isfinite(daily_returns)]
    if len(rets) < 30:
        if len(rets) < 5:
            return 0.0
        return float(np.percentile(rets, (1.0 - confidence) * 100.0))
    from scipy.stats import norm
    z = float(norm.ppf(1.0 - confidence))
    mu = float(np.mean(rets))
    sigma = float(np.std(rets, ddof=1))
    skew = float(np.mean(((rets - mu) / sigma) ** 3)) if sigma > 1e-14 else 0.0
    excess_kurt = float(np.mean(((rets - mu) / sigma) ** 4) - 3.0) if sigma > 1e-14 else 0.0
    if not _cornish_fisher_valid(skew, excess_kurt, z):
        return float(np.percentile(rets, (1.0 - confidence) * 100.0))
    # Cornish-Fisher expansion
    z2 = z * z
    z3 = z2 * z
    z_cf = z + (z2 - 1) * skew / 6 + (z3 - 3 * z) * excess_kurt / 24 - (2 * z3 - 5 * z) * skew * skew / 36
    var = mu + z_cf * sigma
    return float(var)


def conditional_var(
    daily_returns: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """CVaR (Expected Shortfall) with Cornish-Fisher adjustment.

    Uses :func:`value_at_risk` as the threshold (Cornish-Fisher where valid,
    historical otherwise), then averages the returns at or beyond it.
    """
    var = value_at_risk(daily_returns, confidence)
    rets = daily_returns[np.isfinite(daily_returns)]
    tail = rets[rets <= var]
    if len(tail) == 0:
        return var
    return float(np.mean(tail))


EULER_MASCHERONI = 0.5772156649015329


def expected_max_sharpe(n_trials: float, sr_variance: float) -> float:
    """Expected maximum Sharpe ratio among ``n_trials`` unskilled trials.

    Bailey & Lopez de Prado (2014), eq. (2): the trials' Sharpe estimates
    scatter around zero with cross-trial variance ``sr_variance``; the result
    is in the same units as ``sqrt(sr_variance)``.
    """
    if n_trials <= 1 or not sr_variance > 0:
        return 0.0
    z = ((1.0 - EULER_MASCHERONI) * sp_stats.norm.ppf(1.0 - 1.0 / n_trials)
         + EULER_MASCHERONI * sp_stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return math.sqrt(sr_variance) * max(float(z), 0.0)


def probabilistic_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    benchmark_sharpe: float = 0.0,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sharpe``.

    Bailey & Lopez de Prado (2012). ``sharpe`` and ``benchmark_sharpe`` are
    per-period (not annualised) and estimated from ``n_obs`` returns;
    ``kurtosis`` is raw (3 for a normal distribution).
    """
    if n_obs < 2 or not math.isfinite(sharpe):
        return 0.0
    var = 1.0 - skewness * sharpe + (kurtosis - 1.0) / 4.0 * sharpe ** 2
    z = (sharpe - benchmark_sharpe) * math.sqrt(n_obs - 1.0) / math.sqrt(max(var, 1e-12))
    return float(sp_stats.norm.cdf(z))


def deflated_sharpe_probability(
    sharpe: float,
    n_obs: int,
    n_trials: float = 1,
    sr_variance: Optional[float] = None,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: float = 1.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) — higher is better.

    Probability that the true Sharpe exceeds the expected maximum Sharpe of
    ``n_trials`` unskilled trials, i.e. PSR against that benchmark;
    ``n_trials=1`` gives PSR against zero.

    ``sharpe`` and ``sr_variance`` (variance of the Sharpe estimates across the
    trials) share the units set by ``periods_per_year``: 1 for per-period
    values, e.g. 252 for Sharpes annualised from daily returns. Without
    ``sr_variance`` the trials are taken as unskilled, independent and of the
    same length, whose per-period Sharpes vary by ``1 / (n_obs - 1)``.
    ``kurtosis`` is raw (3 for a normal distribution).
    """
    if n_obs < 2:
        return 0.0
    if sr_variance is None:
        var_per_period = 1.0 / (n_obs - 1.0)
    else:
        var_per_period = sr_variance / periods_per_year
    benchmark = expected_max_sharpe(n_trials, var_per_period)
    return probabilistic_sharpe_ratio(
        sharpe / math.sqrt(periods_per_year), n_obs, benchmark, skewness, kurtosis,
    )


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis_excess: float = 0.0,
    *,
    sr_variance: Optional[float] = None,
    periods_per_year: float = 1.0,
) -> float:
    """Deflated Sharpe Ratio p-value, ``1 - deflated_sharpe_probability``.

    Tests H0: the true Sharpe is no better than the expected maximum Sharpe of
    ``n_trials`` unskilled trials. Lower = more significant. ``observed_sharpe``
    is per-period unless ``periods_per_year`` gives its annualisation factor.
    """
    return 1.0 - deflated_sharpe_probability(
        observed_sharpe, n_obs, n_trials, sr_variance,
        skewness, kurtosis_excess + 3.0, periods_per_year,
    )


def kelly_fraction(daily_returns: np.ndarray, half_kelly: bool = True) -> float:
    """Kelly criterion optimal fraction (or half-Kelly for conservative sizing).

    f* = mu / sigma^2  (continuous Kelly for Gaussian returns)

    Half-Kelly (default) is the institutional standard because:
    - Full Kelly has ~0.5 probability of 50% drawdown
    - Half Kelly has ~0.5 probability of 25% drawdown
    - Half Kelly captures ~75% of full Kelly's growth rate

    Args:
        daily_returns: Array of daily/bar returns.
        half_kelly: If True, returns f*/2 (default: True).

    Returns:
        Optimal capital fraction to bet. Clamped to [-2, 2] for sanity.
        Negative = strategy should be shorted.
    """
    if len(daily_returns) < 20:
        return 0.0
    mu = float(np.mean(daily_returns))
    var = float(np.var(daily_returns, ddof=1))
    if var < 1e-14:
        return 0.0
    f_star = mu / var
    if half_kelly:
        f_star *= 0.5
    return float(np.clip(f_star, -2.0, 2.0))


def information_ratio(
    daily_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    periods_per_year: float = 252.0,
) -> float:
    """Information Ratio: alpha / tracking error vs benchmark.

    IR = (mean(r - b) * ann_factor) / (std(r - b, ddof=1) * sqrt(ann_factor))

    Args:
        daily_returns: Strategy returns.
        benchmark_returns: Benchmark returns (same length).
        periods_per_year: Annualization factor.

    Returns:
        Information ratio. 0.0 if insufficient data.
    """
    if len(daily_returns) < 20 or len(benchmark_returns) < 20:
        return 0.0
    min_len = min(len(daily_returns), len(benchmark_returns))
    active = daily_returns[-min_len:] - benchmark_returns[-min_len:]
    te = float(np.std(active, ddof=1)) * math.sqrt(periods_per_year)
    if te < 1e-12:
        return 0.0
    alpha = float(np.mean(active)) * periods_per_year
    return alpha / te


def profit_factor(daily_returns: np.ndarray) -> float:
    gains = float(np.sum(daily_returns[daily_returns > 0]))
    losses = float(np.abs(np.sum(daily_returns[daily_returns < 0])))
    if losses < 1e-12:
        return 0.0
    return gains / losses


def win_rate(daily_returns: np.ndarray) -> float:
    if len(daily_returns) == 0:
        return 0.0
    return float(np.sum(daily_returns > 0)) / len(daily_returns)


def tail_ratio(daily_returns: np.ndarray, quantile: float = 0.05) -> float:
    """Right tail / left tail ratio at given quantile."""
    if len(daily_returns) < 20:
        return 0.0
    right = float(np.percentile(daily_returns, 100 * (1 - quantile)))
    left = abs(float(np.percentile(daily_returns, 100 * quantile)))
    if left < 1e-12:
        return 0.0
    return right / left


# -----------------------------------------------------------------------
# Trade-level analysis
# -----------------------------------------------------------------------

def analyze_trades(trades_df: pd.DataFrame) -> Dict[str, Any]:
    """Pair buy/sell trades and compute round-trip statistics."""
    if trades_df.empty or "action" not in trades_df.columns:
        return _empty_trade_stats()

    buys = trades_df[trades_df["action"] == "buy"].reset_index(drop=True)
    sells = trades_df[trades_df["action"] == "sell"].reset_index(drop=True)
    n_pairs = min(len(buys), len(sells))
    if n_pairs == 0:
        return _empty_trade_stats()

    pnl = np.empty(n_pairs, dtype=np.float64)
    for i in range(n_pairs):
        bp = float(buys.iloc[i]["price"])
        sp_val = float(sells.iloc[i]["price"])
        sh = float(min(buys.iloc[i]["shares"], sells.iloc[i]["shares"]))
        pnl[i] = (sp_val - bp) * sh

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    total_profit = float(np.sum(wins)) if len(wins) else 0.0
    total_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0

    return {
        "total_trades": n_pairs,
        "win_rate": float(len(wins)) / n_pairs if n_pairs else 0.0,
        "avg_win": float(np.mean(wins)) if len(wins) else 0.0,
        "avg_loss": float(np.mean(losses)) if len(losses) else 0.0,
        "profit_factor": total_profit / total_loss if total_loss > 1e-12 else 0.0,
        "total_profit": total_profit,
        "total_loss": total_loss,
        "avg_pnl": float(np.mean(pnl)),
        "pnl_std": float(np.std(pnl, ddof=1)) if n_pairs > 1 else 0.0,
    }


def _empty_trade_stats() -> Dict[str, Any]:
    return {
        "total_trades": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
        "profit_factor": 0.0, "total_profit": 0.0, "total_loss": 0.0,
        "avg_pnl": 0.0, "pnl_std": 0.0,
    }


# -----------------------------------------------------------------------
# PerformanceAnalyzer class (backward-compatible + extended)
# -----------------------------------------------------------------------

class PerformanceAnalyzer:
    """Unified performance analyzer.

    Replaces scattered metric code across examples/. All metrics are
    computed via the stateless functions above; this class is a convenience
    wrapper that bundles them.
    """

    def __init__(
        self,
        risk_free_rate: float = 0.03,
        periods_per_year: float = 252.0,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

    def analyze(
        self,
        portfolio_values: np.ndarray,
        daily_returns: np.ndarray,
        initial_capital: float,
        n_trials: int = 1,
    ) -> Dict[str, Any]:
        """Full performance analysis — returns a flat dict of all metrics."""
        if len(portfolio_values) == 0:
            return {}

        equity = portfolio_values
        rets = daily_returns
        ppy = self.periods_per_year
        rfr = self.risk_free_rate

        sr = sharpe_ratio(rets, rfr, ppy)
        dd_val, dd_peak, dd_trough, dd_recov = max_drawdown(equity)

        skew = float(sp_stats.skew(rets)) if len(rets) > 2 else 0.0
        kurt = float(sp_stats.kurtosis(rets)) if len(rets) > 3 else 0.0

        return {
            "total_return": total_return(equity),
            "annual_return": annual_return(equity, ppy),
            "volatility": annual_volatility(rets, ppy),
            "sharpe_ratio": sr,
            "sortino_ratio": sortino_ratio(rets, rfr, ppy),
            "calmar_ratio": calmar_ratio(equity, ppy),
            "omega_ratio": omega_ratio(rets),
            "max_drawdown": dd_val,
            "max_drawdown_duration": max_drawdown_duration(equity),
            "max_drawdown_peak_idx": dd_peak,
            "max_drawdown_trough_idx": dd_trough,
            "max_drawdown_recovery_idx": dd_recov,
            "value_at_risk_95": value_at_risk(rets, 0.95),
            "cvar_95": conditional_var(rets, 0.95),
            "value_at_risk_99": value_at_risk(rets, 0.99),
            "cvar_99": conditional_var(rets, 0.99),
            "profit_factor": profit_factor(rets),
            "win_rate": win_rate(rets),
            "tail_ratio": tail_ratio(rets),
            "skewness": skew,
            "kurtosis_excess": kurt,
            "deflated_sharpe_pvalue": deflated_sharpe_ratio(
                sr, n_trials, len(rets), skew, kurt, periods_per_year=ppy,
            ),
            "kelly_fraction": kelly_fraction(rets, half_kelly=True),
            "final_value": float(equity[-1]),
            "initial_capital": initial_capital,
            "trading_days": len(equity),
        }

    def analyze_trades(self, trades_df: pd.DataFrame) -> Dict[str, Any]:
        return analyze_trades(trades_df)

    def full_report(
        self,
        portfolio_values: np.ndarray,
        daily_returns: np.ndarray,
        initial_capital: float,
        trades_df: Optional[pd.DataFrame] = None,
        n_trials: int = 1,
    ) -> Dict[str, Any]:
        """Combined performance + trade analysis."""
        perf = self.analyze(portfolio_values, daily_returns, initial_capital, n_trials)
        if trades_df is not None and not trades_df.empty:
            perf["trade_analysis"] = self.analyze_trades(trades_df)
        return perf

    def print_summary(
        self,
        performance: Dict[str, Any],
        trades_analysis: Optional[Dict[str, Any]] = None,
    ) -> None:
        logger.info("\n" + "=" * 60)
        logger.info("Performance Summary")
        logger.info("=" * 60)

        _keys = [
            ("initial_capital", "Initial Capital", "{:,.2f}"),
            ("final_value", "Final Value", "{:,.2f}"),
            ("total_return", "Total Return", "{:.2%}"),
            ("annual_return", "Annual Return", "{:.2%}"),
            ("volatility", "Volatility (ann.)", "{:.2%}"),
            ("sharpe_ratio", "Sharpe Ratio", "{:.3f}"),
            ("sortino_ratio", "Sortino Ratio", "{:.3f}"),
            ("calmar_ratio", "Calmar Ratio", "{:.3f}"),
            ("omega_ratio", "Omega Ratio", "{:.3f}"),
            ("max_drawdown", "Max Drawdown", "{:.2%}"),
            ("max_drawdown_duration", "Max DD Duration (bars)", "{}"),
            ("value_at_risk_95", "VaR (95%)", "{:.4f}"),
            ("cvar_95", "CVaR (95%)", "{:.4f}"),
            ("profit_factor", "Profit Factor", "{:.3f}"),
            ("win_rate", "Win Rate", "{:.2%}"),
            ("deflated_sharpe_pvalue", "Deflated Sharpe p-value", "{:.4f}"),
            ("trading_days", "Trading Days", "{}"),
        ]
        for key, label, fmt in _keys:
            if key in performance:
                logger.info(f"  {label:.<30s} {fmt.format(performance[key])}")

        if trades_analysis:
            logger.info("-" * 40)
            logger.info("  Trade Analysis:")
            for k, v in trades_analysis.items():
                logger.info(f"    {k}: {v}")
        logger.info("=" * 60)

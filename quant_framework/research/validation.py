"""Statistical validation for backtest results — anti-overfitting toolkit.

This module provides the statistical tests needed to distinguish genuine alpha
from data-mining artifacts. Without these tests, a framework is an "overfitting
generator" — it can find strategies that look great on historical data but fail
in live trading.

Implements:
  1. Deflated Sharpe Ratio (DSR) — accounts for multiple testing
  2. Walk-Forward Optimization (WFO) — rolling out-of-sample validation
  3. Stationary bootstrap test (``permutation_test``) — non-parametric
     significance test
  4. Minimum Track Record Length (MinTRL) — required data for reliable inference
  5. Combinatorial Purged CV paths and the Probability of Backtest
     Overfitting (CSCV) — how often the in-sample winner disappoints OOS

References:
  - Bailey & Lopez de Prado (2014): "The Deflated Sharpe Ratio"
  - Bailey et al. (2017): "The Probability of Backtest Overfitting"
  - Lopez de Prado (2018): "Advances in Financial Machine Learning"
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from ..analysis.performance import deflated_sharpe_probability, expected_max_sharpe

logger = logging.getLogger(__name__)


# ──────────────────────── Result Types ────────────────────────

@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio test result."""
    observed_sharpe: float
    deflated_sharpe: float
    p_value: float
    is_significant: bool       # p < significance_level
    significance_level: float
    n_trials: int              # number of strategies tested
    se_sharpe: float           # standard error of Sharpe
    skewness: float
    kurtosis: float
    hac_adjustment: float      # always 1.0: no autocorrelation adjustment is applied

    def summary(self) -> str:
        status = "SIGNIFICANT" if self.is_significant else "NOT SIGNIFICANT"
        return (
            f"Deflated Sharpe Ratio Test [{status}]\n"
            f"  Observed Sharpe:  {self.observed_sharpe:.4f}\n"
            f"  Deflated Sharpe:  {self.deflated_sharpe:.4f}\n"
            f"  p-value:          {self.p_value:.6f}\n"
            f"  Trials tested:    {self.n_trials}\n"
            f"  Skewness:         {self.skewness:.4f}\n"
            f"  Excess kurtosis:  {self.kurtosis:.4f}\n"
            f"  HAC adjustment:   {self.hac_adjustment:.4f}\n"
        )


@dataclass(frozen=True)
class WFOResult:
    """Walk-Forward Optimization result."""
    in_sample_sharpes: Tuple[float, ...]
    out_of_sample_sharpes: Tuple[float, ...]
    oos_mean_sharpe: float
    is_ratio: float             # OOS/IS ratio (> 0.5 is good)
    degradation_pct: float      # how much worse OOS is vs IS
    n_folds: int
    is_significant: bool

    def summary(self) -> str:
        status = "ROBUST" if self.is_significant else "OVERFIT"
        return (
            f"Walk-Forward Optimization [{status}]\n"
            f"  Folds:            {self.n_folds}\n"
            f"  IS mean Sharpe:   {np.mean(self.in_sample_sharpes):.4f}\n"
            f"  OOS mean Sharpe:  {self.oos_mean_sharpe:.4f}\n"
            f"  OOS/IS ratio:     {self.is_ratio:.2f}\n"
            f"  Degradation:      {self.degradation_pct:.1f}%\n"
        )


@dataclass(frozen=True)
class PermutationResult:
    """Result of :func:`stationary_bootstrap_test` (alias ``permutation_test``)."""
    observed_sharpe: float
    p_value: float
    n_permutations: int
    null_sharpes_mean: float
    null_sharpes_std: float
    is_significant: bool
    significance_level: float

    def summary(self) -> str:
        status = "SIGNIFICANT" if self.is_significant else "NOT SIGNIFICANT"
        return (
            f"Stationary Bootstrap Test [{status}]\n"
            f"  Observed Sharpe:  {self.observed_sharpe:.4f}\n"
            f"  Null mean+/-std:  {self.null_sharpes_mean:.4f} +/- {self.null_sharpes_std:.4f}\n"
            f"  p-value:          {self.p_value:.6f}\n"
            f"  Resamples:        {self.n_permutations}\n"
        )


@dataclass(frozen=True)
class ValidationReport:
    """Combined validation report from all tests."""
    dsr: Optional[DSRResult] = None
    wfo: Optional[WFOResult] = None
    permutation: Optional[PermutationResult] = None
    min_btl_met: bool = True       # track record >= MinTRL (field names kept for compatibility)
    min_btl_required: int = 0
    min_btl_actual: int = 0

    @property
    def is_trustworthy(self) -> bool:
        """At least two of the DSR, WFO and bootstrap tests were run, every
        test run passed, and the track record is at least MinTRL long."""
        tests = [t.is_significant for t in (self.dsr, self.wfo, self.permutation) if t is not None]
        return len(tests) >= 2 and all(tests) and self.min_btl_met

    def summary(self) -> str:
        parts = ["=" * 60, "STRATEGY VALIDATION REPORT", "=" * 60]
        overall = "TRUSTWORTHY" if self.is_trustworthy else "NOT TRUSTWORTHY"
        parts.append(f"\nOverall verdict: {overall}\n")
        if not self.min_btl_met:
            parts.append(f"WARNING: Insufficient data: {self.min_btl_actual} bars < {self.min_btl_required} required\n")
        if self.dsr:
            parts.append(self.dsr.summary())
        if self.wfo:
            parts.append(self.wfo.summary())
        if self.permutation:
            parts.append(self.permutation.summary())
        return "\n".join(parts)


# ──────────────────────── Core Functions ────────────────────────

def _sharpe_ratio(returns: np.ndarray, ann_factor: float = 252.0) -> float:
    """Annualized Sharpe ratio with ddof=1."""
    if len(returns) < 2:
        return 0.0
    mu = np.nanmean(returns)
    sigma = np.nanstd(returns, ddof=1)
    if sigma < 1e-14:
        return 0.0
    return float(mu / sigma * np.sqrt(ann_factor))


def _column_sharpes(returns: np.ndarray, ann_factor: float = 252.0) -> np.ndarray:
    """Annualized Sharpe ratio (ddof=1) of every column of a T x N matrix."""
    out = np.zeros(returns.shape[1])
    if returns.shape[0] < 2:
        return out
    sigma = returns.std(axis=0, ddof=1)
    ok = sigma >= 1e-14
    out[ok] = returns.mean(axis=0)[ok] / sigma[ok] * np.sqrt(ann_factor)
    return out


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 1,
    ann_factor: float = 252.0,
    significance_level: float = 0.05,
    trial_sharpes: Optional[Sequence[float]] = None,
) -> DSRResult:
    """Deflated Sharpe Ratio test (Bailey & Lopez de Prado, 2014).

    H0: the true Sharpe is no better than the expected maximum Sharpe of
    ``n_trials`` unskilled strategy variants. Corrects for non-normal returns
    (skewness, kurtosis) and for selecting the best of ``n_trials``; see
    :func:`quant_framework.analysis.performance.deflated_sharpe_probability`.

    Args:
        returns: Array of period returns (not annualized)
        n_trials: Number of strategy variants tested (1 = no selection, i.e. PSR)
        ann_factor: Annualization factor (252 for daily, 2190 for 4h)
        significance_level: Threshold for significance (default 0.05)
        trial_sharpes: Annualized Sharpe ratios of the variants tested; their
            variance sets the spread of the null maximum. Without it the
            variants are assumed independent and as long as ``returns``.

    Returns:
        DSRResult; ``p_value`` is 1 - DSR, ``deflated_sharpe`` the annualized
        Sharpe in excess of the expected maximum, ``kurtosis`` is excess.
    """
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]
    n = len(valid)
    if n < 10:
        return DSRResult(
            observed_sharpe=0.0, deflated_sharpe=0.0, p_value=1.0,
            is_significant=False, significance_level=significance_level,
            n_trials=n_trials, se_sharpe=float('inf'),
            skewness=0.0, kurtosis=0.0, hac_adjustment=1.0,
        )

    sr = _sharpe_ratio(valid, ann_factor)
    skew = float(stats.skew(valid))
    kurt = float(stats.kurtosis(valid, fisher=False))
    if not (math.isfinite(skew) and math.isfinite(kurt)):
        skew, kurt = 0.0, 3.0

    sr_variance = None
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        sr_variance = float(np.var(np.asarray(trial_sharpes, dtype=np.float64), ddof=1))
    var_per_period = 1.0 / (n - 1.0) if sr_variance is None else sr_variance / ann_factor
    expected_max_sr = expected_max_sharpe(n_trials, var_per_period) * math.sqrt(ann_factor)

    sr_pp = sr / math.sqrt(ann_factor)
    se_sharpe = math.sqrt(max(
        (1.0 - skew * sr_pp + (kurt - 1.0) / 4.0 * sr_pp ** 2) / (n - 1.0), 0.0,
    ) * ann_factor)
    p_value = 1.0 - deflated_sharpe_probability(
        sr, n, n_trials, sr_variance, skew, kurt, ann_factor,
    )

    return DSRResult(
        observed_sharpe=sr,
        deflated_sharpe=sr - expected_max_sr,
        p_value=p_value,
        is_significant=p_value < significance_level,
        significance_level=significance_level,
        n_trials=n_trials,
        se_sharpe=se_sharpe,
        skewness=skew,
        kurtosis=kurt - 3.0,
        hac_adjustment=1.0,
    )


def walk_forward_optimization(
    returns: np.ndarray,
    n_folds: int = 5,
    train_ratio: float = 0.6,
    ann_factor: float = 252.0,
    min_oos_sharpe: float = 0.0,
    min_is_ratio: float = 0.5,
    embargo_bars: int = -1,
    min_lookback: int = 0,
) -> WFOResult:
    """Walk-Forward Optimization with rolling train/test splits.

    Simulates what would happen if you re-trained your strategy at regular
    intervals using only past data, then tested on future data.

    Args:
        returns: Full period returns array
        n_folds: Number of train/test splits
        train_ratio: Fraction of each fold used for training
        ann_factor: Annualization factor
        min_oos_sharpe: Minimum OOS Sharpe to be considered significant
        min_is_ratio: Minimum OOS/IS Sharpe ratio (0.5 = no more than 50% degradation)
        embargo_bars: Number of bars to skip between train and test sets.
            Prevents information leakage from autocorrelated features (e.g.,
            rolling indicators with lookback windows). Default -1 (auto-detect):
            sets embargo to max(20, min_lookback). Pass 0 explicitly to disable.
        min_lookback: Strategy's minimum lookback period. Used for auto-detection
            of embargo_bars when embargo_bars=-1.

    Returns:
        WFOResult with per-fold Sharpe ratios and significance decision
    """
    if embargo_bars < 0:
        embargo_bars = max(20, min_lookback)
        logger.info(
            "WFO auto-detected embargo_bars=%d (min_lookback=%d)",
            embargo_bars, min_lookback,
        )
    returns = np.asarray(returns, dtype=np.float64)
    n = len(returns)
    fold_size = n // n_folds

    if fold_size < 20:
        return WFOResult(
            in_sample_sharpes=(), out_of_sample_sharpes=(),
            oos_mean_sharpe=0.0, is_ratio=0.0, degradation_pct=100.0,
            n_folds=0, is_significant=False,
        )

    is_sharpes = []
    oos_sharpes = []

    for i in range(n_folds):
        start = i * fold_size
        end = min(start + fold_size, n)
        fold = returns[start:end]

        split = int(len(fold) * train_ratio)
        # Symmetric embargo: skip bars on both sides of the train/test boundary
        train_end = split - embargo_bars
        test_start = split + embargo_bars
        if train_end < 10 or test_start >= len(fold) or len(fold) - test_start < 10:
            continue

        train = fold[:train_end]
        test = fold[test_start:]

        is_sr = _sharpe_ratio(train, ann_factor)
        oos_sr = _sharpe_ratio(test, ann_factor)

        is_sharpes.append(is_sr)
        oos_sharpes.append(oos_sr)

    if not oos_sharpes:
        return WFOResult(
            in_sample_sharpes=(), out_of_sample_sharpes=(),
            oos_mean_sharpe=0.0, is_ratio=0.0, degradation_pct=100.0,
            n_folds=0, is_significant=False,
        )

    is_mean = float(np.mean(is_sharpes))
    oos_mean = float(np.mean(oos_sharpes))
    is_ratio = oos_mean / is_mean if abs(is_mean) > 1e-6 else 0.0
    degradation = (1.0 - is_ratio) * 100.0 if is_ratio < 1.0 else 0.0

    is_significant = oos_mean > min_oos_sharpe and is_ratio > min_is_ratio

    return WFOResult(
        in_sample_sharpes=tuple(is_sharpes),
        out_of_sample_sharpes=tuple(oos_sharpes),
        oos_mean_sharpe=oos_mean,
        is_ratio=is_ratio,
        degradation_pct=degradation,
        n_folds=len(oos_sharpes),
        is_significant=is_significant,
    )


def stationary_bootstrap_test(
    returns: np.ndarray,
    n_permutations: int = 1000,
    ann_factor: float = 252.0,
    significance_level: float = 0.05,
    seed: int = 42,
) -> PermutationResult:
    """Bootstrap test of a zero mean return (stationary block bootstrap).

    Also exported as ``permutation_test``, its historical name; nothing is
    permuted, and ``n_permutations`` is the number of bootstrap resamples.

    Tests H0: "strategy has no skill under realistic temporal dependencies"
    Uses block resampling (not sign-flip) to preserve autocorrelation structure.

    The null distribution is generated by re-centering returns (subtracting
    the mean to impose zero-alpha) then resampling with Politis-Romano
    stationary block bootstrap. This preserves the autocorrelation and
    heteroskedasticity of the original series while destroying directional
    skill.

    Args:
        returns: Period returns array (strategy returns, not prices)
        n_permutations: Number of bootstrap resamples (1000+ recommended)
        ann_factor: Annualization factor
        significance_level: p-value threshold
        seed: Random seed for reproducibility
    """
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]
    n = len(valid)

    if n < 20:
        return PermutationResult(
            observed_sharpe=0.0, p_value=1.0, n_permutations=0,
            null_sharpes_mean=0.0, null_sharpes_std=0.0,
            is_significant=False, significance_level=significance_level,
        )

    observed_sr = _sharpe_ratio(valid, ann_factor)

    rng = np.random.RandomState(seed)
    null_sharpes = np.empty(n_permutations, dtype=np.float64)

    # Stationary block bootstrap (Politis-Romano) — preserves autocorrelation
    # Re-center under H0: subtract mean before resampling (null = zero-alpha)
    block_size = max(5, int(n ** (1/3)))  # Politis-Romano optimal
    p_geom = 1.0 / max(block_size, 1)
    valid_centered = valid - valid.mean()  # Re-center under null hypothesis

    for i in range(n_permutations):
        indices = np.empty(n, dtype=np.int64)
        indices[0] = rng.randint(0, n)
        for t in range(1, n):
            if rng.random() < p_geom:
                indices[t] = rng.randint(0, n)
            else:
                indices[t] = (indices[t - 1] + 1) % n
        null_sharpes[i] = _sharpe_ratio(valid_centered[indices], ann_factor)

    # p-value = fraction of null Sharpes strictly greater than observed
    p_value = float(np.mean(null_sharpes > observed_sr))
    # Ensure p-value is not exactly 0 (use 1/(n_perm+1) as floor)
    p_value = max(p_value, 1.0 / (n_permutations + 1))

    return PermutationResult(
        observed_sharpe=observed_sr,
        p_value=p_value,
        n_permutations=n_permutations,
        null_sharpes_mean=float(np.mean(null_sharpes)),
        null_sharpes_std=float(np.std(null_sharpes, ddof=1)),
        is_significant=p_value < significance_level,
        significance_level=significance_level,
    )


permutation_test = stationary_bootstrap_test


def minimum_track_record_length(
    observed_sharpe: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    significance_level: float = 0.05,
    ann_factor: float = 252.0,
    benchmark_sharpe: float = 0.0,
) -> int:
    """Minimum Track Record Length (Bailey & Lopez de Prado 2012).

    Number of return observations needed before the observed Sharpe is
    significantly above ``benchmark_sharpe`` at ``significance_level``:

        MinTRL = 1 + (1 - g3 SR + (g4 - 1) / 4 SR^2) (z_alpha / (SR - SR*))^2

    with per-period Sharpe ratios, skewness ``g3`` and *raw* kurtosis ``g4``
    (3 for normal returns). Also exported as ``minimum_backtest_length``, its
    historical name; MinBTL proper is the different multiple-testing bound
    of Bailey et al. (2014).

    Returns:
        Minimum number of return observations needed (999999 when the
        observed Sharpe does not exceed the benchmark)
    """
    sr = observed_sharpe / math.sqrt(ann_factor)
    sr_star = benchmark_sharpe / math.sqrt(ann_factor)
    if sr - sr_star < 1e-7:
        return 999999

    z_alpha = float(stats.norm.ppf(1 - significance_level))
    variance_factor = 1.0 - skewness * sr + (kurtosis - 1.0) / 4.0 * sr ** 2
    min_n = 1.0 + variance_factor * (z_alpha / (sr - sr_star)) ** 2
    return int(math.ceil(min_n))


minimum_backtest_length = minimum_track_record_length


@dataclass(frozen=True)
class SPAResult:
    """Hansen's Superior Predictive Ability test result.

    Tests whether the BEST strategy in a set has genuine predictive ability
    beyond what could be achieved by chance, after accounting for data-snooping
    across all strategies tested simultaneously.

    Reference: Hansen (2005), "A Test for Superior Predictive Ability"
    """
    p_value: float
    test_statistic: float
    n_strategies: int
    n_bootstrap: int
    is_significant: bool
    significance_level: float
    best_strategy_idx: int
    variant: str = "c"

    def summary(self) -> str:
        status = "SIGNIFICANT" if self.is_significant else "NOT SIGNIFICANT"
        return (
            f"Hansen's SPA_{self.variant} Test [{status}]\n"
            f"  Test statistic:   {self.test_statistic:.4f}\n"
            f"  p-value:          {self.p_value:.6f}\n"
            f"  Strategies:       {self.n_strategies}\n"
            f"  Bootstrap samples:{self.n_bootstrap}\n"
            f"  Best strategy:    #{self.best_strategy_idx}\n"
        )


def hansens_spa_test(
    strategy_returns: np.ndarray,
    benchmark_returns: Optional[np.ndarray] = None,
    n_bootstrap: int = 1000,
    block_size: int = 10,
    significance_level: float = 0.05,
    seed: int = 42,
    variant: str = "c",
) -> SPAResult:
    """Hansen's Superior Predictive Ability test.

    Tests the null hypothesis that no strategy beats the benchmark,
    using stationary bootstrap to preserve serial dependence.

    The statistic is ``max(0, max_k t_k)`` with ``t_k`` the studentized mean
    excess return. ``variant`` picks how the bootstrap is recentred under the
    null (Hansen 2005, section 2.3):

    * ``"c"`` (default, consistent SPA_c): strategies whose mean is above
      ``-sqrt(omega_k / n * 2 log log n)`` are recentred to zero; clearly
      inferior ones keep their negative mean.
    * ``"l"`` (SPA_l, liberal lower bound): only positive means are recentred.
    * ``"u"`` (SPA_u, upper bound = White's Reality Check): all are recentred.

    Args:
        strategy_returns: (n_periods, n_strategies) array of period returns.
            Each column is a different strategy.
        benchmark_returns: (n_periods,) benchmark returns. Default: zero (absolute test).
        n_bootstrap: Number of bootstrap resamples.
        block_size: Mean block length for stationary bootstrap.
        significance_level: p-value threshold.
        seed: Random seed.
        variant: ``"c"``, ``"l"`` or ``"u"``.

    Returns:
        SPAResult with test statistics and significance.
    """
    if variant not in ("c", "l", "u"):
        raise ValueError(f"variant must be 'c', 'l' or 'u', got {variant!r}")
    strategy_returns = np.asarray(strategy_returns, dtype=np.float64)
    if strategy_returns.ndim == 1:
        strategy_returns = strategy_returns.reshape(-1, 1)
    n_periods, n_strats = strategy_returns.shape

    if n_periods < 20 or n_strats < 1:
        return SPAResult(
            p_value=1.0, test_statistic=0.0, n_strategies=n_strats,
            n_bootstrap=0, is_significant=False,
            significance_level=significance_level, best_strategy_idx=0,
            variant=variant,
        )

    # Excess returns over benchmark
    if benchmark_returns is not None:
        bench = np.asarray(benchmark_returns, dtype=np.float64)
        excess = strategy_returns - bench.reshape(-1, 1)
    else:
        excess = strategy_returns

    # Sample mean performance for each strategy
    d_bar = np.mean(excess, axis=0)  # (n_strats,)

    # Variance estimation using Newey-West with block_size bandwidth
    def _nw_variance(d: np.ndarray, bw: int) -> float:
        n = len(d)
        dm = d - d.mean()
        gamma_0 = float(np.dot(dm, dm) / n)
        var = gamma_0
        for j in range(1, bw + 1):
            w = 1.0 - j / (bw + 1)
            gamma_j = float(np.dot(dm[j:], dm[:-j]) / n)
            var += 2.0 * w * gamma_j
        return max(var, 1e-14)

    omega = np.array([_nw_variance(excess[:, k], block_size) for k in range(n_strats)])

    # Studentized test statistic
    t_stats = d_bar / np.sqrt(omega / n_periods)
    t_spa = max(float(np.max(t_stats)), 0.0)
    best_idx = int(np.argmax(t_stats))

    if variant == "l":
        recentre = np.maximum(d_bar, 0.0)
    elif variant == "u":
        recentre = d_bar
    else:
        threshold = np.sqrt(omega / n_periods * 2.0 * math.log(math.log(n_periods)))
        recentre = np.where(d_bar >= -threshold, d_bar, 0.0)

    # Stationary bootstrap
    rng = np.random.RandomState(seed)
    p_geom = 1.0 / max(block_size, 1)
    boot_max_stats = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        # Generate stationary bootstrap indices
        indices = np.empty(n_periods, dtype=np.int64)
        indices[0] = rng.randint(0, n_periods)
        for t in range(1, n_periods):
            if rng.random() < p_geom:
                indices[t] = rng.randint(0, n_periods)
            else:
                indices[t] = (indices[t - 1] + 1) % n_periods
        boot_excess = excess[indices]
        boot_d_bar = np.mean(boot_excess, axis=0)

        boot_t = (boot_d_bar - recentre) / np.sqrt(omega / n_periods)
        boot_max_stats[b] = max(float(np.max(boot_t)), 0.0)

    # p-value: fraction of bootstrap max stats >= observed
    p_value = float(np.mean(boot_max_stats >= t_spa))
    p_value = max(p_value, 1.0 / (n_bootstrap + 1))

    return SPAResult(
        p_value=p_value,
        test_statistic=t_spa,
        n_strategies=n_strats,
        n_bootstrap=n_bootstrap,
        is_significant=p_value < significance_level,
        significance_level=significance_level,
        best_strategy_idx=best_idx,
        variant=variant,
    )


def validate_strategy(
    returns: np.ndarray,
    n_trials: int = 1,
    ann_factor: float = 252.0,
    significance_level: float = 0.05,
    n_wfo_folds: int = 5,
    n_permutations: int = 1000,
    seed: int = 42,
    min_lookback: int = 0,
) -> ValidationReport:
    """Run all validation tests and return combined report.

    This is the main entry point. Call this after every backtest.

    Args:
        returns: Period returns from backtest
        n_trials: Number of strategy variants tested (for DSR correction)
        ann_factor: Annualization factor (252=daily, 2190=4h, 8760=hourly)
        significance_level: p-value threshold for all tests
        n_wfo_folds: Number of walk-forward folds
        n_permutations: Number of stationary bootstrap resamples
        seed: Random seed for reproducibility

    Returns:
        ValidationReport with all test results and overall verdict

    Example:
        >>> result = engine.run(data, strategy, config)
        >>> report = validate_strategy(result.daily_returns, n_trials=48)
        >>> print(report.summary())
        >>> if report.is_trustworthy:
        ...     print("Strategy passes all validation -- consider paper trading")
        >>> else:
        ...     print("Strategy failed validation -- likely overfit")
    """
    returns = np.asarray(returns, dtype=np.float64)
    valid = returns[np.isfinite(returns)]

    # DSR
    dsr = deflated_sharpe_ratio(valid, n_trials=n_trials,
                                 ann_factor=ann_factor,
                                 significance_level=significance_level)

    # WFO (pass min_lookback for auto embargo detection)
    wfo = walk_forward_optimization(valid, n_folds=n_wfo_folds,
                                     ann_factor=ann_factor,
                                     min_lookback=min_lookback)

    perm = stationary_bootstrap_test(valid, n_permutations=n_permutations,
                                     ann_factor=ann_factor,
                                     significance_level=significance_level,
                                     seed=seed)

    # DSRResult.kurtosis is excess kurtosis; MinTRL takes raw kurtosis.
    min_btl = minimum_track_record_length(
        dsr.observed_sharpe, dsr.skewness, dsr.kurtosis + 3.0,
        significance_level, ann_factor,
    )

    # Regime detection for context
    regime_info = detect_regime(valid)
    if regime_info.get("regime") == "high_vol":
        logger.info("validate_strategy: high-vol regime detected (percentile=%.2f)", regime_info["vol_percentile"])

    # Stationarity check
    station_info = stationarity_test(valid)
    if not station_info.get("stationary", True):
        logger.warning("validate_strategy: returns may be non-stationary (ADF=%.2f, critical=-2.86)", station_info["adf_stat"])

    return ValidationReport(
        dsr=dsr,
        wfo=wfo,
        permutation=perm,
        min_btl_met=len(valid) >= min_btl,
        min_btl_required=min_btl,
        min_btl_actual=len(valid),
    )


# ──────────────── Combinatorial Purged Cross-Validation ────────────────

def _overfit_logit(oos_sharpes: np.ndarray, selected: int) -> float:
    """``λ = ln(ω / (1 - ω))`` with ``ω`` the OOS rank of ``selected`` over ``N + 1``.

    λ ≤ 0 when the selected trial does no better than the OOS median
    (Bailey et al. 2017, ties take their average rank).
    """
    omega = stats.rankdata(oos_sharpes)[selected] / (len(oos_sharpes) + 1)
    return math.log(omega / (1.0 - omega))


@dataclass
class CPCVResult:
    """Result of Combinatorial Purged Cross-Validation."""
    n_paths: int
    oos_sharpes: Tuple[float, ...]  # one per backtest path
    mean_oos_sharpe: float
    # Fraction of splits whose train-selected trial ranks at or below the OOS
    # median of all trials (NaN for a single trial: there is no selection).
    prob_overfit: float
    is_overfit: bool
    n_splits: int = 0
    selected_trials: Tuple[int, ...] = ()  # trial chosen on each split's training groups
    logits: Tuple[float, ...] = ()         # per-split λ behind prob_overfit

    def __repr__(self) -> str:
        return (f"CPCV(paths={self.n_paths}, OOS_SR={self.mean_oos_sharpe:.3f}, "
                f"P(overfit)={self.prob_overfit:.1%})")


def combinatorial_purged_cv(
    returns: np.ndarray,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo_bars: int = -1,
    ann_factor: float = 252.0,
    min_lookback: int = 0,
) -> CPCVResult:
    """Combinatorial Purged Cross-Validation (CPCV).

    From Lopez de Prado (2018) "Advances in Financial ML", Chapter 12. The
    rows are cut into ``n_groups`` contiguous groups; each of the
    C(n_groups, n_test_groups) splits tests on ``n_test_groups`` of them and
    selects, on the remaining groups (purged by ``embargo_bars`` next to every
    test group), the trial with the highest Sharpe. Each group is tested in
    C(n_groups - 1, n_test_groups - 1) splits, so the selected trials' test
    returns assemble that many complete backtest paths, the j-th path taking
    every group from the j-th split that tests it.

    Args:
        returns: T x N matrix of per-period returns of the N candidate
            configurations (columns), or a 1-D series for a single one.
        n_groups: Number of contiguous groups to partition data into.
        n_test_groups: Number of groups used as test set in each combination.
        embargo_bars: Bars to purge between train and test to prevent leakage.
            Default -1 (auto-detect): sets to max(20, min_lookback).
        ann_factor: Annualization factor.
        min_lookback: Strategy's minimum lookback for auto embargo detection.

    Returns:
        CPCVResult with one OOS Sharpe per path and ``prob_overfit``, the
        PBO statistic of Bailey et al. (2017) on the purged splits. See
        :func:`probability_of_backtest_overfitting` for the CSCV estimator.
    """
    from itertools import combinations

    if embargo_bars < 0:
        embargo_bars = max(20, min_lookback)

    matrix = np.asarray(returns, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    n, n_trials = matrix.shape
    group_size = n // n_groups
    degenerate = CPCVResult(n_paths=0, oos_sharpes=(), mean_oos_sharpe=0.0,
                            prob_overfit=1.0, is_overfit=True)
    if group_size < 20 or not 0 < n_test_groups < n_groups:
        return degenerate

    groups = []
    for i in range(n_groups):
        start = i * group_size
        end = start + group_size if i < n_groups - 1 else n
        groups.append((start, end))

    n_paths = math.comb(n_groups - 1, n_test_groups - 1)
    path_parts: List[List[Optional[np.ndarray]]] = [[None] * n_groups for _ in range(n_paths)]
    times_tested = [0] * n_groups
    selected: List[int] = []
    logits: List[float] = []

    for test_indices in combinations(range(n_groups), n_test_groups):
        test_set = set(test_indices)
        train_rows = []
        for ti in range(n_groups):
            if ti in test_set:
                continue
            start, end = groups[ti]
            if embargo_bars > 0:
                if ti > 0 and (ti - 1) in test_set:
                    start = min(start + embargo_bars, end)
                if ti < n_groups - 1 and (ti + 1) in test_set:
                    end = max(end - embargo_bars, start)
            train_rows.append(np.arange(start, end))
        train_idx = np.concatenate(train_rows)
        if len(train_idx) < 2:
            return degenerate
        test_idx = np.concatenate([np.arange(*groups[ti]) for ti in test_indices])

        best = int(np.argmax(_column_sharpes(matrix[train_idx], ann_factor)))
        selected.append(best)
        if n_trials > 1:
            logits.append(_overfit_logit(_column_sharpes(matrix[test_idx], ann_factor), best))
        for ti in test_indices:
            start, end = groups[ti]
            path_parts[times_tested[ti]][ti] = matrix[start:end, best]
            times_tested[ti] += 1

    path_sharpes = [_sharpe_ratio(np.concatenate(parts), ann_factor) for parts in path_parts]
    prob_overfit = float(np.mean(np.array(logits) <= 0.0)) if logits else float("nan")

    return CPCVResult(
        n_paths=n_paths,
        oos_sharpes=tuple(path_sharpes),
        mean_oos_sharpe=float(np.mean(path_sharpes)),
        prob_overfit=prob_overfit,
        is_overfit=bool(prob_overfit > 0.50),
        n_splits=len(selected),
        selected_trials=tuple(selected),
        logits=tuple(logits),
    )


@dataclass(frozen=True)
class PBOResult:
    """Probability of Backtest Overfitting estimated by CSCV."""
    pbo: float
    logits: Tuple[float, ...]       # λ per combination
    is_sharpes: Tuple[float, ...]   # in-sample Sharpe of the in-sample winner, per combination
    oos_sharpes: Tuple[float, ...]  # its out-of-sample Sharpe, per combination
    prob_oos_loss: float            # fraction of combinations where that OOS Sharpe < 0
    n_combinations: int
    n_partitions: int
    n_trials: int

    def __repr__(self) -> str:
        return (f"PBO({self.pbo:.1%}, trials={self.n_trials}, "
                f"combinations={self.n_combinations}, P(OOS loss)={self.prob_oos_loss:.1%})")


def probability_of_backtest_overfitting(
    trial_returns: np.ndarray,
    n_partitions: int = 16,
    ann_factor: float = 252.0,
) -> PBOResult:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation.

    Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of
    Backtest Overfitting". ``trial_returns`` is a T x N matrix of per-period
    returns of every configuration that was tried (not only the survivors).
    Its rows are cut into ``n_partitions`` (even) contiguous blocks; each of
    the C(S, S/2) ways to pick half of them as in-sample (the rest is
    out-of-sample) is one combination. In each, the trial with the best
    in-sample Sharpe is ranked among all trials out-of-sample,
    ``ω = rank / (N + 1)`` and ``λ = ln(ω / (1 - ω))``. PBO is the fraction of
    combinations with ``λ ≤ 0``: the in-sample winner does no better than the
    out-of-sample median. Selection among pure noise gives PBO ≈ 0.5; a
    genuine edge that persists out-of-sample drives it towards 0.
    """
    from itertools import combinations

    matrix = np.asarray(trial_returns, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("trial_returns must be a T x N matrix with N >= 2 trials")
    if n_partitions < 2 or n_partitions % 2:
        raise ValueError("n_partitions must be an even number >= 2")
    n_obs, n_trials = matrix.shape
    if n_obs < 2 * n_partitions:
        raise ValueError(f"need at least {2 * n_partitions} rows for {n_partitions} partitions")

    blocks = np.array_split(np.arange(n_obs), n_partitions)
    counts = np.array([len(b) for b in blocks], dtype=np.float64)
    sums = np.stack([matrix[b].sum(axis=0) for b in blocks])
    centre = matrix.mean(axis=0)
    sq_dev = np.stack([((matrix[b] - centre) ** 2).sum(axis=0) for b in blocks])
    dev = sums - counts[:, None] * centre

    def sharpes(mask: np.ndarray) -> np.ndarray:
        cnt = counts[mask].sum()
        mean_dev = dev[mask].sum(axis=0) / cnt
        var = (sq_dev[mask].sum(axis=0) - cnt * mean_dev ** 2) / (cnt - 1)
        sigma = np.sqrt(np.maximum(var, 0.0))
        out = np.zeros(n_trials)
        ok = sigma >= 1e-14
        out[ok] = (centre[ok] + mean_dev[ok]) / sigma[ok] * np.sqrt(ann_factor)
        return out

    logits, is_best, oos_best = [], [], []
    for combo in combinations(range(n_partitions), n_partitions // 2):
        in_sample = np.zeros(n_partitions, dtype=bool)
        in_sample[list(combo)] = True
        sr_is, sr_oos = sharpes(in_sample), sharpes(~in_sample)
        best = int(np.argmax(sr_is))
        logits.append(_overfit_logit(sr_oos, best))
        is_best.append(float(sr_is[best]))
        oos_best.append(float(sr_oos[best]))

    return PBOResult(
        pbo=float(np.mean(np.array(logits) <= 0.0)),
        logits=tuple(logits),
        is_sharpes=tuple(is_best),
        oos_sharpes=tuple(oos_best),
        prob_oos_loss=float(np.mean(np.array(oos_best) < 0.0)),
        n_combinations=len(logits),
        n_partitions=n_partitions,
        n_trials=n_trials,
    )


# ──────────────── Return Attribution Engine ────────────────

@dataclass
class AttributionResult:
    """Decomposition of strategy returns into components."""
    total_return: float
    signal_return: float  # Alpha from directional bets
    cost_drag: float      # Commission + slippage + impact
    funding_drag: float   # Funding rate costs
    timing_return: float  # Return from entry/exit timing vs buy-and-hold
    residual: float       # Unexplained
    sharpe_gross: float   # Sharpe before costs
    sharpe_net: float     # Sharpe after costs
    cost_to_alpha_ratio: float  # costs / gross_alpha — if >50%, strategy is fragile

    def __repr__(self) -> str:
        return (f"Attribution(total={self.total_return:+.2%}, "
                f"signal={self.signal_return:+.2%}, "
                f"costs={self.cost_drag:+.2%}, "
                f"funding={self.funding_drag:+.2%}, "
                f"cost/alpha={self.cost_to_alpha_ratio:.0%})")


def return_attribution(
    bar_returns: np.ndarray,
    cost_series: np.ndarray,
    nav_series: np.ndarray,
    benchmark_returns: Optional[np.ndarray] = None,
    funding_costs: Optional[np.ndarray] = None,
    ann_factor: float = 252.0,
    burn_in: int = 0,
) -> AttributionResult:
    """Decompose strategy returns into signal, cost, funding, and timing.

    This answers the critical question: "Where did my PnL come from?"
    A strategy with Sharpe 1.0 but cost_to_alpha_ratio > 50% is fragile —
    small cost increases will destroy all alpha.

    Args:
        bar_returns: Net returns per bar (after costs).
        cost_series: Total costs per bar (positive = cost).
        nav_series: NAV series for computing cost ratios.
        benchmark_returns: Buy-and-hold or index returns for timing attribution.
        funding_costs: Per-bar funding costs (optional, crypto).
        ann_factor: Annualization factor.
        burn_in: Bars to skip at start.

    Returns:
        AttributionResult with full decomposition.
    """
    bar_returns = np.asarray(bar_returns, dtype=np.float64)
    cost_series = np.asarray(cost_series, dtype=np.float64)
    nav_series = np.asarray(nav_series, dtype=np.float64)

    # Trim burn-in
    if burn_in > 0:
        bar_returns = bar_returns[burn_in:]
        cost_series = cost_series[burn_in:]
        nav_series = nav_series[burn_in:]
        if funding_costs is not None:
            funding_costs = funding_costs[burn_in:]
        if benchmark_returns is not None:
            benchmark_returns = benchmark_returns[burn_in:]

    n = len(bar_returns)
    if n < 10:
        return AttributionResult(0, 0, 0, 0, 0, 0, 0, 0, 0)

    # Use log-return decomposition for exact additivity:
    # log(1+total) = log(1+gross) + log(1+cost_impact)
    # This eliminates the residual from mixing compound/linear.

    # Gross returns: add back costs per bar
    gross_returns = bar_returns + cost_series / np.maximum(nav_series, 1.0)
    if funding_costs is not None:
        funding_costs = np.asarray(funding_costs, dtype=np.float64)
        gross_returns = gross_returns + funding_costs / np.maximum(nav_series, 1.0)

    # Total return (compound)
    total_ret = float(np.prod(1.0 + bar_returns) - 1.0)
    signal_return = float(np.prod(1.0 + gross_returns) - 1.0)

    # Log-return decomposition (exact)
    log_net = float(np.sum(np.log(np.maximum(1.0 + bar_returns, 1e-20))))
    log_gross = float(np.sum(np.log(np.maximum(1.0 + gross_returns, 1e-20))))
    log_cost_impact = log_net - log_gross  # Negative = costs reduce returns

    # Convert back to simple-return space for reporting
    cost_drag = float(np.exp(log_cost_impact) - 1.0)

    # Separate funding from other costs
    if funding_costs is not None:
        returns_ex_funding = bar_returns + cost_series / np.maximum(nav_series, 1.0)
        log_ex_funding = float(np.sum(np.log(np.maximum(1.0 + returns_ex_funding, 1e-20))))
        funding_drag = float(np.exp(log_ex_funding - log_gross) - 1.0)
        cost_drag = float(np.exp(log_net - log_ex_funding) - 1.0)
    else:
        funding_drag = 0.0

    # Timing: strategy return vs benchmark (buy-and-hold)
    if benchmark_returns is not None:
        bm = np.asarray(benchmark_returns, dtype=np.float64)[:n]
        bm_total = float(np.prod(1.0 + bm) - 1.0)
        timing_return = total_ret - bm_total
    else:
        timing_return = 0.0

    # Residual: should be near-zero with log decomposition
    residual = total_ret - signal_return - cost_drag - funding_drag

    # Sharpe: gross vs net
    valid_gross = gross_returns[np.isfinite(gross_returns)]
    valid_net = bar_returns[np.isfinite(bar_returns)]
    sr_gross = _sharpe_ratio(valid_gross, ann_factor) if len(valid_gross) > 10 else 0.0
    sr_net = _sharpe_ratio(valid_net, ann_factor) if len(valid_net) > 10 else 0.0

    # Cost-to-alpha ratio
    cost_total = abs(cost_drag) + abs(funding_drag)
    cost_alpha = cost_total / abs(signal_return) if abs(signal_return) > 1e-10 else float('inf')

    return AttributionResult(
        total_return=total_ret,
        signal_return=signal_return,
        cost_drag=cost_drag,
        funding_drag=funding_drag,
        timing_return=timing_return,
        residual=residual,
        sharpe_gross=sr_gross,
        sharpe_net=sr_net,
        cost_to_alpha_ratio=min(cost_alpha, 99.99),
    )


# ──────────────── Cost Elasticity Analysis ────────────────

@dataclass
class CostElasticityResult:
    """Result of cost elasticity analysis."""
    cost_multipliers: Tuple[float, ...]
    sharpe_at_cost: Tuple[float, ...]
    breakeven_multiplier: float  # Cost multiplier where Sharpe = 0 (0 if never positive, inf if costless)
    safety_margin: float  # How much costs can increase before Sharpe=0

    def __repr__(self) -> str:
        return (f"CostElasticity(breakeven={self.breakeven_multiplier:.1f}x, "
                f"safety_margin={self.safety_margin:.0%})")


def cost_elasticity_analysis(
    gross_returns: np.ndarray,
    cost_per_bar: np.ndarray,
    nav_series: np.ndarray,
    ann_factor: float = 252.0,
    multipliers: Optional[Sequence[float]] = None,
) -> CostElasticityResult:
    """Analyze how Sharpe degrades as costs increase.

    This is the CRITICAL missing piece in most quant frameworks.
    It answers: "If my cost assumptions are wrong by 2x, is the strategy
    still profitable?"

    Args:
        gross_returns: Returns BEFORE costs (per bar).
        cost_per_bar: Cost per bar (absolute, positive).
        nav_series: NAV series for computing cost ratios.
        ann_factor: Annualization factor.
        multipliers: Cost multipliers to test. Default: [0, 0.5, 1, 1.5, 2, 3, 5, 10].

    Returns:
        CostElasticityResult with Sharpe at each cost level and breakeven.
        The Sharpe ratio is zero exactly when the mean net return is, so the
        breakeven multiplier is mean(gross) / mean(cost) whether or not it
        lies inside ``multipliers``: 0 when the strategy loses money before
        costs, ``inf`` when it has no costs and a positive mean.
    """
    if multipliers is None:
        multipliers = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]

    gross_returns = np.asarray(gross_returns, dtype=np.float64)
    cost_per_bar = np.asarray(cost_per_bar, dtype=np.float64)
    nav_series = np.asarray(nav_series, dtype=np.float64)

    n = min(len(gross_returns), len(cost_per_bar), len(nav_series))
    if n < 20:
        return CostElasticityResult(
            cost_multipliers=tuple(multipliers),
            sharpe_at_cost=tuple([0.0] * len(multipliers)),
            breakeven_multiplier=0.0,
            safety_margin=0.0,
        )

    gross_returns = gross_returns[:n]
    cost_per_bar = cost_per_bar[:n]
    nav_series = nav_series[:n]

    # Compute cost-as-fraction-of-NAV per bar
    nav_safe = np.maximum(nav_series, 1.0)
    cost_frac = cost_per_bar / nav_safe

    sharpe_list = []
    for m in multipliers:
        net_ret = gross_returns - m * cost_frac
        valid = net_ret[np.isfinite(net_ret)]
        if len(valid) > 10:
            sr = _sharpe_ratio(valid, ann_factor)
        else:
            sr = 0.0
        sharpe_list.append(sr)

    ok = np.isfinite(gross_returns) & np.isfinite(cost_frac)
    mean_gross = float(np.mean(gross_returns[ok])) if ok.any() else 0.0
    mean_cost = float(np.mean(cost_frac[ok])) if ok.any() else 0.0
    if mean_gross <= 0:
        breakeven = 0.0
    elif mean_cost <= 0:
        breakeven = float('inf')
    else:
        breakeven = mean_gross / mean_cost

    safety = max(0.0, breakeven - 1.0)  # How much above 1x costs before breakeven

    return CostElasticityResult(
        cost_multipliers=tuple(multipliers),
        sharpe_at_cost=tuple(sharpe_list),
        breakeven_multiplier=breakeven,
        safety_margin=safety,
    )


# ──────────────── Additional Capabilities ────────────────


def detect_regime(returns: np.ndarray, n_regimes: int = 2, window: int = 60) -> Dict[str, Any]:
    """Simple volatility regime detection using rolling std percentiles."""
    if len(returns) < window * 2:
        return {"regime": "unknown", "n_regimes": 0, "vol_percentile": 0.5}
    import pandas as pd
    rolling_vol = pd.Series(returns).rolling(window).std().dropna().values
    percentile = float(np.searchsorted(np.sort(rolling_vol), rolling_vol[-1]) / len(rolling_vol))
    regime = "high_vol" if percentile > 0.67 else ("low_vol" if percentile < 0.33 else "normal")
    return {"regime": regime, "n_regimes": n_regimes, "vol_percentile": percentile, "rolling_vol": float(rolling_vol[-1])}


def rolling_beta(strategy_returns: np.ndarray, market_returns: np.ndarray, window: int = 60) -> np.ndarray:
    """Rolling beta of strategy vs market."""
    n = min(len(strategy_returns), len(market_returns))
    betas = np.full(n, np.nan)
    for i in range(window, n):
        s = strategy_returns[i-window:i]
        m = market_returns[i-window:i]
        cov = np.cov(s, m)[0, 1]
        var_m = np.var(m, ddof=1)
        betas[i] = cov / var_m if var_m > 1e-14 else 0.0
    return betas


def stationarity_test(returns: np.ndarray) -> Dict[str, Any]:
    """Dickey-Fuller test (with constant, no lagged differences) for stationarity."""
    n = len(returns)
    if n < 30:
        return {"stationary": True, "adf_stat": 0.0, "p_value": 1.0, "n_obs": n}
    # Simplified ADF: regress diff(y) on y_lag + constant. The t-statistic is
    # scale-free; standardising keeps tiny-valued series well conditioned.
    y = np.asarray(returns[:n], dtype=np.float64)
    scale = float(np.std(y))
    if np.isfinite(scale) and scale > 0:
        y = (y - y.mean()) / scale
    dy = np.diff(y)
    y_lag = y[:-1]
    # OLS: dy = a + b*y_lag + e
    X = np.column_stack([np.ones(len(y_lag)), y_lag])
    try:
        # Guard against ill-conditioned design matrix (causes matmul overflow)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            cond = np.linalg.cond(X.T @ X)
        if not np.isfinite(cond) or cond > 1e12:
            t_stat = -999.0
        else:
            beta = np.linalg.lstsq(X, dy, rcond=None)[0]
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                residuals = dy - X @ beta
            denom = np.sum((y_lag - y_lag.mean())**2)
            if denom < 1e-14:
                se = float('inf')
            else:
                se = np.sqrt(np.sum(residuals**2) / max(len(dy) - 2, 1) / denom)
            t_stat = beta[1] / se if np.isfinite(se) and se > 1e-14 else -999.0
    except Exception:
        t_stat = -999.0
    # ADF critical values (approximate): -3.43 (1%), -2.86 (5%), -2.57 (10%)
    stationary = t_stat < -2.86
    return {"stationary": stationary, "adf_stat": float(t_stat), "critical_5pct": -2.86, "n_obs": n}

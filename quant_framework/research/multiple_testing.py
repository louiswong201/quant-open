"""Multiple testing correction for quantitative research.

Prevents false alpha discovery when evaluating many strategies/parameters.
Without correction, testing 100 parameter sets at α=0.05 yields ~5 false positives.

Implements:
1. Bonferroni (FWER control — strictest)
2. Holm-Bonferroni (step-down FWER — less conservative)
3. Benjamini-Hochberg (FDR control — standard for quant research)
4. Benjamini-Yekutieli (FDR under arbitrary dependence)
5. Pre-registration framework (lock test plan before looking at data)

References:
- Benjamini & Hochberg (1995): "Controlling the False Discovery Rate"
- Harvey, Liu & Zhu (2016): "...and the Cross-Section of Expected Returns"
- Bailey & Lopez de Prado (2014): "The Deflated Sharpe Ratio"
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorrectedResult:
    """Result of a single test after multiple testing correction."""
    name: str           # Strategy/param identifier
    raw_p: float        # Original p-value
    adjusted_p: float   # Corrected p-value
    significant: bool   # True if adjusted_p < alpha
    method: str         # Correction method used
    rank: int = 0       # Rank among all tests (1 = smallest p)


@dataclass
class MultipleTestReport:
    """Complete multiple testing report."""
    method: str
    alpha: float
    n_tests: int
    n_significant: int
    n_rejected: int       # Same as n_significant for clarity
    fdr_estimate: float   # Estimated false discovery rate
    results: List[CorrectedResult]

    @property
    def significant_results(self) -> List[CorrectedResult]:
        return [r for r in self.results if r.significant]

    def summary(self) -> str:
        lines = [
            f"Multiple Testing Report ({self.method})",
            f"  Tests: {self.n_tests}, Significant: {self.n_significant}/{self.n_tests}",
            f"  FDR estimate: {self.fdr_estimate:.3f}",
            f"  Alpha: {self.alpha}",
        ]
        if self.significant_results:
            lines.append("  Significant results:")
            for r in self.significant_results[:10]:
                lines.append(f"    {r.name}: raw_p={r.raw_p:.4f} adj_p={r.adjusted_p:.4f}")
        return "\n".join(lines)


def bonferroni(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> MultipleTestReport:
    """Bonferroni correction (FWER control).

    Most conservative. adjusted_p = raw_p * n_tests.
    Use when ANY false positive is unacceptable.
    """
    m = len(p_values)
    results = []
    for name, p in p_values.items():
        adj_p = min(p * m, 1.0)
        results.append(CorrectedResult(
            name=name, raw_p=p, adjusted_p=adj_p,
            significant=adj_p < alpha, method="bonferroni",
        ))
    results.sort(key=lambda r: r.raw_p)
    for i, r in enumerate(results):
        results[i] = CorrectedResult(
            name=r.name, raw_p=r.raw_p, adjusted_p=r.adjusted_p,
            significant=r.significant, method=r.method, rank=i+1,
        )
    n_sig = sum(r.significant for r in results)
    return MultipleTestReport(
        method="bonferroni", alpha=alpha, n_tests=m,
        n_significant=n_sig, n_rejected=n_sig,
        fdr_estimate=0.0 if n_sig == 0 else alpha / m,
        results=results,
    )


def holm_bonferroni(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> MultipleTestReport:
    """Holm-Bonferroni step-down procedure (FWER control).

    Less conservative than Bonferroni. Rejects sequentially from
    smallest p-value until first non-rejection.
    """
    m = len(p_values)
    sorted_items = sorted(p_values.items(), key=lambda x: x[1])
    results = []
    rejected_so_far = True
    for i, (name, p) in enumerate(sorted_items):
        adj_p = min(p * (m - i), 1.0)
        # Enforce monotonicity: adj_p[i] >= adj_p[i-1]
        if results:
            adj_p = max(adj_p, results[-1].adjusted_p)
        sig = rejected_so_far and adj_p < alpha
        if not sig:
            rejected_so_far = False
        results.append(CorrectedResult(
            name=name, raw_p=p, adjusted_p=adj_p,
            significant=sig, method="holm", rank=i+1,
        ))
    n_sig = sum(r.significant for r in results)
    return MultipleTestReport(
        method="holm_bonferroni", alpha=alpha, n_tests=m,
        n_significant=n_sig, n_rejected=n_sig,
        fdr_estimate=0.0 if n_sig == 0 else min(alpha, n_sig / m),
        results=results,
    )


def benjamini_hochberg(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> MultipleTestReport:
    """Benjamini-Hochberg procedure (FDR control).

    Standard method for quant research. Controls the expected proportion
    of false discoveries among rejected hypotheses at level alpha.

    This is what you should use for parameter scanning.
    """
    m = len(p_values)
    sorted_items = sorted(p_values.items(), key=lambda x: x[1])

    # Step-up: find largest k where p_(k) <= k/m * alpha
    max_k = 0
    for k, (name, p) in enumerate(sorted_items, 1):
        if p <= (k / m) * alpha:
            max_k = k

    # Compute adjusted p-values (with monotonicity enforcement)
    adj_p_values = []
    for k, (name, p) in enumerate(sorted_items, 1):
        adj_p = min(p * m / k, 1.0)
        adj_p_values.append(adj_p)

    # Enforce monotonicity from right to left
    for i in range(len(adj_p_values) - 2, -1, -1):
        adj_p_values[i] = min(adj_p_values[i], adj_p_values[i + 1])

    results = []
    for i, (name, p) in enumerate(sorted_items):
        results.append(CorrectedResult(
            name=name, raw_p=p, adjusted_p=adj_p_values[i],
            significant=i < max_k, method="bh", rank=i+1,
        ))

    n_sig = sum(r.significant for r in results)
    fdr_est = (n_sig * alpha / m) if n_sig > 0 else 0.0
    return MultipleTestReport(
        method="benjamini_hochberg", alpha=alpha, n_tests=m,
        n_significant=n_sig, n_rejected=n_sig,
        fdr_estimate=min(fdr_est, 1.0),
        results=results,
    )


def benjamini_yekutieli(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> MultipleTestReport:
    """Benjamini-Yekutieli procedure (FDR under arbitrary dependence).

    Use when test statistics are correlated (e.g., overlapping parameter grids).
    More conservative than BH but valid without independence assumption.
    """
    m = len(p_values)
    # Harmonic number correction
    c_m = sum(1.0 / k for k in range(1, m + 1))
    adjusted_alpha = alpha / c_m

    # Apply BH with adjusted alpha
    return benjamini_hochberg(p_values, alpha=adjusted_alpha)


def harvey_liu_zhu_threshold(
    n_tests: int,
    significance: float = 0.05,
) -> float:
    """Harvey-Liu-Zhu (2016) t-statistic threshold for multiple testing.

    Given M strategy tests, returns the minimum |t-stat| for significance.
    Accounts for the fact that with M tests, conventional t>2.0 is insufficient.

    Returns:
        Minimum t-statistic threshold
    """
    if n_tests <= 1:
        return stats.norm.ppf(1 - significance / 2)

    # Expected max of M independent N(0,1) draws (Bonferroni approximation)
    # HLZ use: E[max(Z_1,...,Z_M)] ≈ sqrt(2 * log(M))
    t_threshold = np.sqrt(2 * np.log(n_tests))

    # Apply finite-sample correction (from HLZ eq. 11)
    euler_mascheroni = 0.5772156649
    correction = euler_mascheroni / (2 * t_threshold) + np.log(2) / (2 * t_threshold)
    t_threshold -= correction

    return max(t_threshold, stats.norm.ppf(1 - significance / 2))


@dataclass
class PreRegistration:
    """Pre-registration of a test plan (locks hypothesis before seeing data).

    Usage:
        plan = PreRegistration(
            hypotheses={"MACD_12_26_9": "Sharpe > 0", "RSI_14_30_70": "Sharpe > 0"},
            correction_method="benjamini_hochberg",
            alpha=0.05,
        )
        plan.freeze()  # After this, no new hypotheses can be added

        # ... run backtests ...

        plan.record_result("MACD_12_26_9", p_value=0.003)
        plan.record_result("RSI_14_30_70", p_value=0.12)

        report = plan.evaluate()
    """
    hypotheses: Dict[str, str]  # name -> description
    correction_method: str = "benjamini_hochberg"
    alpha: float = 0.05
    frozen: bool = False
    _results: Dict[str, float] = field(default_factory=dict)

    def freeze(self) -> None:
        """Lock the test plan. No more hypotheses can be added."""
        self.frozen = True
        logger.info("Pre-registration frozen: %d hypotheses", len(self.hypotheses))

    def record_result(self, name: str, p_value: float) -> None:
        """Record a test result."""
        if not self.frozen:
            raise RuntimeError("Must freeze() before recording results")
        if name not in self.hypotheses:
            raise ValueError(f"Hypothesis '{name}' not in pre-registered plan")
        self._results[name] = p_value

    def evaluate(self) -> MultipleTestReport:
        """Evaluate all recorded results with the pre-registered correction."""
        if not self.frozen:
            raise RuntimeError("Must freeze() before evaluation")
        missing = set(self.hypotheses) - set(self._results)
        if missing:
            logger.warning("Missing results for: %s (treating as p=1.0)", missing)
            for name in missing:
                self._results[name] = 1.0

        methods = {
            "bonferroni": bonferroni,
            "holm": holm_bonferroni,
            "benjamini_hochberg": benjamini_hochberg,
            "benjamini_yekutieli": benjamini_yekutieli,
        }
        fn = methods.get(self.correction_method, benjamini_hochberg)
        return fn(self._results, self.alpha)

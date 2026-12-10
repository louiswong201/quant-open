"""V4 Intelligent Strategy Research System.

Provides four engines backed by a persistent SQLite research database:

- **Monitor Engine** — daily health trends, regime detection, performance attribution
- **Optimize Engine** — Bayesian parameter updates, composite gate scoring, champion/challenger
- **Portfolio Engine** — correlation analysis, weight optimization, portfolio-level metrics
- **Discover Engine** — internal variant mining, market anomaly scanning, external research
"""

from .database import ResearchDB
from .monitor import run_monitor, regime_probabilities, compute_health_metrics
from .optimizer import (
    run_optimizer,
    bayesian_param_update,
    composite_gate_score,
    param_neighborhood_stability,
)
from .portfolio import (
    run_portfolio_analysis,
    compute_correlation_matrix,
    optimize_weights,
    optimize_weights_mvo,
    optimize_weights_risk_parity,
    portfolio_metrics,
)
from .discover import (
    run_discover,
    discover_variants,
    scan_anomalies,
    scan_external_research,
)
from .factor_screener import FactorScreener, FactorReport, ScreeningResult
from .experiment_tracker import ExperimentTracker
from .multiple_testing import (
    bonferroni,
    holm_bonferroni,
    benjamini_hochberg,
    benjamini_yekutieli,
    harvey_liu_zhu_threshold,
    PreRegistration,
    CorrectedResult,
    MultipleTestReport,
)
from .validation import (
    validate_strategy,
    deflated_sharpe_ratio,
    walk_forward_optimization,
    stationary_bootstrap_test,
    permutation_test,
    minimum_track_record_length,
    minimum_backtest_length,
    hansens_spa_test,
    combinatorial_purged_cv,
    probability_of_backtest_overfitting,
    DSRResult,
    WFOResult,
    PermutationResult,
    SPAResult,
    PBOResult,
    ValidationReport,
)

__all__ = [
    "ResearchDB",
    "run_monitor",
    "regime_probabilities",
    "compute_health_metrics",
    "run_optimizer",
    "bayesian_param_update",
    "composite_gate_score",
    "param_neighborhood_stability",
    "run_portfolio_analysis",
    "compute_correlation_matrix",
    "optimize_weights",
    "portfolio_metrics",
    "run_discover",
    "discover_variants",
    "scan_anomalies",
    "scan_external_research",
    # validation module
    "validate_strategy",
    "deflated_sharpe_ratio",
    "walk_forward_optimization",
    "stationary_bootstrap_test",
    "permutation_test",
    "minimum_track_record_length",
    "minimum_backtest_length",
    "DSRResult",
    "WFOResult",
    "PermutationResult",
    "SPAResult",
    "ValidationReport",
    "hansens_spa_test",
    "combinatorial_purged_cv",
    "probability_of_backtest_overfitting",
    "PBOResult",
    # factor screening
    "FactorScreener",
    "FactorReport",
    "ScreeningResult",
    # experiment tracking
    "ExperimentTracker",
    # multiple testing correction
    "bonferroni",
    "holm_bonferroni",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "harvey_liu_zhu_threshold",
    "PreRegistration",
    "CorrectedResult",
    "MultipleTestReport",
]

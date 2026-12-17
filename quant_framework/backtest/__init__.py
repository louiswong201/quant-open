"""
Backtest module — unified public API for all backtesting needs.

Public API:
    backtest(strategy, params, data, config)        — single strategy → instant result
    optimize(data, config, ...)                     — find best with anti-overfitting
    backtest_portfolio(allocations, data, config)    — multi-asset portfolio backtest
    backtest_multi_tf(tf_configs, tf_data, config)   — multi-timeframe fusion backtest
    run_cpcv_scan(symbols, data, config, ...)        — CPCV anti-overfitting scan
"""

from __future__ import annotations

from ..platform_config import configure as _configure_platform, check_numba_cache
_configure_platform()

from .config import BacktestConfig

if not check_numba_cache():
    from ..warmup import warmup_if_needed as _warmup_if_needed
    _warmup_if_needed()

# ── Kernel API ────────────────────────────────────────────────────────
from .kernels import (
    DEFAULT_PARAM_GRIDS,
    KERNEL_NAMES,
    KERNEL_REGISTRY,
    KernelResult,
    DetailedKernelResult,
    _equity_from_fused_positions,
    config_to_kernel_costs,
    eval_kernel,
    eval_kernel_detailed,
    eval_kernel_position,
    eval_kernel_position_array,
    eval_kernel_position_series,
    run_kernel,
    run_kernel_detailed,
    scan_all_kernels,
)

# ── Robust scan / CPCV ───────────────────────────────────────────────
from .robust_scan import (
    CPCVResult,
    DEFAULT_EVAL_START_FRAC,
    RobustScanResult,
    SelectionEvalSplit,
    run_cpcv_scan,
    run_robust_scan,
    split_selection_eval_windows,
    truncate_data_to_frac,
)

# ── Internal modules (importable, not in __all__) ─────────────────────
from .backtest_engine import BacktestEngine
from .bias_detector import BiasDetector, BiasReport
from .fill_simulator import CostModelFillSimulator
from .manifest import build_run_manifest
from .order_manager import DefaultOrderManager
from .portfolio import PortfolioTracker
from .protocols import BarData, Fill, Order, OrderSide, OrderStatus, OrderType
from .robust import run_robust_backtest
from .py_scanner import PyScanResult, scan_py_strategy, build_param_grid
from .robust_pipeline import RobustResult, robust_backtest, robust_scan
from .tca import TCAReport, TransactionCostAnalyzer
from .covariance import ledoit_wolf_shrinkage, oracle_approximating_shrinkage
from .portfolio_construction import PortfolioConstructor, RebalanceCalendar

# ── Convenience API (backtest, optimize, portfolio, multi-TF) ─────────
from .api import (
    BacktestResult,
    BestStrategy,
    OptimizeResult,
    PortfolioResult,
    backtest,
    optimize,
    backtest_portfolio,
)
from .multi_tf import (
    FUSION_MODES,
    MultiTFBacktestResult,
    backtest_multi_tf,
)

__all__ = [
    # User-facing API
    "backtest",
    "optimize",
    "backtest_portfolio",
    "backtest_multi_tf",
    "BacktestConfig",
    "BacktestResult",
    "OptimizeResult",
    "BestStrategy",
    "PortfolioResult",
    "MultiTFBacktestResult",
    "FUSION_MODES",
    # CPCV / selection-eval windows
    "run_cpcv_scan",
    "run_robust_scan",
    "CPCVResult",
    "RobustScanResult",
    "SelectionEvalSplit",
    "DEFAULT_EVAL_START_FRAC",
    "split_selection_eval_windows",
    "truncate_data_to_frac",
    # Detailed kernel API
    "DetailedKernelResult",
    "run_kernel_detailed",
    # Reference data
    "DEFAULT_PARAM_GRIDS",
    "KERNEL_NAMES",
    # Python strategy scanner
    "PyScanResult",
    "scan_py_strategy",
    "build_param_grid",
    # Robust pipeline
    "RobustResult",
    "robust_backtest",
    "robust_scan",
]

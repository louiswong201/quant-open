"""Robust backtest pipeline with mandatory out-of-sample validation.

Every backtest result includes:
1. In-sample fit (training period)
2. Out-of-sample test (holdout period)
3. Walk-forward validation
4. Permutation test significance
5. Buy-and-hold benchmark comparison
6. Minimum trade count filter
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .rust_engine import backtest as rust_backtest, scan as rust_scan
from .kernel_common import config_to_kernel_costs
from ..research.validation import (
    deflated_sharpe_ratio,
    permutation_test,
    walk_forward_optimization,
)
from ..analysis.performance import sharpe_ratio, max_drawdown, annual_return, total_return

logger = logging.getLogger(__name__)


@dataclass
class RobustResult:
    """Complete robust backtest result."""
    strategy: str
    params: tuple
    # In-sample metrics
    is_ret: float = 0.0
    is_sharpe: float = 0.0
    is_max_dd: float = 0.0
    is_trades: int = 0
    # Out-of-sample metrics
    oos_ret: float = 0.0
    oos_sharpe: float = 0.0
    oos_max_dd: float = 0.0
    oos_trades: int = 0
    # Benchmark
    bnh_ret: float = 0.0
    bnh_sharpe: float = 0.0
    excess_ret: float = 0.0  # strategy - B&H
    # Statistical tests
    dsr_p_value: float = 1.0
    perm_p_value: float = 1.0
    wfo_oos_sharpe: float = 0.0
    wfo_is_ratio: float = 0.0
    # Quality flags
    min_trades_met: bool = False
    oos_positive: bool = False
    statistically_significant: bool = False
    verdict: str = "FAIL"


def robust_backtest(
    strategy: str,
    params: tuple,
    data: pd.DataFrame,
    config: Optional[BacktestConfig] = None,
    *,
    train_ratio: float = 0.7,
    min_trades: int = 20,
    n_permutations: int = 500,
    significance: float = 0.05,
) -> RobustResult:
    """Run a complete robust backtest with in-sample/out-of-sample split.

    Args:
        strategy: Strategy name (Rust kernel)
        params: Parameter tuple
        data: Full DataFrame with OHLCV
        config: BacktestConfig
        train_ratio: Fraction for in-sample (default 70%)
        min_trades: Minimum trades to be considered valid
        n_permutations: Permutations for significance test
        significance: p-value threshold

    Returns:
        RobustResult with full validation metrics
    """
    if config is None:
        config = BacktestConfig.crypto()

    result = RobustResult(strategy=strategy, params=params)
    n = len(data)
    split = int(n * train_ratio)

    train_data = data.iloc[:split].copy()
    test_data = data.iloc[split:].copy()
    ann = config.bars_per_year

    # 1. In-sample backtest
    is_bt = rust_backtest(strategy, params, train_data, config, detailed=True)
    result.is_ret = is_bt.ret_pct
    result.is_sharpe = is_bt.sharpe
    result.is_trades = is_bt.n_trades
    result.is_max_dd = is_bt.max_dd_pct

    # 2. Out-of-sample backtest
    oos_bt = rust_backtest(strategy, params, test_data, config, detailed=True)
    result.oos_ret = oos_bt.ret_pct
    result.oos_sharpe = oos_bt.sharpe
    result.oos_trades = oos_bt.n_trades
    result.oos_max_dd = oos_bt.max_dd_pct

    # 3. Buy-and-hold benchmark (on OOS period)
    oos_close = test_data['close'].values
    bnh_ret = (oos_close[-1] / oos_close[0] - 1) * 100
    bnh_rets = np.diff(oos_close) / np.maximum(oos_close[:-1], 1e-10)
    bnh_sharpe = float(np.mean(bnh_rets) / max(np.std(bnh_rets, ddof=1), 1e-10) * np.sqrt(ann))
    result.bnh_ret = bnh_ret
    result.bnh_sharpe = bnh_sharpe
    result.excess_ret = result.oos_ret - bnh_ret

    # 4. Statistical tests (on full-sample returns)
    full_bt = rust_backtest(strategy, params, data, config, detailed=True)
    eq = full_bt.equity
    full_rets = np.diff(eq) / np.maximum(eq[:-1], 1e-10)
    full_rets = full_rets[np.isfinite(full_rets)]

    if len(full_rets) > 50:
        try:
            dsr = deflated_sharpe_ratio(full_rets, n_trials=max(50, len(params)*10), ann_factor=ann)
            result.dsr_p_value = dsr.p_value
        except Exception:
            pass

        try:
            perm = permutation_test(full_rets, n_permutations=n_permutations, ann_factor=ann)
            result.perm_p_value = perm.p_value
        except Exception:
            pass

        try:
            wfo = walk_forward_optimization(full_rets, n_folds=5, train_ratio=0.6, ann_factor=ann)
            result.wfo_oos_sharpe = wfo.oos_mean_sharpe
            result.wfo_is_ratio = wfo.is_ratio
        except Exception:
            pass

    # 5. Verdict
    result.min_trades_met = result.oos_trades >= min_trades
    result.oos_positive = result.oos_sharpe > 0
    result.statistically_significant = result.perm_p_value < significance

    if (result.min_trades_met and result.oos_positive and
        result.statistically_significant and result.oos_sharpe > 0.3):
        result.verdict = "PASS"
    elif result.min_trades_met and result.oos_positive:
        result.verdict = "WEAK"
    else:
        result.verdict = "FAIL"

    return result


def robust_scan(
    strategy: str,
    data: pd.DataFrame,
    config: Optional[BacktestConfig] = None,
    *,
    param_grid: Optional[List[tuple]] = None,
    train_ratio: float = 0.7,
    top_k: int = 5,
    min_trades: int = 20,
) -> List[RobustResult]:
    """Scan parameters with mandatory OOS validation.

    1. Run full scan on training data
    2. Take top-K by in-sample Sharpe
    3. Validate each on out-of-sample data
    4. Return ranked by OOS Sharpe
    """
    if config is None:
        config = BacktestConfig.crypto()

    n = len(data)
    split = int(n * train_ratio)
    train_data = data.iloc[:split].copy()

    # Phase 1: Scan on training data
    sr = rust_scan(strategy, train_data, config, param_grid=param_grid)

    if sr.count == 0:
        return []

    # We need to get top-K results, not just the best
    # Run individual backtests for each grid combo on training data, pick top-K
    from .kernels import DEFAULT_PARAM_GRIDS
    grid = param_grid or DEFAULT_PARAM_GRIDS.get(strategy, [])

    if not grid:
        return []

    # Score all combos on training data
    scored = []
    for params in grid:
        try:
            bt = rust_backtest(strategy, params, train_data, config, detailed=True)
            if bt.n_trades >= min_trades:
                scored.append((params, bt.sharpe, bt.ret_pct))
        except Exception:
            continue

    scored.sort(key=lambda x: x[1], reverse=True)
    top_params = scored[:top_k]

    # Phase 2: Validate each on full data (with OOS split)
    results = []
    for params, is_sharpe, is_ret in top_params:
        r = robust_backtest(strategy, params, data, config,
                           train_ratio=train_ratio, min_trades=min_trades)
        results.append(r)

    # Sort by OOS Sharpe
    results.sort(key=lambda r: r.oos_sharpe, reverse=True)
    return results

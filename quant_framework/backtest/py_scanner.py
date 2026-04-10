"""Parameter scanner for Python BaseStrategy subclasses.

Provides grid search capability for strategies that don't have Rust kernel
equivalents (e.g., AdaptiveRegimeEnsemble, LorentzianClassification, etc.).
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from ..strategy.base_strategy import BaseStrategy
from .config import BacktestConfig
from .backtest_engine import BacktestEngine

logger = logging.getLogger(__name__)


@dataclass
class PyScanResult:
    """Result from a Python strategy parameter scan."""
    strategy_name: str
    best_params: dict
    best_sharpe: float
    best_ret: float
    best_dd: float
    best_trades: int
    total_combos: int
    results: List[dict]  # All results sorted by sharpe
    elapsed_seconds: float


def scan_py_strategy(
    strategy_class: Type[BaseStrategy],
    param_grid: List[dict],
    data: pd.DataFrame,
    config: Optional[BacktestConfig] = None,
    *,
    min_trades: int = 20,
    metric: str = "sharpe",
    n_workers: int = 1,
) -> PyScanResult:
    """Scan a parameter grid for a Python BaseStrategy subclass.

    Args:
        strategy_class: The strategy class to instantiate
        param_grid: List of param dicts, e.g. [{"short_window": 5, "long_window": 20}, ...]
        data: DataFrame with OHLCV data
        config: BacktestConfig (defaults to crypto)
        min_trades: Minimum trades for result to be valid
        metric: Ranking metric ("sharpe", "ret_dd", "calmar")
        n_workers: Parallel workers (1 = sequential)

    Returns:
        PyScanResult with best params and all results
    """
    if config is None:
        config = BacktestConfig.crypto()

    t0 = time.time()
    all_results = []

    for params in param_grid:
        try:
            strategy = strategy_class(**params)
            engine = BacktestEngine(config=config)
            result = engine.run(strategy, data)

            # Extract metrics
            equity = np.array(result.get("portfolio_values", [1.0]))
            n_trades = result.get("num_trades", 0)

            if n_trades < min_trades or len(equity) < 10:
                continue

            returns = np.diff(equity) / np.maximum(equity[:-1], 1e-10)
            returns = returns[np.isfinite(returns)]

            if len(returns) < 10:
                continue

            mu = np.mean(returns)
            sigma = np.std(returns, ddof=1)
            sharpe = float(mu / sigma * np.sqrt(config.bars_per_year)) if sigma > 0 else 0.0

            total_ret = (equity[-1] / equity[0] - 1) * 100

            peak = np.maximum.accumulate(equity)
            dd = np.min((equity - peak) / np.maximum(peak, 1e-10)) * 100
            max_dd = abs(dd)

            ret_dd = total_ret / max_dd if max_dd > 1 else 0.0

            all_results.append({
                "params": params,
                "sharpe": sharpe,
                "ret": total_ret,
                "dd": max_dd,
                "trades": n_trades,
                "ret_dd": ret_dd,
            })
        except Exception as exc:
            logger.debug("Param combo failed: %s — %s", params, exc)
            continue

    # Sort by chosen metric
    if metric == "ret_dd":
        all_results.sort(key=lambda x: x.get("ret_dd", 0), reverse=True)
    elif metric == "calmar":
        all_results.sort(key=lambda x: x.get("ret", 0) / max(x.get("dd", 100), 1), reverse=True)
    else:
        all_results.sort(key=lambda x: x.get("sharpe", -999), reverse=True)

    elapsed = time.time() - t0

    if not all_results:
        return PyScanResult(
            strategy_name=strategy_class.__name__,
            best_params={}, best_sharpe=0.0, best_ret=0.0,
            best_dd=0.0, best_trades=0, total_combos=len(param_grid),
            results=[], elapsed_seconds=elapsed,
        )

    best = all_results[0]
    return PyScanResult(
        strategy_name=strategy_class.__name__,
        best_params=best["params"],
        best_sharpe=best["sharpe"],
        best_ret=best["ret"],
        best_dd=best["dd"],
        best_trades=best["trades"],
        total_combos=len(param_grid),
        results=all_results,
        elapsed_seconds=elapsed,
    )


def build_param_grid(**param_ranges) -> List[dict]:
    """Build a parameter grid from named ranges.

    Example:
        grid = build_param_grid(
            short_window=[5, 10, 20],
            long_window=[20, 50, 100],
        )
        # Returns: [{"short_window": 5, "long_window": 20}, ...]
    """
    import itertools
    keys = list(param_ranges.keys())
    values = list(param_ranges.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]

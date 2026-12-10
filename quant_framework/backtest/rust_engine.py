"""Unified Python interface to the Rust compute engine.

This is the single entry point for all strategy operations:
  - backtest: run a strategy on historical data
  - scan: parameter grid search with rayon parallelism
  - live_signal: get current position for live trading
  - quick_backtest: one-liner for research notebooks

All execution goes through Rust's execute_signals() — one path, one truth.
Rust-native strategies produce the targets of their coupled kernel under the
same costs, so executing them reproduces ``kernels.eval_kernel`` exactly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .config import BacktestConfig
from .kernel_common import config_to_kernel_costs
from .strategies._registry import get as _get_strategy, is_rust, list_all

_logger = logging.getLogger(__name__)

# ── Import Rust quant_core ──────────────────────────────────────────

def _import_quant_core():
    """Import quant_core with robust path resolution."""
    import sys, os, importlib
    # Try direct import first
    try:
        import quant_core
        return quant_core
    except ImportError:
        pass
    # Try from quant_framework/ directory (where quant_core.so lives)
    for candidate in [
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..')),
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')),
    ]:
        if os.path.exists(os.path.join(candidate, 'quant_core.so')) or \
           os.path.exists(os.path.join(candidate, 'quant_core.dylib')):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            try:
                return importlib.import_module('quant_core')
            except ImportError:
                continue
    return None

_qc = _import_quant_core()
if _qc is not None:
    _rust_scan = _qc.scan_strategy_py
    _rust_execute = _qc.execute_signals_py
    _rust_execute_detailed = _qc.execute_signals_detailed_py
    _rust_generate_signals = _qc.generate_signals_v2
    _rust_live_signal = _qc.live_signal
    _HAS_RUST = True
else:
    _HAS_RUST = False
    _logger.warning("quant_core not available — Rust engine disabled")


# ── Result types ────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    """Result from a single backtest."""
    ret_pct: float
    max_dd_pct: float
    n_trades: int
    equity: Optional[np.ndarray] = None
    positions: Optional[np.ndarray] = None
    sharpe: float = 0.0

    def __repr__(self):
        return (f"BacktestResult(ret={self.ret_pct:+.2f}% dd={self.max_dd_pct:.2f}% "
                f"trades={self.n_trades} sharpe={self.sharpe:.2f})")


@dataclass
class ScanResult:
    """Result from a parameter scan."""
    best_idx: int
    best_score: float
    best_ret: float
    best_dd: float
    best_nt: int
    count: int
    best_params: Optional[tuple] = None

    def __repr__(self):
        return (f"ScanResult(best={self.best_params} ret={self.best_ret:+.2f}% "
                f"dd={self.best_dd:.2f}% trades={self.best_nt} "
                f"score={self.best_score:.2f} [{self.count} combos])")


# ── Data preparation ────────────────────────────────────────────────

def _prepare_arrays(data) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accept DataFrame or dict, return (c, o, h, l) as contiguous float64."""
    import pandas as pd
    if isinstance(data, pd.DataFrame):
        c = np.ascontiguousarray(data["close"].values, dtype=np.float64)
        o = np.ascontiguousarray(data["open"].values, dtype=np.float64) if "open" in data.columns else c.copy()
        h = np.ascontiguousarray(data["high"].values, dtype=np.float64) if "high" in data.columns else c.copy()
        l = np.ascontiguousarray(data["low"].values, dtype=np.float64) if "low" in data.columns else c.copy()
        return c, o, h, l
    if isinstance(data, dict):
        c = np.ascontiguousarray(data.get("close", data.get("c")), dtype=np.float64)
        o = np.ascontiguousarray(data.get("open", data.get("o", c)), dtype=np.float64)
        h = np.ascontiguousarray(data.get("high", data.get("h", c)), dtype=np.float64)
        l = np.ascontiguousarray(data.get("low", data.get("l", c)), dtype=np.float64)
        return c, o, h, l
    raise TypeError(f"data must be DataFrame or dict, got {type(data)}")


_COST_KEYS = ("sb", "ss", "cm", "lev", "dc", "dc_short", "sl", "pfrac", "sl_slip")


def _costs(config: Optional[BacktestConfig] = None) -> Dict[str, float]:
    """Convert BacktestConfig to the cost keyword arguments Rust expects."""
    if config is None:
        config = BacktestConfig.crypto()
    co = config_to_kernel_costs(config)
    return {k: co[k] for k in _COST_KEYS}


# ── Core API ────────────────────────────────────────────────────────

def backtest(
    name: str,
    params: Union[tuple, list],
    data,
    config: Optional[BacktestConfig] = None,
    *,
    detailed: bool = True,
) -> BacktestResult:
    """Run a strategy backtest through the Rust engine.

    Works for both Rust-native and Python-registered strategies.

    Args:
        name: Strategy name (e.g., "RSI", "MyML")
        params: Parameter tuple
        data: DataFrame or dict with OHLC data
        config: Cost/leverage config (defaults to crypto)
        detailed: If True, return equity curve and positions
    """
    c, o, h, l = _prepare_arrays(data)
    costs = _costs(config)
    params_list = list(float(p) for p in params)

    # Generate signals
    entry = _get_strategy(name)
    if entry is None:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list_all()}")
    spec, signal_fn = entry

    if spec.is_rust and _HAS_RUST:
        signals = np.array(_rust_generate_signals(name, params_list, c, o, h, l, **costs))
    elif signal_fn is not None:
        signals = signal_fn(c, o, h, l, tuple(params_list))
        if not isinstance(signals, np.ndarray) or signals.dtype != np.int8:
            signals = np.asarray(signals, dtype=np.int8)
    else:
        raise RuntimeError(f"Strategy '{name}' is Rust-only but quant_core not available")

    # Execute through Rust
    if detailed and _HAS_RUST:
        eq_arr, ret, dd, nt, pos_arr = _rust_execute_detailed(
            signals, c, o, h, l, **costs)
        eq = np.array(eq_arr)
        pos = np.array(pos_arr)
        bpy = getattr(config or BacktestConfig.crypto(), "bars_per_year", 252.0)
        bar_rets = np.diff(eq) / np.maximum(eq[:-1], 1e-10)
        sharpe = 0.0
        if len(bar_rets) > 1:
            mu, sigma = np.mean(bar_rets), np.std(bar_rets, ddof=1)
            if sigma > 0:
                sharpe = float(mu / sigma * np.sqrt(bpy))
        return BacktestResult(ret, dd, nt, eq, pos, sharpe)
    elif _HAS_RUST:
        ret, dd, nt = _rust_execute(signals, c, o, h, l, **costs)
        return BacktestResult(ret, dd, nt)
    else:
        raise RuntimeError("quant_core not available for execution")


def scan(
    name: str,
    data,
    config: Optional[BacktestConfig] = None,
    *,
    param_grid: Optional[List[tuple]] = None,
) -> ScanResult:
    """Scan a parameter grid for the best strategy parameters.

    Rust strategies use rayon parallel scanning.
    Python strategies use the Rust execution engine per combo.

    Args:
        name: Strategy name
        data: DataFrame or dict with OHLC data
        config: Cost/leverage config
        param_grid: Custom grid. If None, uses strategy's default grid.
    """
    c, o, h, l = _prepare_arrays(data)
    costs = _costs(config)

    entry = _get_strategy(name)
    if entry is None:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list_all()}")
    spec, signal_fn = entry

    if param_grid is None:
        param_grid = spec.build_param_grid()

    grid_as_lists = [list(float(x) for x in p) for p in param_grid]

    if spec.is_rust and _HAS_RUST:
        # Full Rust path: rayon parallel
        bi, bs, br, bd, bnt, cnt = _rust_scan(
            name, grid_as_lists, c, o, h, l, **costs)
        best_params = tuple(param_grid[bi]) if bi < len(param_grid) else None
        return ScanResult(bi, bs, br, bd, bnt, cnt, best_params)
    elif signal_fn is not None and _HAS_RUST:
        # Python signal + Rust execute
        best_idx, best_score = 0, -1e18
        best_ret, best_dd, best_nt = 0.0, 0.0, 0
        for k, params in enumerate(param_grid):
            signals = signal_fn(c, o, h, l, tuple(float(x) for x in params))
            if not isinstance(signals, np.ndarray) or signals.dtype != np.int8:
                signals = np.asarray(signals, dtype=np.int8)
            ret, dd, nt = _rust_execute(signals, c, o, h, l, **costs)
            s = ret / max(dd, 1.0) * (min(nt, 20) / 20.0)
            if s > best_score:
                best_idx, best_score = k, s
                best_ret, best_dd, best_nt = ret, dd, nt
        best_params = tuple(param_grid[best_idx])
        return ScanResult(best_idx, best_score, best_ret, best_dd,
                          best_nt, len(param_grid), best_params)
    else:
        raise RuntimeError(f"Cannot scan '{name}': no signal function and no Rust")


def live_signal(
    name: str,
    params: Union[tuple, list],
    window,
    config: Optional[BacktestConfig] = None,
) -> int:
    """Get the current target position for live trading.

    The target decided at the window's last close — the position ``backtest``
    with the same ``config`` (default: crypto) holds from the next open.

    Returns: +1 (long), -1 (short), 0 (flat)
    """
    c, o, h, l = _prepare_arrays(window)
    params_list = [float(p) for p in params]

    entry = _get_strategy(name)
    if entry is None:
        raise ValueError(f"Unknown strategy '{name}'")
    spec, signal_fn = entry

    if spec.is_rust and _HAS_RUST:
        return int(_rust_live_signal(name, params_list, c, o, h, l, **_costs(config)))
    elif signal_fn is not None:
        signals = signal_fn(c, o, h, l, tuple(params_list))
        return int(signals[-1]) if len(signals) > 0 else 0
    else:
        raise RuntimeError(f"Strategy '{name}' not available")


def quick_backtest(
    signal_fn: Callable,
    data,
    params: Union[tuple, list] = (),
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """One-liner backtest for research notebooks. No registration needed.

    Usage:
        def my_signal(c, o, h, l, params):
            signals = np.zeros(len(c), dtype=np.int8)
            for i in range(20, len(c)):
                if c[i] > c[i-20]: signals[i] = 1
            return signals

        result = quick_backtest(my_signal, data, params=(20,))
    """
    c, o, h, l = _prepare_arrays(data)
    costs = _costs(config)

    signals = signal_fn(c, o, h, l, tuple(float(p) for p in params))
    if not isinstance(signals, np.ndarray) or signals.dtype != np.int8:
        signals = np.asarray(signals, dtype=np.int8)

    if _HAS_RUST:
        eq_arr, ret, dd, nt, pos_arr = _rust_execute_detailed(
            signals, c, o, h, l, **costs)
        eq = np.array(eq_arr)
        bpy = getattr(config or BacktestConfig.crypto(), "bars_per_year", 252.0)
        bar_rets = np.diff(eq) / np.maximum(eq[:-1], 1e-10)
        sharpe = 0.0
        if len(bar_rets) > 1:
            mu, sigma = np.mean(bar_rets), np.std(bar_rets, ddof=1)
            if sigma > 0:
                sharpe = float(mu / sigma * np.sqrt(bpy))
        return BacktestResult(ret, dd, nt, eq, np.array(pos_arr), sharpe)
    else:
        raise RuntimeError("quant_core not available")

"""
Rust kernel backtest system — all strategy kernels run via quant_core Rust extension.

All 18 long/short leveraged strategy kernels are implemented in the quant_core
Rust crate.  This module provides the Python dispatch/API layer that translates
BacktestConfig into kernel cost parameters and delegates to Rust.

Public API
----------
KERNEL_REGISTRY : dict[str, str]
    Maps strategy name -> strategy name (kept for backward compat).
KERNEL_NAMES : list[str]
    All 18 strategy names.
DEFAULT_PARAM_GRIDS : dict[str, list[tuple]]
    Default parameter grids for each strategy.
KernelResult, DetailedKernelResult : dataclass
    Result containers.
run_kernel(name, params, c, o, h, l, config) -> KernelResult
    Run a single kernel with BacktestConfig translation.
run_kernel_detailed(name, params, c, o, h, l, config) -> DetailedKernelResult
    Run a kernel and return rich results with equity curve and risk metrics.
eval_kernel, eval_kernel_detailed, eval_kernel_precomp
    Low-level dispatch to Rust kernels.
eval_kernel_targets, eval_kernel_target
    Target positions decided at each bar's close (held from the next open);
    the value live trading must act on.
eval_kernel_position, eval_kernel_position_array, eval_kernel_position_series
    Executed positions (one bar behind the targets).
KERNEL_PARAM_NAMES : dict[str, tuple[str, ...]]
    Parameter names of each kernel, in kernel argument order.
resolve_kernel_params(name, params=None, defaults=None) -> tuple
    Validated kernel tuple from defaults, a tuple/list or a name-keyed dict.
scan_all_kernels(c, o, h, l, config, ...) -> dict[str, dict]
    Rust-parallel 18-strategy parameter grid scan.
config_to_kernel_costs
    Re-exported from kernel_common.

Every function here runs the single coupled Rust kernel of a strategy, so
returns, equity curves, positions, targets and scans always agree.  Cost
arguments after ``dc`` (``dc_short``, ``sl``, ``pfrac``, ``sl_slip``) are
keyword-only.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

def _import_quant_core():
    """Import quant_core with robust path resolution."""
    import sys, importlib
    try:
        return importlib.import_module('quant_core')
    except ImportError:
        pass
    # quant_core.so may live in quant_framework/ directory
    for candidate in [
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..')),
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')),
    ]:
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
        try:
            return importlib.import_module('quant_core')
        except ImportError:
            continue
    return None

_qc = _import_quant_core()
if _qc is not None:
    _rust_eval_kernel = _qc.eval_kernel
    _rust_generate_signals = getattr(_qc, 'generate_signals_v2', None)
    _rust_generate_targets = getattr(_qc, 'generate_signals', None)
    _rust_execute_detailed = getattr(_qc, 'execute_signals_detailed_py', None)
    _rust_eval_kernel_detailed = getattr(_qc, 'eval_kernel_detailed_py', None)
    _rust_scan_strategy = getattr(_qc, 'scan_strategy_py', None)
    _rust_list_strategies = getattr(_qc, 'list_strategies', None)
    _USE_RUST = True
else:
    _USE_RUST = False

if not _USE_RUST:
    logging.getLogger(__name__).critical(
        "quant_core Rust extension not found. All kernel operations will fail. "
        "Install with: cd rust && maturin develop --release"
    )

from .config import BacktestConfig
from .kernel_common import (
    validate_ohlc,
    _score,
    config_to_kernel_costs,
    # Re-exported for robust_scan.py and other consumers
    _ema, _rolling_mean, _rolling_std, _atr, _rsi_wilder,
    precompute_up_prefix, _rolling_max_1d, _rolling_min_1d,
    precompute_sparse_ma, precompute_sparse_ema, precompute_sparse_rsi,
    precompute_sparse_rolling_max, precompute_sparse_rolling_min,
    precompute_sparse_rolling_std, precompute_sparse_rolling_vol,
    _equity_from_fused_positions,
    POSITION_FRAC,
)

_logger = logging.getLogger(__name__)

_RUST_REQUIRED_MSG = (
    "quant_core Rust extension required. "
    "Install with: cd rust && maturin develop --release"
)


# =====================================================================
#  Strategy registry
# =====================================================================

KERNEL_NAMES: List[str] = [
    "MA", "RSI", "MACD", "Drift", "RAMOM", "Turtle",
    "Bollinger", "Keltner", "MultiFactor", "VolRegime",
    "MESA", "KAMA", "Donchian", "ZScore", "MomBreak",
    "RegimeEMA", "DualMom", "Consensus",
]

# Backward-compat: maps name -> name (previously mapped to Python kernel fns).
KERNEL_REGISTRY: Dict[str, str] = {n: n for n in KERNEL_NAMES}

KERNEL_PARAM_NAMES: Dict[str, Tuple[str, ...]] = (
    {n: tuple(_qc.kernel_param_names(n)) for n in KERNEL_NAMES} if _USE_RUST else {}
)

# Other dict keys accepted for a kernel parameter: the strategy registry's labels
# and the keys earlier KernelAdapter versions mapped onto the same slot.  The
# registry and docs label MomBreak's ATR period / ATR trail slots hold_p and
# exit_mult.
KERNEL_PARAM_ALIASES: Dict[str, Dict[str, str]] = {
    "MA": {"ma_short": "short", "ma_long": "long"},
    "RSI": {"rsi_period": "period", "os": "oversold", "ob": "overbought"},
    "MACD": {},
    "Drift": {"threshold": "drift_threshold", "hold_p": "hold_period"},
    "RAMOM": {"mom_p": "mom_period", "vol_p": "vol_period"},
    "Turtle": {"entry_p": "entry_period", "exit_p": "exit_period", "atr_p": "atr_period"},
    "Bollinger": {"bb_period": "period", "bb_std": "num_std"},
    "Keltner": {"ema_p": "ema_period", "atr_p": "atr_period"},
    "MultiFactor": {"rsi_p": "rsi_period", "mom_p": "mom_period", "vol_p": "vol_period",
                    "long_thr": "long_thresh", "short_thr": "short_thresh"},
    "VolRegime": {"atr_p": "atr_period", "vol_thr": "vol_threshold",
                  "rsi_os": "rsi_oversold", "rsi_ob": "rsi_overbought"},
    "MESA": {},
    "KAMA": {"period": "er_period", "atr_p": "atr_period"},
    "Donchian": {"entry_p": "entry_period", "atr_p": "atr_period"},
    "ZScore": {"size_z": "stop_z"},
    "MomBreak": {"high_period": "period", "proximity_pct": "proximity",
                 "hold_p": "atr_period", "hold_period": "atr_period",
                 "exit_mult": "atr_trail", "exit_m": "atr_trail"},
    "RegimeEMA": {"atr_p": "atr_period", "vol_period": "atr_period", "vol_thr": "vol_threshold",
                  "ema_fast": "fast_ema", "ema_slow": "slow_ema"},
    "DualMom": {"fast_lb": "fast_lookback", "slow_lb": "slow_lookback",
                "abs_period": "fast_lookback", "rel_period": "slow_lookback"},
    "Consensus": {"rsi_p": "rsi_period", "mom_lb": "mom_lookback",
                  "rsi_os": "rsi_oversold", "rsi_ob": "rsi_overbought",
                  "vote_thr": "vote_threshold", "min_votes": "vote_threshold"},
}

INDICATOR_DEPS: Dict[str, frozenset] = {
    "MA":          frozenset({"mas"}),
    "RSI":         frozenset({"rsis"}),
    "MACD":        frozenset({"emas"}),
    "Drift":       frozenset({"up_prefix"}),
    "RAMOM":       frozenset({"vols"}),
    "Turtle":      frozenset({"rmax_h", "rmin_l", "atr"}),
    "Bollinger":   frozenset({"mas", "stds"}),
    "Keltner":     frozenset({"emas", "atr"}),
    "MultiFactor": frozenset({"rsis", "vols"}),
    "VolRegime":   frozenset({"mas", "rsis", "atr"}),
    "MESA":        frozenset(),
    "KAMA":        frozenset({"atr"}),
    "Donchian":    frozenset({"rmax_h", "rmin_l", "atr"}),
    "ZScore":      frozenset({"mas", "stds"}),
    "MomBreak":    frozenset({"rmax_h", "rmin_l", "atr"}),
    "RegimeEMA":   frozenset({"emas", "atr"}),
    "DualMom":     frozenset(),
    "Consensus":   frozenset({"mas", "rsis"}),
}


# =====================================================================
#  DEFAULT_PARAM_GRIDS
# =====================================================================

DEFAULT_PARAM_GRIDS: Dict[str, List[tuple]] = {
    "MA": [(s, lg) for s in range(5, 100, 5) for lg in range(s + 5, 201, 8)],
    "RSI": [(p, os_v, ob_v) for p in range(5, 101, 7)
            for os_v in range(15, 40, 5) for ob_v in range(60, 90, 5)],
    "MACD": [(f, s, sg) for f in range(4, 50, 5)
             for s in range(f + 5, 120, 8) for sg in range(3, min(s, 50), 6)],
    "Drift": [(lb, dt, hp) for lb in [10, 20, 40, 60, 80, 100]
              for dt in [0.55, 0.60, 0.65, 0.70] for hp in [3, 7, 11, 15, 19, 25]],
    "RAMOM": [(mp, vp, ez, xz) for mp in range(5, 100, 15)
              for vp in range(5, 50, 10)
              for ez in [1.0, 2.0, 3.0] for xz in [0.0, 0.5, 1.0]],
    "Turtle": [(ep, xp, ap, am) for ep in range(10, 80, 10)
               for xp in range(5, 40, 7) for ap in [10, 14, 20]
               for am in [1.5, 2.0, 2.5, 3.0]],
    "Bollinger": [(p, ns) for p in range(10, 120, 5)
                  for ns in [1.0, 1.5, 2.0, 2.5, 3.0]],
    "Keltner": [(ep, ap, am) for ep in range(10, 100, 10)
                for ap in [10, 14, 20] for am in [1.0, 1.5, 2.0, 2.5, 3.0]],
    "MultiFactor": [(rp, mp, vp, lt, st) for rp in [7, 14, 21]
                    for mp in [10, 20, 40] for vp in [10, 20]
                    for lt in [1.5, 2.0, 2.5]
                    for st in [0.3, 0.5, 0.7]],
    "VolRegime": [(ap, vt, ms, ml, ros, rob)
                  for ap in [14, 20] for vt in [0.015, 0.020, 0.030]
                  for ms in [5, 10, 20] for ml in [30, 50, 80] if ms < ml
                  for ros in [25, 30] for rob in [70, 75]],
    "MESA": [(fl, sl) for fl in [0.3, 0.5, 0.7] for sl in [0.02, 0.05, 0.10]],
    "KAMA": [(erp, fsc, ssc, asm, ap) for erp in [10, 15, 20] for fsc in [2, 3]
             for ssc in [20, 30, 50] for asm in [1.5, 2.0, 2.5, 3.0] for ap in [14, 20]],
    "Donchian": [(ep, ap, am) for ep in [10, 20, 40, 60, 80]
                 for ap in [10, 14, 20] for am in [1.5, 2.0, 2.5, 3.0]],
    "ZScore": [(lb, ez, xz, sz) for lb in [15, 20, 30, 50, 80]
               for ez in [1.5, 2.0, 2.5, 3.0] for xz in [0.0, 0.5, 1.0]
               for sz in [2.5, 3.0, 4.0]],
    "MomBreak": [(period, prox, hold_p, exit_m)
                 for period in [20, 40, 60, 100]
                 for prox in [0.00, 0.02, 0.05, 0.08]
                 for hold_p in [5, 10, 20]
                 for exit_m in [1.5, 2.0, 3.0]],
    "RegimeEMA": [(ap, vt, fe, se, te) for ap in [14, 20]
                  for vt in [0.015, 0.020, 0.025]
                  for fe in [5, 10, 15] for se in [30, 50]
                  for te in [80, 100, 150]
                  if fe < se < te],
    "DualMom": [(fl, slo) for fl in [5, 10, 20, 30, 50]
                for slo in [30, 50, 80, 120, 200] if fl < slo],
    "Consensus": [(ms, ml, rp, mom_lb, os_v, ob_v, vt)
                  for ms in [10, 20] for ml in [50, 100, 150] if ms < ml
                  for rp in [14, 21] for mom_lb in [10, 20, 40]
                  for os_v in [25, 30] for ob_v in [70, 75] for vt in [2, 3]],
}


# =====================================================================
#  Result dataclasses
# =====================================================================

@dataclass
class KernelResult:
    """Result from a single kernel run."""
    ret_pct: float
    max_dd_pct: float
    n_trades: int
    params: Any = None
    score: float = 0.0


@dataclass
class DetailedKernelResult:
    """Rich result from a detailed kernel run — includes bar-by-bar equity."""
    ret_pct: float
    max_dd_pct: float
    n_trades: int
    params: Any = None
    score: float = 0.0
    equity: Optional[np.ndarray] = field(default=None, repr=False)
    daily_returns: Optional[np.ndarray] = field(default=None, repr=False)
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    final_position: int = 0


# =====================================================================
#  Single-kernel dispatch — Rust only
# =====================================================================

def _ohlc(c, o, h, l):
    return tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (c, o, h, l))


def _funding_array(funding, n: int, scale: float = 1.0):
    """Contiguous per-bar funding rates, or None when the constant path is used."""
    if funding is None:
        return None
    arr = np.ascontiguousarray(funding, dtype=np.float64)
    if arr.shape[0] != n:
        raise ValueError(f"funding has {arr.shape[0]} entries, expected one per bar ({n})")
    if not np.isfinite(arr).all():
        raise ValueError("funding rates must be finite")
    if scale != 1.0:
        arr = np.ascontiguousarray(arr * float(scale), dtype=np.float64)
    return arr


def _funding_kw(funding, n: int, scale: float = 1.0) -> dict:
    arr = _funding_array(funding, n, scale)
    return {} if arr is None else {"funding": arr}


def _scaled_funding(funding, costs: dict):
    if funding is None:
        return None
    return _funding_array(funding, len(funding), costs.get("funding_scale", 1.0))


def require_funding_for_config(config, funding):
    """Fail closed when ``crypto()`` is asked to run without a funding array.

    Historical mode sets ``dc=0``.  A missing array would otherwise charge
    nothing and look like a free perpetual.
    """
    if getattr(config, "funding_mode", "constant_unsigned") != "historical":
        return funding
    if funding is None:
        raise ValueError(
            "funding_mode='historical' requires a per-bar funding array. "
            "crypto() does not charge a constant rate. Pass funding, or use "
            "BacktestConfig.crypto_constant_funding_stress()."
        )
    return funding


def eval_kernel(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Dispatch to the Rust kernel.

    Returns (ret_pct, max_dd_pct, n_trades).  Invalid parameters or inputs
    raise ValueError.
    """
    if params is None:
        return (0.0, 0.0, 0)
    if not _USE_RUST:
        raise RuntimeError(_RUST_REQUIRED_MSG)
    c, o, h, l = _ohlc(c, o, h, l)
    return _rust_eval_kernel(
        name, [float(v) for v in params], c, o, h, l, sb, ss, cm, lev, dc,
        dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
        **_funding_kw(funding, len(c)),
    )


def eval_kernel_detailed(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Run the Rust kernel once and return its full path.

    Returns (ret, dd, nt, equity, final_pos, pos_arr).  All values come from
    the same run as ``eval_kernel``: ``equity[i]`` is marked at bar i's close,
    ``equity[-1] == 1 + ret / 100`` (after closing at the last bar), and
    ``pos_arr[i]`` is the executed position after bar i.
    """
    if params is None:
        n = len(c)
        return (0.0, 0.0, 0, np.ones(n, dtype=np.float64), 0, np.zeros(n, dtype=np.int64))
    if not _USE_RUST:
        raise RuntimeError(_RUST_REQUIRED_MSG)
    c, o, h, l = _ohlc(c, o, h, l)
    ret, mdd, nt, eq_arr, pos_arr = _rust_eval_kernel_detailed(
        name, [float(v) for v in params], c, o, h, l, sb, ss, cm, lev, dc,
        dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
        **_funding_kw(funding, len(c)),
    )
    pos_arr_64 = pos_arr.astype(np.int64)
    fpos = int(pos_arr_64[-1]) if len(pos_arr_64) > 0 else 0
    return (ret, mdd, nt, eq_arr, fpos, pos_arr_64)


def eval_kernel_precomp(name, params, c, o, h, l, *,
                        mas=None, emas=None, rsis=None,
                        sb=0.0, ss=0.0, cm=0.0, lev=1.0, dc=0.0, dc_short=0.0,
                        sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Like eval_kernel but accepts (ignored) precomputed indicator arrays.

    In Rust-only mode, precomputed arrays are not used — indicators are
    computed inside the Rust kernel.  This function exists for backward
    compatibility with robust_scan.py.
    """
    return eval_kernel(name, params, c, o, h, l, sb, ss, cm, lev, dc,
                       dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
                       funding=funding)


# =====================================================================
#  Target and position extraction helpers
# =====================================================================

def eval_kernel_targets(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Per-bar target positions of the kernel run with these costs.

    ``targets[i]`` (+1 long, -1 short, 0 flat) is decided at bar i's close and
    is what the backtest holds from bar i+1's open, so
    ``pos_arr[i + 1] == targets[i]`` unless bar i+1's intrabar stop fires.
    Executing the targets with the same costs reproduces ``eval_kernel``.
    Returns an int8 array.
    """
    if params is None:
        return np.zeros(len(c), dtype=np.int8)
    if not _USE_RUST:
        raise RuntimeError(_RUST_REQUIRED_MSG)
    c, o, h, l = _ohlc(c, o, h, l)
    return _rust_generate_targets(
        name, [float(v) for v in params], c, o, h, l,
        sb=sb, ss=ss, cm=cm, lev=lev, dc=dc,
        dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
        **_funding_kw(funding, len(c)),
    )


def eval_kernel_target(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Target position decided at the last bar's close: +1, -1 or 0.

    This is the position the backtest enters at the next open, i.e. the value
    a live trader must act on now.
    """
    targets = eval_kernel_targets(name, params, c, o, h, l, sb, ss, cm, lev, dc,
                                  dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
                                  funding=funding)
    return int(targets[-1]) if len(targets) > 0 else 0


def resolve_kernel_params(name, params=None, defaults=None) -> tuple:
    """Kernel parameter tuple for ``name``.

    ``params`` is None (``defaults``, else the first ``DEFAULT_PARAM_GRIDS``
    entry), a complete tuple/list in kernel order, or a dict keyed by
    ``KERNEL_PARAM_NAMES`` / ``KERNEL_PARAM_ALIASES`` that overrides the
    defaults.  Raises ValueError on an unknown strategy or key, two keys for
    one parameter, a tuple of the wrong length, or values the kernel rejects.
    """
    if not _USE_RUST:
        raise RuntimeError(_RUST_REQUIRED_MSG)
    names = KERNEL_PARAM_NAMES.get(name)
    if names is None:
        raise ValueError(f"Unknown strategy '{name}'. Available: {KERNEL_NAMES}")
    base = tuple(DEFAULT_PARAM_GRIDS[name][0] if defaults is None else defaults)
    if params is None:
        resolved = base
    elif isinstance(params, dict):
        aliases = KERNEL_PARAM_ALIASES.get(name, {})
        values = list(base)
        given: Dict[str, str] = {}
        for key, value in params.items():
            slot = aliases.get(key, key)
            if slot not in names:
                raise ValueError(
                    f"Unknown parameter '{key}' for {name}; expected keys: {', '.join(names)}"
                )
            if slot in given:
                raise ValueError(f"{name} parameter '{slot}' given twice ('{given[slot]}', '{key}')")
            given[slot] = key
            values[names.index(slot)] = value
        resolved = tuple(values)
    else:
        resolved = tuple(params)
    if len(resolved) != len(names):
        raise ValueError(
            f"{name} expects {len(names)} params ({', '.join(names)}), got {len(resolved)}"
        )
    try:
        floats = [float(v) for v in resolved]
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} params must be numbers, got {resolved!r}") from e
    _qc.check_kernel_params(name, floats)
    return resolved


def eval_kernel_position(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Executed position after the last bar: +1 (long), -1 (short), 0 (flat).

    This lags the strategy's decision by one bar (an order decided at the last
    close is not filled yet); live trading must use ``eval_kernel_target``.
    """
    _, _, _, _, fpos, _ = eval_kernel_detailed(name, params, c, o, h, l, sb, ss, cm, lev, dc,
                                               dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
                                               funding=funding)
    return fpos


def eval_kernel_position_array(name, params, c, o, h, l, sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0, funding=None):
    """Run equity kernel and return the executed position after each bar in O(n).

    Returns np.ndarray of int64 with values +1 (long), -1 (short), 0 (flat).
    See ``eval_kernel_targets`` for the decided (not yet executed) positions.
    """
    _, _, _, _, _, pos_arr = eval_kernel_detailed(name, params, c, o, h, l, sb, ss, cm, lev, dc,
                                                  dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
                                                  funding=funding)
    return pos_arr


def eval_kernel_position_series(
    name, params, c, o, h, l,
    sb, ss, cm, lev, dc, *, dc_short=0.0, sl=0.80, pfrac=1.0, sl_slip=0.0,
    min_bars: int = 30,
    funding=None,
) -> np.ndarray:
    """Return the executed kernel position at each bar as an int array (+1, -1, 0)."""
    return eval_kernel_position_array(
        name, params, c, o, h, l, sb, ss, cm, lev, dc,
        dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
        funding=funding,
    )


# =====================================================================
#  High-level run_kernel / run_kernel_detailed (BacktestConfig interface)
# =====================================================================

def run_kernel(
    name: str,
    params: tuple,
    c: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    config: BacktestConfig,
    funding=None,
) -> KernelResult:
    """Run a single named kernel with BacktestConfig cost translation."""
    funding = require_funding_for_config(config, funding)
    costs = config_to_kernel_costs(config)
    r, d, nt = eval_kernel(
        name, params, c, o, h, l,
        costs["sb"], costs["ss"], costs["cm"], costs["lev"], costs["dc"],
        dc_short=costs["dc_short"], sl=costs["sl"], pfrac=costs["pfrac"], sl_slip=costs["sl_slip"],
        funding=_scaled_funding(funding, costs),
    )
    sc = _score(r, d, nt)
    return KernelResult(ret_pct=r, max_dd_pct=d, n_trades=nt, params=params, score=sc)


def run_kernel_detailed(
    name: str,
    params: tuple,
    c: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    config: BacktestConfig,
    funding=None,
) -> DetailedKernelResult:
    """Run a kernel and return rich results with equity curve and risk metrics."""
    funding = require_funding_for_config(config, funding)
    costs = config_to_kernel_costs(config)
    r, d, nt, eq, fpos, _ = eval_kernel_detailed(
        name, params, c, o, h, l,
        costs["sb"], costs["ss"], costs["cm"], costs["lev"], costs["dc"],
        dc_short=costs["dc_short"], sl=costs["sl"], pfrac=costs["pfrac"], sl_slip=costs["sl_slip"],
        funding=_scaled_funding(funding, costs),
    )
    sc = _score(r, d, nt)
    bar_ret = np.diff(eq) / np.maximum(eq[:-1], 1e-10)
    n_ret = len(bar_ret)
    bpy = costs["bars_per_year"]
    sharpe = sortino = calmar = 0.0
    if n_ret > 1:
        mu = np.mean(bar_ret)
        sigma = np.std(bar_ret, ddof=1)
        if sigma > 1e-10:
            sharpe = mu / sigma * np.sqrt(bpy)
        ds = bar_ret[bar_ret < 0]
        if len(ds) > 0:
            down_std = np.sqrt(np.mean(ds * ds))
            if down_std > 1e-10:
                sortino = mu / down_std * np.sqrt(bpy)
        if d > 0.01:
            ann_ret = (eq[-1] / eq[0]) ** (bpy / max(1, n_ret)) - 1.0
            calmar = ann_ret / (d / 100.0)
    return DetailedKernelResult(
        ret_pct=r, max_dd_pct=d, n_trades=nt, params=params, score=sc,
        equity=eq, daily_returns=bar_ret,
        sharpe=sharpe, sortino=sortino, calmar=calmar,
        final_position=fpos,
    )


# =====================================================================
#  Caching utilities (used by robust_scan.py)
# =====================================================================

_GRID_CACHE: Dict[int, np.ndarray] = {}
_MAX_PERIOD_CACHE: Dict[int, int] = {}


def _grid_to_array(grid: List[tuple]) -> np.ndarray:
    """Convert list of tuples to 2D float64 array."""
    return np.array(grid, dtype=np.float64)


def _clear_caches():
    """Clear module-level caches. Must be called in forked subprocesses
    to prevent ``id()`` key collisions with the parent's cached objects."""
    _GRID_CACHE.clear()
    _MAX_PERIOD_CACHE.clear()


def _cached_max_period(grids: Dict[str, List[tuple]], n: int) -> int:
    """Return max integer parameter across all grids, cached by grid dict identity."""
    key = id(grids)
    raw = _MAX_PERIOD_CACHE.get(key)
    if raw is None:
        raw = 200
        for gv in grids.values():
            for p in gv:
                for v in p:
                    if isinstance(v, (int, np.integer)) and v > raw:
                        raw = int(v)
        _MAX_PERIOD_CACHE[key] = raw
    return min(raw + 1, n - 1)


def _cached_grid(grid: List[tuple]) -> np.ndarray:
    """Cache numpy conversion of grid by id (works for module-level DEFAULT lists)."""
    gid = id(grid)
    if gid not in _GRID_CACHE:
        _GRID_CACHE[gid] = _grid_to_array(grid)
    return _GRID_CACHE[gid]


# Window extraction for sparse precompute (used by robust_scan.py)
_WINDOW_COLS: Dict[str, Dict[str, List[int]]] = {
    "MA":          {"ma": [0, 1]},
    "RSI":         {"rsi": [0]},
    "MACD":        {"ema": [0, 1]},
    "RAMOM":       {"vol": [1]},
    "Turtle":      {"rmax": [0], "rmin": [1]},
    "Bollinger":   {"ma": [0], "std": [0]},
    "Keltner":     {"ema": [0]},
    "MultiFactor": {"rsi": [0], "vol": [2]},
    "VolRegime":   {"ma": [2, 3]},
    "Donchian":    {"rmax": [0], "rmin": [0]},
    "ZScore":      {"ma": [0], "std": [0]},
    "MomBreak":    {"rmax": [0], "rmin": [0]},
    "RegimeEMA":   {"ema": [2, 3, 4]},
    "Consensus":   {"ma": [0, 1], "rsi": [2]},
}


def _extract_needed_windows(
    grids: Dict[str, List[tuple]],
    strat_names: List[str],
) -> Dict[str, np.ndarray]:
    """Extract exact indicator windows required by the param grids."""
    buckets: Dict[str, set] = {
        "ma": set(), "ema": set(), "rsi": set(),
        "rmax": set(), "rmin": set(), "std": set(), "vol": set(),
    }
    for sn in strat_names:
        grid = grids.get(sn)
        if not grid:
            continue
        col_map = _WINDOW_COLS.get(sn)
        if col_map:
            for indicator, cols in col_map.items():
                for p in grid:
                    for ci in cols:
                        buckets[indicator].add(int(p[ci]))
        if sn == "VolRegime":
            buckets["rsi"].add(14)
    return {
        k: np.array(sorted(v), dtype=np.int64) if v else np.empty(0, dtype=np.int64)
        for k, v in buckets.items()
    }


# =====================================================================
#  Full parameter grid scan — Rust-only
# =====================================================================

def scan_all_kernels(
    c: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray,
    config: BacktestConfig,
    *,
    param_grids: Optional[Dict[str, List[tuple]]] = None,
    strategies: Optional[List[str]] = None,
    n_threads: Optional[int] = None,
    funding=None,
    # Legacy precomputed-indicator kwargs (ignored in Rust-only mode)
    mas: Optional[np.ndarray] = None,
    emas: Optional[np.ndarray] = None,
    rsis: Optional[np.ndarray] = None,
    atr10: Optional[np.ndarray] = None,
    atr14: Optional[np.ndarray] = None,
    atr20: Optional[np.ndarray] = None,
    rmax_h: Optional[np.ndarray] = None,
    rmin_l: Optional[np.ndarray] = None,
    stds: Optional[np.ndarray] = None,
    vols: Optional[np.ndarray] = None,
    up_prefix: Optional[np.ndarray] = None,
    **_ignored,
) -> Dict[str, dict]:
    """Scan strategies over parameter grids using Rust rayon-parallel scan.

    Args:
        c, o, h, l: OHLC numpy arrays (float64).
        config: BacktestConfig with costs/leverage/stop-loss.
        param_grids: Custom parameter grids per strategy.
        strategies: Which strategies to scan. If None, scans all 18.
        n_threads: Number of parallel threads for outer strategy loop.
                   Inner Rust scan uses rayon parallelism regardless.

    Returns:
        Dict mapping strategy name -> {params, score, ret, dd, nt, cnt}.
    """
    if not _USE_RUST:
        raise RuntimeError(_RUST_REQUIRED_MSG)

    funding = require_funding_for_config(config, funding)
    costs = config_to_kernel_costs(config)
    sb = costs["sb"]
    ss_ = costs["ss"]
    cm = costs["cm"]
    lev = costs["lev"]
    dc = costs["dc"]
    dc_short = costs.get("dc_short", 0.0)
    sl = costs["sl"]
    pfrac = costs["pfrac"]
    sl_slip = costs["sl_slip"]

    c, o, h, l = _ohlc(c, o, h, l)
    funding_arr = _scaled_funding(funding, costs)
    funding_kw = _funding_kw(funding_arr, len(c))
    grids = param_grids if param_grids is not None else DEFAULT_PARAM_GRIDS
    strat_names = strategies or [sn for sn in KERNEL_NAMES if sn in grids]

    n_workers = n_threads if n_threads is not None else 1
    use_threads = n_workers > 1

    # Build task list: (strategy_name, raw_grid)
    tasks = []
    for name in strat_names:
        grid = grids.get(name)
        if not grid:
            continue
        tasks.append((name, grid))

    _null_result = {"params": None, "score": -1e18, "ret": 0.0, "dd": 0.0, "nt": 0, "cnt": 0}

    def _run_one(name: str, grid: List[tuple]) -> dict:
        grid_lists = [[float(x) for x in p] for p in grid]
        try:
            bi, bs, br, bd, bnt, cnt = _rust_scan_strategy(
                name, grid_lists, c, o, h, l, sb, ss_, cm, lev, dc,
                dc_short=dc_short, sl=sl, pfrac=pfrac, sl_slip=sl_slip,
                **funding_kw,
            )
        except Exception as exc:
            _logger.warning("Kernel %s scan failed: %s: %s", name, type(exc).__name__, exc)
            return _null_result
        bp = grid[bi] if 0 <= bi < len(grid) else None
        return {"params": bp, "score": bs, "ret": br, "dd": bd, "nt": int(bnt), "cnt": int(cnt)}

    results: Dict[str, dict] = {}

    if not use_threads or len(tasks) <= 1:
        for name, grid in tasks:
            results[name] = _run_one(name, grid)
    else:
        pool = ThreadPoolExecutor(max_workers=n_workers)
        future_to_name = {}
        for name, grid in tasks:
            fut = pool.submit(_run_one, name, grid)
            future_to_name[fut] = name
        for fut in as_completed(future_to_name):
            results[future_to_name[fut]] = fut.result()
        pool.shutdown(wait=False)

    return results

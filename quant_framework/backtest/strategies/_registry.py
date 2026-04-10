"""Strategy registry — single source of truth for all available strategies.

Strategies can be:
  1. Rust-native (registered automatically from quant_core trait system)
  2. Python signal functions (registered via register_py_strategy)
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import logging

from ._protocol import SignalSpec, Param

_logger = logging.getLogger(__name__)

# Global registry: name → (spec, signal_fn_or_None)
# For Rust strategies, signal_fn is None (Rust handles it internally).
# For Python strategies, signal_fn is the user's function.
_REGISTRY: Dict[str, Tuple[SignalSpec, Optional[Callable]]] = {}


def register_py_strategy(
    name: str,
    signal_fn: Callable,
    params: Optional[List[Param]] = None,
    param_grid: Optional[List[tuple]] = None,
):
    """Register a Python signal function as a strategy.

    signal_fn signature: (c, o, h, l, params_tuple) -> np.ndarray[int8]

    After registration, the strategy can be used with:
      backtest(name, params, data)
      scan(name, grid, data)
      SignalAdapter(name, params)  # live trading
    """
    if params is None:
        params = [Param("p0", 0.0)]

    spec = SignalSpec(name=name, params=params, is_rust=False)
    _REGISTRY[name] = (spec, signal_fn)
    _logger.info("Registered Python strategy: %s", name)


def _register_rust_strategies():
    """Register all Rust-native strategies from quant_core trait system."""
    try:
        import sys as _sys, os as _os, importlib
        # Try direct import first, then probe quant_framework/ directory
        try:
            _qc = importlib.import_module('quant_core')
        except ImportError:
            _qf_dir = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
            if _qf_dir not in _sys.path:
                _sys.path.insert(0, _qf_dir)
            _qc = importlib.import_module('quant_core')
        rust_names = _qc.list_strategies()
    except ImportError:
        _logger.debug("quant_core not available, no Rust strategies registered")
        return

    # Specs for the 18 built-in Rust strategies
    _RUST_SPECS = {
        "MA": [Param("short", 10, range(5, 100, 5)), Param("long", 50, range(10, 201, 8))],
        "RSI": [Param("period", 14, range(5, 101, 7)), Param("oversold", 30, range(15, 40, 5)),
                Param("overbought", 70, range(60, 90, 5))],
        "MACD": [Param("fast", 12, range(4, 50, 5)), Param("slow", 26, range(10, 120, 8)),
                 Param("signal", 9, range(3, 50, 6))],
        "Drift": [Param("lookback", 20, range(10, 120, 10)),
                  Param("threshold", 0.6, [0.55, 0.60, 0.65, 0.70]),
                  Param("hold_period", 10, range(3, 25, 4))],
        "RAMOM": [Param("mom_p", 20, range(5, 100, 15)), Param("vol_p", 10, range(5, 50, 10)),
                  Param("entry_z", 2.0, [1.0, 2.0, 3.0]), Param("exit_z", 0.5, [0.0, 0.5, 1.0])],
        "Turtle": [Param("entry_p", 20, range(10, 80, 10)), Param("exit_p", 10, range(5, 40, 7)),
                   Param("atr_p", 14, [10, 14, 20]), Param("atr_mult", 2.0, [1.5, 2.0, 2.5, 3.0])],
        "Bollinger": [Param("period", 20, range(10, 120, 5)), Param("num_std", 2.0, [1.0, 1.5, 2.0, 2.5, 3.0])],
        "Keltner": [Param("ema_p", 20, range(10, 60, 5)), Param("atr_p", 14, [10, 14, 20]),
                    Param("atr_mult", 2.0, [1.0, 1.5, 2.0, 2.5, 3.0])],
        "MultiFactor": [Param("rsi_p", 14), Param("mom_p", 20), Param("vol_p", 10),
                        Param("long_thr", 2.0), Param("short_thr", 0.5)],
        "VolRegime": [Param("atr_p", 14), Param("vol_thr", 0.02), Param("ma_short", 10),
                      Param("ma_long", 50), Param("rsi_os", 30), Param("rsi_ob", 70)],
        "MESA": [Param("fast_limit", 0.5, [0.3, 0.4, 0.5, 0.6]),
                 Param("slow_limit", 0.05, [0.01, 0.03, 0.05, 0.08])],
        "KAMA": [Param("er_period", 10), Param("fast_sc", 2), Param("slow_sc", 30),
                 Param("atr_mult", 2.0), Param("atr_p", 14)],
        "Donchian": [Param("entry_p", 20), Param("atr_p", 14), Param("atr_mult", 2.0)],
        "ZScore": [Param("lookback", 20), Param("entry_z", 2.0), Param("exit_z", 0.5),
                   Param("size_z", 1.0)],
        "MomBreak": [Param("period", 20), Param("proximity", 0.8),
                     Param("hold_p", 10), Param("exit_mult", 2.0)],
        "RegimeEMA": [Param("atr_p", 14), Param("vol_thr", 0.02), Param("fast_ema", 10),
                      Param("slow_ema", 50), Param("trend_ema", 100)],
        "DualMom": [Param("fast_lb", 10, range(5, 50, 5)),
                    Param("slow_lb", 50, range(20, 200, 10))],
        "Consensus": [Param("ma_short", 10), Param("ma_long", 50), Param("rsi_p", 14),
                      Param("mom_lb", 20), Param("rsi_os", 30), Param("rsi_ob", 70),
                      Param("vote_thr", 2)],
    }

    for name in rust_names:
        params = _RUST_SPECS.get(name, [Param("p0", 0.0)])
        spec = SignalSpec(name=name, params=params, is_rust=True)
        _REGISTRY[name] = (spec, None)

    _logger.debug("Registered %d Rust strategies: %s", len(rust_names), rust_names)


def get(name: str) -> Optional[Tuple[SignalSpec, Optional[Callable]]]:
    """Look up a strategy by name."""
    return _REGISTRY.get(name)


def list_all() -> List[str]:
    """List all registered strategy names."""
    return list(_REGISTRY.keys())


def is_rust(name: str) -> bool:
    """Check if a strategy is Rust-native."""
    entry = _REGISTRY.get(name)
    return entry is not None and entry[0].is_rust


# Auto-register Rust strategies on import
_register_rust_strategies()

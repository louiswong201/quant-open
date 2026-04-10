"""Strategy registration system.

Usage:
    from quant_framework.backtest.strategies import register_py_strategy, list_all

    # Register a Python strategy
    register_py_strategy("MyML", my_signal_fn, params=[...])

    # List all available strategies (Rust + Python)
    list_all()  # ['MA', 'RSI', ..., 'MyML']
"""

from ._protocol import SignalSpec, Param
from ._registry import register_py_strategy, get, list_all, is_rust

__all__ = ["SignalSpec", "Param", "register_py_strategy", "get", "list_all", "is_rust"]

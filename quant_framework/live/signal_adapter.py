"""SignalAdapter — unified live trading signal generator for all strategies.

Replaces KernelAdapter. Works with both Rust-native and Python strategies
through the same interface. Uses the Rust trait registry for Rust strategies
and Python callbacks for ML/custom strategies.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from ..backtest.config import BacktestConfig
from ..backtest.rust_engine import live_signal, _prepare_arrays
from ..backtest.strategies._registry import get as _get_strategy

_logger = logging.getLogger(__name__)


class SignalAdapter:
    """Generates buy/sell signals for live trading.

    Supports ALL registered strategies (Rust and Python).
    Signal generation uses the same code path as backtesting.
    """

    def __init__(
        self,
        strategy_name: str,
        params: Union[tuple, list, Dict[str, Any]],
        config: Optional[BacktestConfig] = None,
    ):
        entry = _get_strategy(strategy_name)
        if entry is None:
            from ..backtest.strategies import list_all
            raise ValueError(
                f"Unknown strategy '{strategy_name}'. "
                f"Available: {list_all()}"
            )

        self._name = strategy_name
        self._spec, self._signal_fn = entry
        self._config = config or BacktestConfig.crypto()
        self._prev_position: int = 0

        # Resolve params
        if isinstance(params, dict):
            param_names = self._spec.param_names
            defaults = list(self._spec.default_params)
            for i, pname in enumerate(param_names):
                if pname in params and i < len(defaults):
                    defaults[i] = float(params[pname])
            self._params = tuple(defaults)
        elif isinstance(params, (tuple, list)):
            self._params = tuple(float(p) for p in params)
        else:
            self._params = self._spec.default_params

    @property
    def name(self) -> str:
        return self._name

    @property
    def params(self) -> tuple:
        return self._params

    def generate_signal(
        self,
        window: Union[pd.DataFrame, Dict[str, np.ndarray]],
        symbol: str,
    ) -> Optional[Dict[str, Any]]:
        """Generate a signal from the rolling OHLCV window.

        Returns a signal dict with action='buy'|'sell' on position change,
        or None if no change.
        """
        try:
            target_pos = live_signal(
                self._name, self._params, window, self._config)
        except Exception as e:
            _logger.debug("Signal generation failed for %s/%s: %s",
                          self._name, symbol, e)
            return None

        action: Optional[str] = None
        intent: Optional[str] = None

        if target_pos > 0 and self._prev_position <= 0:
            action = "buy"
            intent = "open" if self._prev_position == 0 else "reverse"
        elif target_pos < 0 and self._prev_position >= 0:
            action = "sell"
            intent = "open" if self._prev_position == 0 else "reverse"
        elif target_pos == 0 and self._prev_position != 0:
            action = "sell" if self._prev_position > 0 else "buy"
            intent = "close"

        self._prev_position = target_pos

        if action is None:
            return None

        c, _, _, _ = _prepare_arrays(window)
        price = float(c[-1]) if len(c) > 0 else 0.0

        return {
            "action": action,
            "symbol": symbol,
            "intent": intent,
            "strategy": self._name,
            "position": target_pos,
            "price": price,
        }

    def reset(self):
        """Reset internal state (e.g., on reconnect)."""
        self._prev_position = 0

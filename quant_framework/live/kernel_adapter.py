"""Adapter that wraps strategy signal logic for live trading.

Delegates signal computation to the Rust backtest kernels — the kernel
is the single source of truth for all 18 strategies.  The adapter acts on
the kernel's *target* position, decided at the latest bar's close and held
by the backtest from the next open, so live orders are placed on the same
bar the backtest trades.

MultiTFAdapter adds multi-timeframe signal fusion on top, combining
positions from multiple KernelAdapter instances (one per interval) via
TrendFilter, Consensus, or Primary fusion modes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..backtest.config import BacktestConfig
from ..backtest.kernels import (
    KERNEL_NAMES,
    config_to_kernel_costs,
    eval_kernel_target,
    resolve_kernel_params,
)

logger = logging.getLogger(__name__)

_INTERVAL_RANK = {"1m": 0, "5m": 1, "15m": 2, "1h": 3, "4h": 4, "1d": 5, "1w": 6}

_COST_KEYS = ("sb", "ss", "cm", "lev", "dc", "dc_short", "sl", "pfrac", "sl_slip")

DEFAULT_HISTORY_BARS = 2000
_MIN_BARS = 30


def _bar_keys(window: Any, n: int) -> Optional[np.ndarray]:
    """Bar timestamps of ``window`` as int64, from a ``date`` column/key or a
    DatetimeIndex; None when there are none or they are unusable."""
    if isinstance(window, pd.DataFrame):
        if "date" in window.columns:
            raw = window["date"]
        elif isinstance(window.index, pd.DatetimeIndex):
            raw = window.index
        else:
            return None
    elif isinstance(window, dict) and "date" in window:
        raw = window["date"]
    else:
        return None
    try:
        stamps = pd.DatetimeIndex(raw)
    except (TypeError, ValueError):
        return None
    if len(stamps) != n or stamps.hasnans:
        return None
    return stamps.asi8


class _BarHistory:
    """OHLC history that outlives the feed's rolling window.

    Windows are merged by bar timestamp: bars already held are overwritten
    with the window's values and newer bars are appended, keeping the last
    ``max_bars`` (all when None).  A window that does not line up with the
    history (gap, restart, timestamps not increasing) replaces it; a window
    without timestamps is used as given.
    """

    def __init__(self, max_bars: Optional[int]):
        self._max_bars = max_bars
        self._keys: Optional[np.ndarray] = None
        self._bars: Optional[np.ndarray] = None

    def update(self, keys: Optional[np.ndarray], bars: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Merge a (4, n) close/open/high/low window; return the history's rows."""
        if keys is None or len(keys) == 0 or np.any(np.diff(keys) <= 0):
            self._keys = self._bars = None
            return tuple(bars)
        if self._keys is not None and keys[0] > self._keys[0]:
            j = int(np.searchsorted(self._keys, keys[0]))
            m = len(self._keys) - j
            if 0 < m <= len(keys) and np.array_equal(self._keys[j:], keys[:m]):
                keys = np.concatenate((self._keys[:j], keys))
                bars = np.concatenate((self._bars[:, :j], bars), axis=1)
        if self._max_bars is not None and len(keys) > self._max_bars:
            keys, bars = keys[-self._max_bars:], bars[:, -self._max_bars:]
        self._keys, self._bars = keys, bars
        return tuple(bars)


def _window_bars(
    window_df: Optional[pd.DataFrame], arrays: Optional[Dict[str, np.ndarray]],
) -> Optional[np.ndarray]:
    """(4, n) float64 close/open/high/low rows from ``arrays`` or ``window_df``."""
    cols = ("close", "open", "high", "low")
    if arrays is not None:
        if any(arrays.get(k) is None for k in cols):
            return None
        return np.vstack([np.asarray(arrays[k], dtype=np.float64) for k in cols])
    if window_df is None or any(k not in window_df.columns for k in cols):
        return None
    return np.ascontiguousarray(window_df[list(cols)].to_numpy(dtype=np.float64).T)


class KernelAdapter:
    """Generates buy/sell signals from the strategy's Rust kernel.

    Each bar, the kernel runs over the bar history and its target position
    (+1 long, -1 short, 0 flat) — what the backtest holds from the next open —
    is compared with the previous one; a change emits a buy/sell signal.

    ``params`` is a tuple in kernel order or a dict keyed by kernel parameter
    names (``KERNEL_PARAM_NAMES``, or the aliases in ``KERNEL_PARAM_ALIASES``)
    that overrides the defaults; unknown keys and wrong tuple lengths raise
    ValueError.

    Path dependence: kernels are state machines (positions, stops, holding
    periods, adaptive indicators), so the target depends on where the history
    starts.  The adapter keeps up to ``history_bars`` bars (None: unbounded),
    extending them from each window by its ``date`` column or DatetimeIndex,
    so it is not limited to the feed's 200–500 bar window.  Longer histories
    agree with a full-history backtest on more bars, at a per-bar cost linear
    in their length; an unbounded history that starts where the backtest
    starts matches it exactly.  Passing a long history to ``generate_signal``
    once at startup seeds it.
    """

    def __init__(
        self,
        strategy_name: str,
        params: Optional[Any] = None,
        config: Optional[BacktestConfig] = None,
        *,
        history_bars: Optional[int] = DEFAULT_HISTORY_BARS,
    ):
        if strategy_name not in KERNEL_NAMES:
            raise ValueError(f"Unknown strategy '{strategy_name}'. Available: {KERNEL_NAMES}")
        if history_bars is not None and history_bars < _MIN_BARS:
            raise ValueError(f"history_bars must be None or at least {_MIN_BARS}, got {history_bars}")
        self._name = strategy_name
        self._kernel_params = resolve_kernel_params(strategy_name, params)
        self._config = config or BacktestConfig.crypto()
        costs = config_to_kernel_costs(self._config)
        self._costs = {k: costs[k] for k in _COST_KEYS}
        self._history = _BarHistory(history_bars)
        self._prev_position: int = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def params(self) -> tuple:
        """Kernel parameter tuple, in ``KERNEL_PARAM_NAMES`` order."""
        return self._kernel_params

    def generate_signal(
        self,
        window_df: pd.DataFrame,
        symbol: str,
        *,
        arrays: Optional[Dict[str, np.ndarray]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run the kernel on the bar history and emit a signal when the
        target position changes.

        ``arrays`` is an optional pre-built dict of contiguous float64 arrays
        (keys: open, high, low, close) from ``_RollingWindow.to_arrays()``,
        used instead of converting ``window_df``; bar timestamps still come
        from ``window_df``.

        Returns a signal dict with action='buy'|'sell' or None.
        """
        bars = _window_bars(window_df, arrays)
        if bars is None:
            return None
        c, o, h, l = self._history.update(_bar_keys(window_df, bars.shape[1]), bars)
        if len(c) < _MIN_BARS:
            return None

        try:
            cur_pos = eval_kernel_target(self._name, self._kernel_params, c, o, h, l, **self._costs)
        except Exception as e:
            logger.warning("Kernel eval failed for %s/%s: %s", self._name, symbol, e)
            return None

        action: Optional[str] = None
        intent: Optional[str] = None
        if cur_pos > 0 and self._prev_position <= 0:
            action = "buy"
            intent = "open" if self._prev_position == 0 else "reverse"
        elif cur_pos < 0 and self._prev_position >= 0:
            action = "sell"
            intent = "open" if self._prev_position == 0 else "reverse"
        elif cur_pos == 0 and self._prev_position != 0:
            action = "sell" if self._prev_position > 0 else "buy"
            intent = "close"

        if action is None:
            self._prev_position = cur_pos
            return None

        self._prev_position = cur_pos
        return {
            "action": action,
            "intent": intent,
            "symbol": symbol,
            "price": float(c[-1]),
            "strategy": self._name,
        }

    def get_position(self) -> int:
        """Current target position: +1 long, -1 short, 0 flat."""
        return self._prev_position

    def set_position(self, position: int) -> None:
        """Force the runtime position state to a recovered value."""
        self._prev_position = 1 if position > 0 else (-1 if position < 0 else 0)


# ── Multi-Timeframe Adapter ──────────────────────────────────────────

FUSION_MODES = ("trend_filter", "consensus", "primary")


class MultiTFAdapter:
    """Combines signals from multiple KernelAdapters (one per interval).

    Fusion modes
    -------------
    trend_filter  Highest-TF position sets allowed direction; only lower-TF
                  signals that agree with the trend are forwarded.
    consensus     Majority vote across all TF positions; signal emitted when
                  the fused position changes.
    primary       Only the designated primary-TF adapter generates signals;
                  other TFs are tracked for dashboard display only.
    """

    def __init__(
        self,
        adapters: Dict[str, KernelAdapter],
        mode: str = "trend_filter",
        primary_interval: Optional[str] = None,
    ):
        if mode not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode '{mode}'. Choose from {FUSION_MODES}")
        if not adapters:
            raise ValueError("At least one (interval, KernelAdapter) pair is required")

        self._adapters = adapters
        self._mode = mode
        self._sorted_intervals = sorted(
            adapters.keys(), key=lambda x: _INTERVAL_RANK.get(x, 99),
        )
        self._primary = primary_interval or self._sorted_intervals[-1]
        self._prev_fused_position: int = 0
        self._tf_positions: Dict[str, int] = {iv: 0 for iv in self._sorted_intervals}

    @property
    def name(self) -> str:
        parts = [f"{iv}:{self._adapters[iv].name}" for iv in self._sorted_intervals]
        return f"MultiTF[{self._mode}]({' | '.join(parts)})"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def intervals(self) -> List[str]:
        return list(self._sorted_intervals)

    @property
    def tf_positions(self) -> Dict[str, int]:
        """Per-interval position states for dashboard display."""
        return dict(self._tf_positions)

    @property
    def fused_position(self) -> int:
        """Current fused (consensus / trend_filter / primary) position."""
        return self._prev_fused_position

    def set_fused_position(self, position: int) -> None:
        """Force the fused runtime position to a recovered value."""
        self._prev_fused_position = 1 if position > 0 else (-1 if position < 0 else 0)

    @property
    def tf_strategies(self) -> Dict[str, str]:
        """Per-interval strategy names."""
        return {iv: a.name for iv, a in self._adapters.items()}

    def warmup(
        self,
        windows: Dict[str, pd.DataFrame],
        symbol: str,
        *,
        arrays_map: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    ) -> None:
        """Run each kernel adapter on its historical window to establish
        initial positions *without* emitting any signals.  Must be called
        after historical data has been loaded into the feed windows.

        ``arrays_map`` is an optional per-interval dict of pre-built arrays
        from ``_RollingWindow.to_arrays()`` to skip DataFrame→array conversion.
        """
        for iv in self._sorted_intervals:
            adapter = self._adapters.get(iv)
            df = windows.get(iv)
            if adapter is None or df is None or df.empty:
                continue
            arrs = arrays_map.get(iv) if arrays_map else None
            adapter.generate_signal(df, symbol, arrays=arrs)
            self._tf_positions[iv] = adapter.get_position()

        pos_str = " | ".join(
            f"{iv}={self._tf_positions[iv]:+d}" for iv in self._sorted_intervals
        )
        logger.info("MultiTF warmup [%s] %s → tf_positions: %s", symbol, self._mode, pos_str)

        positions = list(self._tf_positions.values())
        n = len(positions)
        longs = sum(1 for p in positions if p > 0)
        shorts = sum(1 for p in positions if p < 0)
        threshold = n / 2.0
        if longs > threshold:
            self._prev_fused_position = 1
        elif shorts > threshold:
            self._prev_fused_position = -1
        else:
            self._prev_fused_position = 0
        logger.info(
            "MultiTF warmup fused_position=%+d (longs=%d shorts=%d threshold=%.1f)",
            self._prev_fused_position, longs, shorts, threshold,
        )

    def on_bar(
        self,
        window_df: pd.DataFrame,
        symbol: str,
        interval: str,
        *,
        arrays: Optional[Dict[str, np.ndarray]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Process a bar close for the given interval. Returns a trade signal
        only when the fused position changes.

        ``arrays`` — pre-built contiguous float64 arrays to bypass
        DataFrame → array conversion.
        """
        adapter = self._adapters.get(interval)
        if adapter is None:
            return None

        sig = adapter.generate_signal(window_df, symbol, arrays=arrays)
        self._tf_positions[interval] = adapter.get_position()

        if arrays and "close" in arrays and len(arrays["close"]) > 0:
            close_price = float(arrays["close"][-1])
        elif not window_df.empty and "close" in window_df.columns:
            close_price = float(window_df["close"].iloc[-1])
        else:
            close_price = float(sig.get("price", 0.0)) if sig else 0.0

        pos_str = " | ".join(
            f"{iv}={self._tf_positions[iv]:+d}" for iv in self._sorted_intervals
        )
        logger.info(
            "MultiTF on_bar [%s@%s] updated %s=%+d → all: %s  fused_prev=%+d",
            symbol, interval, interval, self._tf_positions[interval],
            pos_str, self._prev_fused_position,
        )

        if self._mode == "trend_filter":
            return self._fuse_trend_filter(sig, symbol, interval, close_price)
        elif self._mode == "consensus":
            return self._fuse_consensus(symbol, close_price)
        else:
            return self._fuse_primary(sig, interval)

    # ── Fusion implementations ───────────────────────────────────────

    def _fuse_trend_filter(
        self, lower_sig: Optional[Dict[str, Any]], symbol: str, interval: str,
        close_price: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Higher TF sets trend; lower TF provides entry timing."""
        highest_iv = self._sorted_intervals[-1]
        trend = self._tf_positions.get(highest_iv, 0)

        if interval == highest_iv:
            return self._emit_on_position_change(trend, symbol, close_price)

        if lower_sig is None:
            return None

        action = lower_sig["action"]
        if trend > 0 and action == "buy":
            return self._emit_on_position_change(1, symbol, close_price)
        elif trend < 0 and action == "sell":
            return self._emit_on_position_change(-1, symbol, close_price)
        elif trend == 0:
            return self._emit_on_position_change(0, symbol, close_price)

        return None

    def _fuse_consensus(self, symbol: str, close_price: float = 0.0) -> Optional[Dict[str, Any]]:
        """Majority vote across all TF positions."""
        positions = list(self._tf_positions.values())
        n = len(positions)
        longs = sum(1 for p in positions if p > 0)
        shorts = sum(1 for p in positions if p < 0)
        threshold = n / 2.0

        if longs > threshold:
            fused = 1
        elif shorts > threshold:
            fused = -1
        else:
            fused = 0

        if fused != self._prev_fused_position:
            logger.info(
                "MultiTF CONSENSUS [%s] fused %+d→%+d (longs=%d shorts=%d/%d)",
                symbol, self._prev_fused_position, fused, longs, shorts, n,
            )

        return self._emit_on_position_change(fused, symbol, close_price)

    def _fuse_primary(
        self, sig: Optional[Dict[str, Any]], interval: str,
    ) -> Optional[Dict[str, Any]]:
        """Only signals from the primary TF are forwarded."""
        if interval != self._primary:
            return None
        return sig

    def _emit_on_position_change(
        self, new_pos: int, symbol: str, close_price: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        if new_pos == self._prev_fused_position:
            return None

        action: Optional[str] = None
        intent: Optional[str] = None
        if new_pos > 0 and self._prev_fused_position <= 0:
            action = "buy"
            intent = "open" if self._prev_fused_position == 0 else "reverse"
        elif new_pos < 0 and self._prev_fused_position >= 0:
            action = "sell"
            intent = "open" if self._prev_fused_position == 0 else "reverse"
        elif new_pos == 0:
            action = "sell" if self._prev_fused_position > 0 else "buy"
            intent = "close"

        self._prev_fused_position = new_pos
        if action is None:
            return None

        strat_names = " | ".join(
            f"{iv}:{self._adapters[iv].name}" for iv in self._sorted_intervals
        )
        return {
            "action": action,
            "intent": intent,
            "symbol": symbol,
            "price": close_price,
            "strategy": f"MultiTF[{self._mode}]({strat_names})",
        }

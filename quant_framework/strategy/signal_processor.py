"""Signal processing: strength scoring, decay, and multi-signal fusion.

Upgrades strategies from binary (buy/sell) to continuous confidence signals.
Key for position sizing proportional to conviction.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class ProcessedSignal:
    direction: int       # +1 long, -1 short, 0 flat
    strength: float      # 0.0 to 1.0 (conviction)
    raw_value: float     # Original indicator value (e.g., RSI value)
    decay_factor: float  # 1.0 if fresh, decays over time
    composite: float     # direction * strength * decay_factor

    @property
    def position_scale(self) -> float:
        return abs(self.composite)


class SignalDecay:
    """Exponential signal decay — older signals contribute less."""
    def __init__(self, half_life: int = 5):
        self.half_life = half_life
        self._lambda = np.log(2) / max(half_life, 1)

    def decay(self, bars_since_signal: int) -> float:
        return np.exp(-self._lambda * bars_since_signal)


class SignalStrength:
    """Convert raw indicator values to [0, 1] strength scores."""

    @staticmethod
    def from_zscore(z: float, cap: float = 3.0) -> float:
        return min(abs(z) / cap, 1.0)

    @staticmethod
    def from_percentile(value: float, history: np.ndarray, window: int = 100) -> float:
        if len(history) < 10:
            return 0.5
        recent = history[-window:]
        pct = np.sum(recent <= value) / len(recent)
        return abs(2 * pct - 1.0)

    @staticmethod
    def from_rsi(rsi: float) -> float:
        if rsi <= 30:
            return (30 - rsi) / 30.0
        elif rsi >= 70:
            return (rsi - 70) / 30.0
        return 0.0


class MultiSignalFusion:
    """Fuse multiple signals using IC-weighted combination."""

    def __init__(self):
        self._ic_history: Dict[str, List[float]] = {}

    def update_ic(self, signal_name: str, ic: float) -> None:
        if signal_name not in self._ic_history:
            self._ic_history[signal_name] = []
        self._ic_history[signal_name].append(ic)

    def get_weight(self, signal_name: str, lookback: int = 60) -> float:
        history = self._ic_history.get(signal_name, [])
        if len(history) < 5:
            return 1.0
        recent = history[-lookback:]
        icir = np.mean(recent) / max(np.std(recent, ddof=1), 1e-10)
        return max(icir, 0.0)

    def fuse(self, signals: Dict[str, ProcessedSignal]) -> ProcessedSignal:
        if not signals:
            return ProcessedSignal(0, 0.0, 0.0, 1.0, 0.0)

        total_weight = 0.0
        weighted_composite = 0.0

        for name, sig in signals.items():
            w = self.get_weight(name)
            weighted_composite += w * sig.composite
            total_weight += w

        if total_weight < 1e-10:
            return ProcessedSignal(0, 0.0, 0.0, 1.0, 0.0)

        composite = weighted_composite / total_weight
        direction = int(np.sign(composite))
        strength = min(abs(composite), 1.0)

        return ProcessedSignal(
            direction=direction, strength=strength,
            raw_value=composite, decay_factor=1.0, composite=composite,
        )

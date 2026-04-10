"""Immutable strategy context — frozen view of market state.

The strategy receives this instead of a raw mutable DataFrame.
frozen=True ensures strategies cannot accidentally modify market data.

For backward compatibility, StrategyContext.to_dataframe() returns a
read-only DataFrame copy for strategies that still expect pd.DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyContext:
    """Immutable snapshot of market state passed to strategy.on_bar().

    Attributes:
        bar_index: Current bar number (0-indexed from data start)
        timestamp: Current bar timestamp
        prices: Historical close prices up to current bar (T, N) or (T,) for single
        opens: Historical open prices (T, N) or (T,)
        highs: Historical high prices (T, N) or (T,)
        lows: Historical low prices (T, N) or (T,)
        volumes: Historical volume (T, N) or (T,)
        returns: Historical log returns (T, N) or (T,)
        current_weights: Current position weights (N,) — zeroes for single-asset
        nav: Current net asset value
        cash: Current cash balance
        symbols: Tuple of symbol names
        n_assets: Number of assets
        custom: Dict for strategy-specific data (e.g., funding rates)
    """

    bar_index: int
    timestamp: pd.Timestamp
    prices: np.ndarray          # (T,) or (T, N)
    opens: np.ndarray           # (T,) or (T, N)
    highs: np.ndarray           # (T,) or (T, N)
    lows: np.ndarray            # (T,) or (T, N)
    volumes: np.ndarray         # (T,) or (T, N)
    returns: np.ndarray         # (T,) or (T, N)
    current_weights: np.ndarray # (N,)
    nav: float = 0.0
    cash: float = 0.0
    symbols: Tuple[str, ...] = ()
    n_assets: int = 1
    custom: Dict[str, Any] = field(default_factory=dict)
    # Spread data for multi-asset (optional)
    spreads: Optional[np.ndarray] = None    # (T, N) bid-ask spread if available
    funding_rates: Optional[np.ndarray] = None  # (T,) or (T, N) funding rates

    def __post_init__(self) -> None:
        # Make arrays read-only to enforce immutability
        for attr in ("prices", "opens", "highs", "lows", "volumes", "returns",
                      "current_weights", "spreads", "funding_rates"):
            arr = getattr(self, attr)
            if isinstance(arr, np.ndarray):
                arr.flags.writeable = False
        # Freeze the custom dict to prevent mutation via reference
        if self.custom:
            from types import MappingProxyType
            object.__setattr__(self, "custom", MappingProxyType(dict(self.custom)))

    def to_dataframe(self, symbol: Optional[str] = None) -> pd.DataFrame:
        """Convert to read-only DataFrame for backward compatibility.

        Returns a COPY — mutations do not affect the context.
        """
        if self.prices.ndim == 1:
            df = pd.DataFrame({
                "Open": self.opens.copy(),
                "High": self.highs.copy(),
                "Low": self.lows.copy(),
                "Close": self.prices.copy(),
                "Volume": self.volumes.copy(),
            })
        else:
            idx = 0
            if symbol and symbol in self.symbols:
                idx = self.symbols.index(symbol)
            df = pd.DataFrame({
                "Open": self.opens[:, idx].copy(),
                "High": self.highs[:, idx].copy(),
                "Low": self.lows[:, idx].copy(),
                "Close": self.prices[:, idx].copy(),
                "Volume": self.volumes[:, idx].copy(),
            })
        return df

    @property
    def current_price(self) -> float:
        """Latest close price (single-asset convenience)."""
        if self.prices.ndim == 1:
            return float(self.prices[-1])
        return float(self.prices[-1, 0])

    @property
    def current_prices_dict(self) -> Dict[str, float]:
        """Latest prices as {symbol: price} dict."""
        if self.prices.ndim == 1:
            sym = self.symbols[0] if self.symbols else "unknown"
            return {sym: float(self.prices[-1])}
        return {
            sym: float(self.prices[-1, i])
            for i, sym in enumerate(self.symbols)
        }

"""
Cross-sectional momentum strategy.

Ranks N assets by momentum (close / close[lookback] - 1),
goes long top-K and short bottom-K with equal weight.
Market-neutral: sum(long weights) ≈ sum(short weights).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy

logger = logging.getLogger(__name__)


class CrossSectionalMomentum(BaseStrategy):
    """Cross-sectional momentum: long top-K, short bottom-K by momentum rank.

    Parameters
    ----------
    lookback : int
        Bars to compute momentum (close / close[lookback] - 1). Default 63.
    top_k : int
        Number of assets in long and short legs. Default 3.
    rebalance_freq : int
        Rebalance every N bars, starting with the first bar. Default 5.
    initial_capital : float
        Starting capital.
    capital_fraction : float
        Fraction of portfolio value allocated to positions.
    universe : UniverseManager, CryptoUniverse or callable, optional
        Point-in-time membership.  Symbols that are not members on the bar's
        date are neither ranked nor held (positions are closed at the next
        rebalance).  A ``UniverseManager`` is queried with
        ``get_universe(date)``, a ``CryptoUniverse`` with
        ``is_delisted(symbol, date)``, and a callable as ``universe(date)``
        returning the member symbols.  Without it every symbol passed in is
        tradeable on every bar, so a list picked with hindsight (today's
        survivors) carries survivorship bias.
    """

    kernel_name = None  # No kernel fast-path for cross-sectional

    def __init__(
        self,
        lookback: int = 63,
        top_k: int = 3,
        rebalance_freq: int = 5,
        initial_capital: float = 1_000_000,
        capital_fraction: float = 0.95,
        universe: Any = None,
        **kwargs: Any,
    ):
        super().__init__(
            name="CrossSectionalMomentum",
            initial_capital=initial_capital,
            capital_fraction=capital_fraction,
            **kwargs,
        )
        self.lookback = lookback
        self.top_k = top_k
        self.rebalance_freq = rebalance_freq
        self.universe = universe
        self._min_lookback = lookback + 1
        self._bar_count = 0
        if universe is None:
            logger.warning(
                "CrossSectionalMomentum has no point-in-time universe: all symbols are ranked on "
                "every bar, so a hand-picked list of current survivors biases results upward. "
                "Pass universe=UniverseManager/CryptoUniverse/callable to filter by date."
            )

    def _members(self, symbols, current_date) -> set:
        """Symbols in the tradeable universe on current_date."""
        if self.universe is None:
            return set(symbols)
        if hasattr(self.universe, "is_delisted"):
            return {s for s in symbols if not self.universe.is_delisted(s, current_date)}
        get_universe = getattr(self.universe, "get_universe", None)
        members = get_universe(current_date) if get_universe is not None else self.universe(current_date)
        return set(symbols) & set(members)

    # ------------------------------------------------------------------
    # BaseStrategy interface
    # ------------------------------------------------------------------

    def on_bar(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Union[Dict, List[Dict]]:
        """Generate cross-sectional long/short signals.

        Expects *data* as ``Dict[symbol, DataFrame]`` (multi-asset mode).
        Each DataFrame must contain a ``'close'`` column indexed by date.
        """
        self._bar_count += 1

        # Only operate in multi-symbol mode
        if not isinstance(data, dict):
            return []

        if current_prices is None:
            current_prices = {}

        # ---- 1. Compute momentum for each symbol in the universe ----
        members = self._members(data.keys(), current_date)
        momentums: Dict[str, float] = {}
        for symbol, df in data.items():
            if symbol not in members or len(df) < self.lookback + 1:
                continue
            close = df["close"].values
            past_close = close[-(self.lookback + 1)]
            cur_close = close[-1]
            if past_close <= 0 or not np.isfinite(past_close) or not np.isfinite(cur_close):
                continue
            mom = cur_close / past_close - 1.0
            if np.isfinite(mom):
                momentums[symbol] = mom

        if len(momentums) < 2 * self.top_k:
            return []

        # ---- 2. Rank and select top/bottom K ----
        sorted_symbols = sorted(momentums, key=momentums.get, reverse=True)  # type: ignore[arg-type]
        long_symbols = sorted_symbols[: self.top_k]
        short_symbols = sorted_symbols[-self.top_k :]

        # ---- 3. Only rebalance every rebalance_freq bars (bars 1, 1 + freq, ...) ----
        if (self._bar_count - 1) % self.rebalance_freq != 0:
            return []

        # ---- 4. Compute target positions (equal weight, market-neutral) ----
        signals: List[Dict] = []

        # Half of allocated capital to each leg
        leg_capital = self.portfolio_value * self._capital_fraction / 2.0
        n_long = len(long_symbols)
        n_short = len(short_symbols)

        if n_long == 0 or n_short == 0:
            return []

        per_long = leg_capital / n_long
        per_short = leg_capital / n_short

        # Close existing positions not in new target set
        target_set = set(long_symbols) | set(short_symbols)
        for symbol, pos in list(self.positions.items()):
            if symbol not in target_set and pos != 0:
                price = current_prices.get(symbol)
                if price is None and symbol in data:
                    close_series = data[symbol].get("close")
                    if close_series is not None and len(close_series) > 0:
                        price = float(close_series.iloc[-1])
                if not price or price <= 0:
                    continue
                if pos > 0:
                    signals.append({"action": "sell", "symbol": symbol, "shares": abs(pos)})
                else:
                    signals.append({"action": "buy", "symbol": symbol, "shares": abs(pos)})

        # Long leg
        for symbol in long_symbols:
            price = current_prices.get(symbol)
            if price is None and symbol in data:
                price = float(data[symbol]["close"].iloc[-1])
            if price is None or price <= 0:
                continue
            target_shares = int(per_long / price)
            if target_shares <= 0:
                continue
            current_pos = self.positions.get(symbol, 0)
            delta = target_shares - current_pos
            if delta > 0:
                signals.append({"action": "buy", "symbol": symbol, "shares": delta})
            elif delta < 0:
                signals.append({"action": "sell", "symbol": symbol, "shares": abs(delta)})

        # Short leg
        for symbol in short_symbols:
            price = current_prices.get(symbol)
            if price is None and symbol in data:
                price = float(data[symbol]["close"].iloc[-1])
            if price is None or price <= 0:
                continue
            target_shares = -int(per_short / price)  # negative = short
            if target_shares >= 0:
                continue
            current_pos = self.positions.get(symbol, 0)
            delta = target_shares - current_pos
            if delta < 0:
                signals.append({"action": "sell", "symbol": symbol, "shares": abs(delta)})
            elif delta > 0:
                signals.append({"action": "buy", "symbol": symbol, "shares": delta})

        return signals

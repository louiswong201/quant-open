"""Pairs/Statistical Arbitrage Strategy.

Trades the spread between two cointegrated assets using z-score mean reversion.
Requires multi-symbol input (Dict[str, DataFrame]).
"""
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union
from .base_strategy import BaseStrategy


class PairsTradingStrategy(BaseStrategy):
    """Cointegration-based pairs trading.

    Entry: z-score of spread > entry_z (short spread) or < -entry_z (long spread)
    Exit: z-score crosses back within exit_z of zero
    """

    def __init__(
        self,
        name: str = "PairsTrading",
        initial_capital: float = 1_000_000,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        hedge_ratio_window: int = 60,
    ):
        super().__init__(name, initial_capital)
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.hedge_ratio_window = hedge_ratio_window
        self._min_lookback = max(lookback, hedge_ratio_window) + 1

    def on_bar(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Union[Dict, List[Dict]]:
        if not isinstance(data, dict) or len(data) < 2:
            return {"action": "hold"}

        symbols = list(data.keys())
        sym_a, sym_b = symbols[0], symbols[1]
        if sym_a == sym_b:
            return {"action": "hold"}
        df_a, df_b = data[sym_a], data[sym_b]

        if len(df_a) < self._min_lookback or len(df_b) < self._min_lookback:
            return {"action": "hold"}

        # Compute hedge ratio via OLS on rolling window
        close_a = df_a["close"].values[-self.hedge_ratio_window:]
        close_b = df_b["close"].values[-self.hedge_ratio_window:]

        if np.std(close_b) < 1e-10:
            return {"action": "hold"}

        # Simple hedge ratio: beta = cov(a,b) / var(b)
        beta = np.cov(close_a, close_b)[0, 1] / np.var(close_b, ddof=1)

        # Spread = A - beta * B
        spread_window = df_a["close"].values[-self.lookback:] - beta * df_b["close"].values[-self.lookback:]
        spread_mean = np.mean(spread_window)
        spread_std = np.std(spread_window, ddof=1)

        if spread_std < 1e-10:
            return {"action": "hold"}

        current_spread = float(df_a["close"].iloc[-1]) - beta * float(df_b["close"].iloc[-1])
        z = (current_spread - spread_mean) / spread_std

        holdings_a = self.positions.get(sym_a, 0)
        holdings_b = self.positions.get(sym_b, 0)
        in_position = holdings_a != 0 or holdings_b != 0

        signals = []

        if not in_position:
            if z > self.entry_z:
                # Spread too high: short A, long B
                signals.append({"action": "sell", "symbol": sym_a, "metadata": {"direction": "short_open", "pair": sym_b}})
                signals.append({"action": "buy", "symbol": sym_b, "metadata": {"direction": "long_open", "pair": sym_a}})
            elif z < -self.entry_z:
                # Spread too low: long A, short B
                signals.append({"action": "buy", "symbol": sym_a, "metadata": {"direction": "long_open", "pair": sym_b}})
                signals.append({"action": "sell", "symbol": sym_b, "metadata": {"direction": "short_open", "pair": sym_a}})
        else:
            # Exit when z-score reverts
            if abs(z) < self.exit_z:
                if holdings_a > 0:
                    signals.append({"action": "sell", "symbol": sym_a, "shares": abs(holdings_a)})
                elif holdings_a < 0:
                    signals.append({"action": "buy", "symbol": sym_a, "shares": abs(holdings_a), "metadata": {"direction": "short_close"}})
                if holdings_b > 0:
                    signals.append({"action": "sell", "symbol": sym_b, "shares": abs(holdings_b)})
                elif holdings_b < 0:
                    signals.append({"action": "buy", "symbol": sym_b, "shares": abs(holdings_b), "metadata": {"direction": "short_close"}})

        return signals if signals else [{"action": "hold"}]

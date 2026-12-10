"""Machine Learning Strategy Framework.

Users provide a sklearn-compatible model + feature columns.
The strategy calls model.predict() to generate signals.
"""
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union
from .base_strategy import BaseStrategy


class MLStrategy(BaseStrategy):
    """Sklearn-based signal generation.

    The model predicts direction: >0 = buy, <0 = sell, ~0 = hold.
    Supports any sklearn estimator with .predict() method.
    """

    def __init__(
        self,
        model: Any,
        feature_cols: List[str],
        name: str = "MLStrategy",
        initial_capital: float = 1_000_000,
        retrain_interval: int = 0,
        prediction_threshold: float = 0.0,
        lookback: int = 252,
    ):
        super().__init__(name, initial_capital)
        self.model = model
        self.feature_cols = feature_cols
        self.retrain_interval = retrain_interval
        self.prediction_threshold = prediction_threshold
        self._min_lookback = lookback
        self._bars_since_retrain = 0
        self._is_fitted = False

    def on_bar(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Union[Dict, List[Dict]]:
        if isinstance(data, dict):
            symbol = next(iter(data))
            df = data[symbol]
        else:
            df = data
            symbol = df.attrs.get("symbol", "ASSET") if hasattr(df, "attrs") else "ASSET"

        if len(df) < self._min_lookback:
            return {"action": "hold"}

        # Check feature availability
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            return {"action": "hold"}

        # Auto-retrain if interval set
        if self.retrain_interval > 0 and self._bars_since_retrain >= self.retrain_interval:
            self._fit(df)
            self._bars_since_retrain = 0
        self._bars_since_retrain += 1

        # Fit on first call if not fitted
        if not self._is_fitted:
            self._fit(df)

        # Predict
        try:
            features = df[self.feature_cols].iloc[-1:].values
            if np.any(np.isnan(features)):
                return {"action": "hold"}
            pred = float(self.model.predict(features)[0])
        except Exception:
            return {"action": "hold"}

        holdings = self.positions.get(symbol, 0)

        if pred > self.prediction_threshold and holdings <= 0:
            if holdings < 0:
                return {"action": "buy", "symbol": symbol, "shares": abs(holdings), "metadata": {"direction": "short_close"}}
            return {"action": "buy", "symbol": symbol}
        elif pred < -self.prediction_threshold and holdings >= 0:
            if holdings > 0:
                return {"action": "sell", "symbol": symbol, "shares": abs(holdings)}
            return {"action": "sell", "symbol": symbol, "metadata": {"direction": "short_open"}}

        return {"action": "hold"}

    def _fit(self, df: pd.DataFrame) -> None:
        """Fit the model on available data."""
        try:
            X = df[self.feature_cols].dropna()
            if len(X) < 30:
                return
            # Target: direction of the next bar's return, the move a signal at
            # this bar's close trades.  The last row's label is not known yet,
            # so shift(-1) leaves it NaN and it is dropped from training.
            next_returns = df["close"].pct_change().shift(-1)
            y = np.sign(next_returns.reindex(X.index).dropna())
            X = X.loc[y.index]
            if len(X) < 30:
                return
            self.model.fit(X.values, y.values)
            self._is_fitted = True
        except Exception:
            pass

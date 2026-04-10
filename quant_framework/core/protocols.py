"""Protocol-based interfaces for structural subtyping.

Unlike ABC inheritance, Protocol allows any class with matching methods
to satisfy the interface — enabling duck typing with type checker support.

Modeled after Apex Quant's Strategy Protocol + RiskCheck Protocol pattern.
"""

from __future__ import annotations

from typing import (
    Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union,
    runtime_checkable,
)

import numpy as np
import pandas as pd


@runtime_checkable
class StrategyProtocol(Protocol):
    """Any object with these methods can be used as a strategy.

    This is a structural type — no inheritance required.
    Classes that implement on_bar with the right signature automatically satisfy it.
    """

    @property
    def name(self) -> str: ...

    @property
    def min_lookback(self) -> int: ...

    def on_bar(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Union[Dict, List[Dict], None]: ...


@runtime_checkable
class CostModelProtocol(Protocol):
    """Interface for cost estimation models."""

    def commission(self, notional: float, is_taker: bool = True) -> float: ...

    def holding_cost(self, position_notional: float, hours_held: float = 24.0,
                     is_short: bool = False, funding_rate: float = 0.0) -> float: ...


@runtime_checkable
class RiskCheckProtocol(Protocol):
    """Interface for individual risk checks.

    Each check returns a RiskCheckResult (pass/fail with details).
    RiskManager orchestrates multiple checks in priority order.
    """

    @property
    def name(self) -> str: ...

    def check(
        self,
        signal: Dict[str, Any],
        *,
        cash: float,
        positions: Dict[str, float],
        current_prices: Dict[str, float],
        nav: float,
        **kwargs: Any,
    ) -> "RiskCheckResult": ...


@runtime_checkable
class BrokerProtocol(Protocol):
    """Interface for broker implementations."""

    def submit_order(self, signal: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_positions(self) -> Dict[str, Union[int, float]]: ...
    def get_cash(self) -> float: ...
    def get_account_summary(self) -> Dict[str, Any]: ...


@runtime_checkable
class DataProviderProtocol(Protocol):
    """Interface for data provision."""

    def load_data(
        self, symbol: str, start_date: str, end_date: str
    ) -> pd.DataFrame: ...

    def get_latest_price(self, symbol: str) -> Optional[float]: ...


@runtime_checkable
class BacktestConfigProtocol(Protocol):
    """Minimal interface for backtest configuration.

    Decouples core/ and broker/ from importing backtest/config.py directly.
    BacktestConfig naturally satisfies this protocol (structural typing).
    """

    commission_pct_buy: float
    commission_pct_sell: float
    slippage_bps_buy: float
    slippage_bps_sell: float
    allow_short: bool
    allow_fractional_shares: bool
    leverage: float
    bars_per_year: float
    interval: str

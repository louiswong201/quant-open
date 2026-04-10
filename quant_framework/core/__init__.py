from __future__ import annotations

from .actions import (
    BuySignal,
    CancelSignal,
    NoAction,
    OrderType,
    SellSignal,
    Signal,
    signal_from_dict,
)
from .asset_types import AssetClass
from .errors import (
    BacktestError,
    CalibrationError,
    ConfigError,
    DataError,
    LiveTradingError,
    OrderError,
    QuantFrameworkError,
    RiskBreachError,
)
from .context import StrategyContext
from .costs import CostModel, CryptoFuturesCost, CryptoSpotCost, USEquityCost
from .margin import (
    CryptoFuturesMargin,
    CryptoSpotMargin,
    MarginModel,
    RegTMargin,
)
from .market_hours import MarketCalendar
from .pdt_tracker import PDTTracker
from .protocols import (
    BrokerProtocol,
    CostModelProtocol,
    DataProviderProtocol,
    RiskCheckProtocol,
    StrategyProtocol,
)
from .quant_config import QuantConfig, RiskLimits, ResearchConfig
from .symbol_spec import SymbolSpec

__all__ = [
    # Protocols
    "BrokerProtocol",
    "CostModelProtocol",
    "DataProviderProtocol",
    "RiskCheckProtocol",
    "StrategyProtocol",
    # Actions / Signals
    "BuySignal",
    "CancelSignal",
    "NoAction",
    "OrderType",
    "SellSignal",
    "Signal",
    "signal_from_dict",
    # Context
    "StrategyContext",
    # Existing
    "AssetClass",
    "CostModel",
    "CryptoFuturesCost",
    "CryptoSpotCost",
    "CryptoFuturesMargin",
    "CryptoSpotMargin",
    "MarginModel",
    "MarketCalendar",
    "PDTTracker",
    "RegTMargin",
    "SymbolSpec",
    "USEquityCost",
    # Unified config
    "QuantConfig",
    "RiskLimits",
    "ResearchConfig",
    # Errors
    "BacktestError",
    "CalibrationError",
    "ConfigError",
    "DataError",
    "LiveTradingError",
    "OrderError",
    "QuantFrameworkError",
    "RiskBreachError",
]

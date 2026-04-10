"""Unified QuantConfig — single entry point for all framework configuration.

Wraps BacktestConfig + risk + research settings into one frozen dataclass.
Supports YAML loading and preset factory methods.

NOTE: This module uses TYPE_CHECKING guard for BacktestConfig import
to maintain the correct dependency direction (core/ must not depend on
backtest/ at runtime). BacktestConfig satisfies BacktestConfigProtocol
via structural typing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from ..backtest.config import BacktestConfig


@dataclass(frozen=True)
class RiskLimits:
    """Risk configuration subset."""
    max_leverage: float = 3.0
    max_position_weight: float = 0.25
    max_drawdown_pct: float = 0.15
    max_daily_loss_pct: float = 0.05
    max_daily_turnover: float = 0.50
    max_positions: int = 50
    max_order_notional: float = 1_000_000.0
    fat_finger_limit: float = 5_000_000.0


@dataclass(frozen=True)
class ResearchConfig:
    """Research / validation configuration."""
    n_wfo_folds: int = 5
    wfo_train_ratio: float = 0.6
    n_permutations: int = 1000
    significance_level: float = 0.05
    min_oos_sharpe: float = 0.0
    min_is_ratio: float = 0.5
    random_seed: int = 42


def _default_backtest_config():
    """Lazy factory — imports BacktestConfig only when QuantConfig is instantiated."""
    from ..backtest.config import BacktestConfig
    return BacktestConfig()


@dataclass(frozen=True)
class QuantConfig:
    """Root configuration — aggregates all sub-configs.

    Usage:
        # From preset
        config = QuantConfig.crypto_default()

        # From YAML
        config = QuantConfig.from_yaml("config.yaml")

        # Manual
        config = QuantConfig(
            backtest=BacktestConfig.crypto(leverage=2.0, interval="4h"),
            risk=RiskLimits(max_leverage=2.0),
            research=ResearchConfig(n_permutations=2000),
        )
    """

    backtest: "BacktestConfig" = field(default_factory=lambda: _default_backtest_config())
    risk: RiskLimits = field(default_factory=RiskLimits)
    research: ResearchConfig = field(default_factory=ResearchConfig)

    @staticmethod
    def _lazy_bt():
        """Lazy import to avoid core/ → backtest/ dependency at module level."""
        from ..backtest.config import BacktestConfig
        return BacktestConfig

    @classmethod
    def crypto_default(
        cls,
        leverage: float = 1.0,
        interval: str = "1d",
        stop_loss_pct: Optional[float] = None,
    ) -> QuantConfig:
        """Crypto preset with sensible defaults."""
        BTC = cls._lazy_bt()
        return cls(
            backtest=BTC.crypto(
                leverage=leverage,
                interval=interval,
                stop_loss_pct=stop_loss_pct,
            ),
            risk=RiskLimits(
                max_leverage=leverage * 1.5,
                max_drawdown_pct=0.15,
            ),
        )

    @classmethod
    def stock_default(
        cls,
        leverage: float = 1.0,
        interval: str = "1d",
        stop_loss_pct: Optional[float] = None,
    ) -> QuantConfig:
        BTC = cls._lazy_bt()
        return cls(
            backtest=BTC.stock_ibkr(
                leverage=leverage,
                interval=interval,
                stop_loss_pct=stop_loss_pct,
            ),
            risk=RiskLimits(
                max_leverage=leverage * 1.2,
                max_position_weight=0.10,
            ),
        )

    @classmethod
    def from_yaml(cls, path: str) -> QuantConfig:
        """Load from YAML file with optional nested sections."""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        bt_data = data.get("backtest", {})
        risk_data = data.get("risk", {})
        research_data = data.get("research", {})

        import dataclasses

        BTC = cls._lazy_bt()
        bt_fields = {f.name for f in dataclasses.fields(BTC)}
        bt = BTC(**{k: v for k, v in bt_data.items() if k in bt_fields}) if bt_data else BTC()

        risk_fields = {f.name for f in dataclasses.fields(RiskLimits)}
        risk = RiskLimits(**{k: v for k, v in risk_data.items() if k in risk_fields}) if risk_data else RiskLimits()

        res_fields = {f.name for f in dataclasses.fields(ResearchConfig)}
        research = ResearchConfig(**{k: v for k, v in research_data.items() if k in res_fields}) if research_data else ResearchConfig()

        return cls(backtest=bt, risk=risk, research=research)

    @property
    def ann_factor(self) -> float:
        """Annualization factor from backtest config."""
        return self.backtest.bars_per_year

    @property
    def interval(self) -> str:
        return self.backtest.interval

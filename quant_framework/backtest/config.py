"""
Backtest configuration: costs, execution, leverage, shorting, stop-loss, funding.

Unified config that brings the Numba-kernel-level realism (leverage, margin,
stop-loss, funding/borrow costs) into the framework engine, eliminating the
dual-backtest divergence between BacktestEngine and examples/.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, Optional

_CRYPTO_ASSET_CLASSES = ("crypto_perp", "crypto_spot", "crypto_inverse")
_ASSET_CLASSES = _CRYPTO_ASSET_CLASSES + ("us_equity", "us_equity_margin")

# Binance USDT-M VIP0 fee schedule.
_BINANCE_MAKER = 0.0002
_BINANCE_TAKER = 0.0005
# Flat proportional rate for asset classes without a modelled fee schedule.
_DEFAULT_PROPORTIONAL_COMMISSION = 0.001

_BARS_PER_YEAR_CRYPTO = {
    "1m": 525_600, "5m": 105_120, "15m": 35_040,
    "1h": 8_760, "4h": 2_190, "1d": 365,
}
_BARS_PER_YEAR_STOCK = {
    "1m": 98_280, "5m": 19_656, "15m": 6_552,
    "1h": 1_764, "4h": 441, "1d": 252,
}
_BARS_PER_DAY_CRYPTO = {
    "1m": 1440, "5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1,
}
_BARS_PER_DAY_STOCK = {
    "1m": 390, "5m": 78, "15m": 26, "1h": 7, "4h": 2, "1d": 1,
}
_VALID_INTERVALS = ("1m", "5m", "15m", "1h", "4h", "1d")


def safe_stop_loss(leverage: float) -> float:
    """Conservative stop-loss that scales inversely with leverage.

    Single source of truth — used by both run_production_scan.py and
    run_live_trading.py.  Do NOT duplicate this logic elsewhere.
    """
    if leverage <= 1:
        return 0.40
    return min(0.40, 0.80 / leverage)


class _ScheduleRate(float):
    """A commission rate derived from the fee schedule rather than passed in.

    ``dataclasses.replace`` copies field values into a new instance; this
    marker lets ``__post_init__`` re-derive the rate there (so a changed
    ``maker_ratio`` or taker fee takes effect) while caller-set rates stay put.
    """

    __slots__ = ()


@dataclass(frozen=True)
class BacktestConfig:
    """
    Unified backtest configuration — costs, execution, leverage, risk controls.

    Supports arbitrary bar intervals via ``interval``, ``bars_per_year``, and
    ``bars_per_day`` which control annualization and per-bar cost scaling.

    Commission: every engine (Rust kernel, ``BacktestEngine``,
    ``UnifiedEngine``) charges ``effective_commission_pct_buy/sell``.  An
    explicit ``commission_pct_buy/sell`` always wins; left unset they follow
    the asset-class fee schedule (``schedule_commission_pct``).
    """

    # -- Asset class (V5) ------------------------------------------------
    asset_class: str = "crypto_perp"  # one of _ASSET_CLASSES
    margin_model_type: str = "default"  # "default"|"crypto_futures"|"reg_t"|"spot"

    # -- Market fill mode ------------------------------------------------
    market_fill_mode: str = "next_open"

    # -- Commission: maker/taker fee schedule (crypto asset classes) -----
    # Binance VIP0: maker 2bps, taker 5bps (NOT 4bps).  maker_ratio is the
    # expected share of maker (resting limit) fills; market orders always
    # pay taker, so it defaults to 0.
    commission_pct_maker: float = _BINANCE_MAKER
    commission_pct_taker: float = _BINANCE_TAKER
    maker_ratio: float = 0.0

    # -- Commission: US equity IBKR fixed (V5) ----------------------------
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    exchange_fee_per_share: float = 0.003

    # -- Margin interest (V5) --------------------------------------------
    margin_interest_rate: float = 0.0583

    # -- Commission (proportion, 0.001 = 0.1%) ---------------------------
    # None = derive from the fee schedule; after construction these always
    # hold the effective rate.
    commission_pct_buy: Optional[float] = None
    commission_pct_sell: Optional[float] = None
    commission_fixed_buy: float = 0.0
    commission_fixed_sell: float = 0.0

    # -- Slippage (bps or fixed) -----------------------------------------
    slippage_bps_buy: float = 0.0
    slippage_bps_sell: float = 0.0
    slippage_fixed_buy: float = 0.0
    slippage_fixed_sell: float = 0.0

    # -- Liquidity / market impact ---------------------------------------
    max_participation_rate: float = 1.0
    impact_bps_buy_coeff: float = 0.0
    impact_bps_sell_coeff: float = 0.0
    impact_exponent: float = 0.5  # Almgren-Chriss sqrt model (canonical)
    adaptive_impact: bool = False
    impact_vol_window: int = 20
    impact_vol_ref: float = 0.02
    # Permanent/temporary impact split (Almgren-Chriss 2005)
    # permanent_frac: fraction of total impact that is permanent (moves the
    # equilibrium price). Temporary impact recovers within 1-5 bars.
    # In crypto: permanent ~30-50% of total (thin books, fast information).
    # In equities: permanent ~10-30% (deep books, slower price discovery).
    impact_permanent_frac: float = 0.4

    # -- Leverage --------------------------------------------------------
    leverage: float = 1.0
    allow_fractional_shares: bool = False

    # -- Shorting --------------------------------------------------------
    allow_short: bool = False

    # -- Stop-loss / take-profit -----------------------------------------
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    trailing_stop_pct: Optional[float] = None
    stop_loss_slippage_pct: float = 0.005

    # -- Funding / borrow costs ------------------------------------------
    # funding_mode:
    #   "historical" — signed per-bar rates (long pays a positive rate, short
    #     receives it).  ``daily_funding_rate`` is unused; pass a funding array.
    #   "constant_unsigned" — named stress: both sides pay ``daily_funding_rate``.
    #     funding_leverage_scaling adds the super-linear surcharge of
    #     kernel_common.scale_funding_for_leverage on top.
    funding_mode: str = "constant_unsigned"
    daily_funding_rate: float = 0.0
    funding_leverage_scaling: bool = True
    funding_scale: float = 1.0
    short_borrow_rate_annual: float = 0.0
    borrow_rates_by_symbol: Optional[Dict[str, float]] = None

    # -- Margin / liquidation --------------------------------------------
    initial_margin_pct: float = 1.0
    maintenance_margin_pct: float = 0.0
    liquidation_threshold_pct: float = 0.80
    liquidation_penalty_bps: float = 50.0  # Extra slippage on liquidation (cascade effect)

    # -- Position sizing -------------------------------------------------
    position_fraction: float = 1.0
    auto_scale_position_fraction: bool = True

    # -- Auto position sizing (match live behavior) ----------------------
    auto_position_sizing: bool = False
    default_position_fraction: float = 0.95

    # -- Pre-trade risk checks (match live RiskGate) ---------------------
    use_pretrade_risk: bool = False
    risk_max_order_notional: float = 1_000_000.0
    risk_max_leverage: float = 3.0
    risk_max_concentration: float = 0.50

    # -- Bar interval / annualization ------------------------------------
    interval: str = "1d"
    bars_per_year: float = 252.0
    bars_per_day: float = 1.0

    # -- Execution reporting ---------------------------------------------
    auto_export_execution_report: bool = False
    execution_report_path: str = "docs/execution_divergence_report.md"

    def __post_init__(self) -> None:
        if self.funding_mode not in ("historical", "constant_unsigned"):
            raise ValueError(
                f"funding_mode must be 'historical' or 'constant_unsigned', "
                f"got '{self.funding_mode}'"
            )
        if self.funding_scale < 0:
            raise ValueError(f"funding_scale must be >= 0, got {self.funding_scale}")
        if self.market_fill_mode not in ("next_open", "current_close"):
            raise ValueError(
                f"market_fill_mode must be 'next_open' or 'current_close', "
                f"got '{self.market_fill_mode}'"
            )
        if self.asset_class not in _ASSET_CLASSES:
            raise ValueError(f"asset_class must be one of {_ASSET_CLASSES}, got '{self.asset_class}'")
        if not (0.0 <= self.maker_ratio <= 1.0):
            raise ValueError(f"maker_ratio must be in [0, 1], got {self.maker_ratio}")
        schedule = self.schedule_commission_pct
        for name in ("commission_pct_buy", "commission_pct_sell"):
            v = getattr(self, name)
            if v is None or isinstance(v, _ScheduleRate):
                object.__setattr__(self, name, _ScheduleRate(schedule))
        _NON_NEG = (
            "commission_pct_maker", "commission_pct_taker",
            "commission_pct_buy", "commission_pct_sell",
            "commission_fixed_buy", "commission_fixed_sell",
            "slippage_bps_buy", "slippage_bps_sell",
            "slippage_fixed_buy", "slippage_fixed_sell",
            "daily_funding_rate", "short_borrow_rate_annual",
            "stop_loss_slippage_pct", "initial_margin_pct",
            "maintenance_margin_pct", "liquidation_threshold_pct",
        )
        for name in _NON_NEG:
            v = getattr(self, name)
            if v < 0:
                raise ValueError(f"{name} must be >= 0, got {v}")

        if self.leverage < 1.0:
            raise ValueError(f"leverage must be >= 1.0, got {self.leverage}")
        if not (0.0 < self.max_participation_rate <= 1.0):
            raise ValueError(
                f"max_participation_rate must be in (0, 1], got {self.max_participation_rate}"
            )
        if self.impact_exponent <= 0:
            raise ValueError(f"impact_exponent must be > 0, got {self.impact_exponent}")
        if self.impact_vol_window <= 1:
            raise ValueError(f"impact_vol_window must be > 1, got {self.impact_vol_window}")
        if self.impact_vol_ref <= 0:
            raise ValueError(f"impact_vol_ref must be > 0, got {self.impact_vol_ref}")
        if self.stop_loss_pct is not None and not (0.0 < self.stop_loss_pct <= 1.0):
            raise ValueError(f"stop_loss_pct must be in (0, 1], got {self.stop_loss_pct}")
        if self.take_profit_pct is not None and self.take_profit_pct < 0:
            raise ValueError(f"take_profit_pct must be >= 0 (0 = no take profit), got {self.take_profit_pct}")
        if self.trailing_stop_pct is not None and not (0.0 < self.trailing_stop_pct <= 1.0):
            raise ValueError(f"trailing_stop_pct must be in (0, 1], got {self.trailing_stop_pct}")
        if not (0.0 < self.position_fraction <= 1.0):
            raise ValueError(f"position_fraction must be in (0, 1], got {self.position_fraction}")
        self._warn_contradictory_commission(schedule)

    def _warn_contradictory_commission(self, schedule: float) -> None:
        custom_schedule = (
            self.commission_pct_maker != _BINANCE_MAKER
            or self.commission_pct_taker != _BINANCE_TAKER
            or self.maker_ratio != 0.0
        )
        if not custom_schedule:
            return
        if self.asset_class not in _CRYPTO_ASSET_CLASSES:
            warnings.warn(
                f"commission_pct_maker/taker and maker_ratio only apply to crypto asset "
                f"classes; asset_class='{self.asset_class}' charges commission_pct_buy/sell "
                f"({self.commission_pct_buy:.4%}/{self.commission_pct_sell:.4%})",
                stacklevel=4,
            )
            return
        overriding = [
            name for name in ("commission_pct_buy", "commission_pct_sell")
            if not isinstance(getattr(self, name), _ScheduleRate)
            and not math.isclose(getattr(self, name), schedule, rel_tol=1e-9, abs_tol=1e-15)
        ]
        if overriding:
            warnings.warn(
                f"{' and '.join(overriding)} override the maker/taker schedule "
                f"(maker_ratio={self.maker_ratio}, maker={self.commission_pct_maker}, "
                f"taker={self.commission_pct_taker} -> {schedule:.4%}); the schedule is ignored",
                stacklevel=4,
            )

    # -- Dynamic cost helpers --------------------------------------------

    def effective_slippage_bps(self, side: str) -> float:
        """Leverage-scaled slippage: base * sqrt(leverage)."""
        base = self.slippage_bps_buy if side == "buy" else self.slippage_bps_sell
        return base * math.sqrt(self.leverage)

    def daily_funding_cost(self) -> float:
        """Per-day funding cost rate.

        Binance funding rate is per-contract (fixed), NOT scaled by user leverage.
        The position notional scales with leverage, but the RATE itself is constant.
        """
        return self.daily_funding_rate

    def borrow_rate_for(self, symbol: str) -> float:
        """Per-bar borrow cost for short positions."""
        if self.borrow_rates_by_symbol and symbol in self.borrow_rates_by_symbol:
            annual = self.borrow_rates_by_symbol[symbol]
        else:
            annual = self.short_borrow_rate_annual
        return annual / self.bars_per_year

    # -- Factory methods -------------------------------------------------

    @classmethod
    def from_legacy_rate(cls, commission_rate: float) -> BacktestConfig:
        """Backward-compatible: symmetric proportional commission only.

        ``commission_rate`` is charged on every fill by all engines.
        """
        return cls(
            asset_class="crypto_perp",
            commission_pct_buy=commission_rate,
            commission_pct_sell=commission_rate,
        )

    @classmethod
    def conservative(cls) -> BacktestConfig:
        """Conservative preset: slightly above typical live costs.

        0.15% commission and 5 bps slippage per side.
        """
        return cls(
            asset_class="crypto_perp",
            commission_pct_buy=0.0015,
            commission_pct_sell=0.0015,
            slippage_bps_buy=5.0,
            slippage_bps_sell=5.0,
        )

    @classmethod
    def crypto(
        cls,
        leverage: float = 1.0,
        stop_loss_pct: Optional[float] = None,
        interval: str = "1d",
        maker_ratio: float = 0.0,
    ) -> BacktestConfig:
        """Binance-style crypto preset. Supports any interval (1m/5m/15m/1h/4h/1d).

        USDT-M perp, VIP0 fees (maker 2 bps / taker 5 bps).  Commission is
        the taker fee unless ``maker_ratio`` says some fills rest as maker
        orders.  3 bps slippage.  Funding is historical and signed: pass a
        per-bar rate array.  The old constant 0.03%/day both-sides charge is
        ``crypto_constant_funding_stress()``.
        """
        bpy = _BARS_PER_YEAR_CRYPTO.get(interval, 365)
        bpd = _BARS_PER_DAY_CRYPTO.get(interval, 1)
        return cls(
            asset_class="crypto_perp",
            slippage_bps_buy=3.0,
            slippage_bps_sell=3.0,
            leverage=leverage,
            allow_short=True,
            allow_fractional_shares=True,
            funding_mode="historical",
            daily_funding_rate=0.0,
            funding_leverage_scaling=False,
            stop_loss_pct=stop_loss_pct,
            liquidation_threshold_pct=0.80,
            commission_pct_maker=_BINANCE_MAKER,
            commission_pct_taker=_BINANCE_TAKER,
            maker_ratio=maker_ratio,
            interval=interval,
            bars_per_year=float(bpy),
            bars_per_day=float(bpd),
        )

    @classmethod
    def crypto_constant_funding_stress(
        cls,
        leverage: float = 1.0,
        stop_loss_pct: Optional[float] = None,
        interval: str = "1d",
        maker_ratio: float = 0.0,
    ) -> BacktestConfig:
        """Named stress: 0.03%/day unsigned funding, both sides pay."""
        cfg = cls.crypto(
            leverage=leverage, stop_loss_pct=stop_loss_pct,
            interval=interval, maker_ratio=maker_ratio,
        )
        return replace(
            cfg,
            funding_mode="constant_unsigned",
            daily_funding_rate=0.0003,
            funding_leverage_scaling=True,
        )

    @classmethod
    def stock_ibkr(
        cls,
        leverage: float = 1.0,
        stop_loss_pct: Optional[float] = None,
        interval: str = "1d",
    ) -> BacktestConfig:
        """IBKR-style stock preset. Supports any interval (1m/5m/15m/1h/4h/1d).

        US equity with 0.05% proportional commission (a proxy: the per-share
        ``commission_per_share`` fields are not applied by any engine),
        5 bps slippage, 3%/yr short borrow, Reg-T 50% initial margin up to 2x.
        """
        bpy = _BARS_PER_YEAR_STOCK.get(interval, 252)
        bpd = _BARS_PER_DAY_STOCK.get(interval, 1)
        return cls(
            asset_class="us_equity",
            commission_pct_buy=0.0005,
            commission_pct_sell=0.0005,
            slippage_bps_buy=5.0,
            slippage_bps_sell=5.0,
            leverage=leverage,
            allow_short=True,
            short_borrow_rate_annual=0.03,
            stop_loss_pct=stop_loss_pct,
            initial_margin_pct=0.5 if leverage <= 2.0 else 1.0 / leverage,
            interval=interval,
            bars_per_year=float(bpy),
            bars_per_day=float(bpd),
        )

    # -- Price helpers ---------------------------------------------------

    def fill_price_buy(self, ref_price: float) -> float:
        """Execution price for buy (including leverage-scaled slippage)."""
        bps = self.effective_slippage_bps("buy")
        px = ref_price * (1.0 + bps / 10000.0) + self.slippage_fixed_buy
        return max(0.0, px)

    def fill_price_sell(self, ref_price: float) -> float:
        """Execution price for sell (including leverage-scaled slippage)."""
        bps = self.effective_slippage_bps("sell")
        px = ref_price * (1.0 - bps / 10000.0) - self.slippage_fixed_sell
        return max(0.0, px)

    @property
    def schedule_commission_pct(self) -> float:
        """Proportional commission implied by the asset class's fee schedule.

        Crypto: ``maker_ratio * maker + (1 - maker_ratio) * taker``.  Other
        asset classes have no modelled schedule and use a flat 0.1%.
        """
        if self.asset_class in _CRYPTO_ASSET_CLASSES:
            return (self.maker_ratio * self.commission_pct_maker
                    + (1.0 - self.maker_ratio) * self.commission_pct_taker)
        return _DEFAULT_PROPORTIONAL_COMMISSION

    @property
    def effective_commission_pct_buy(self) -> float:
        """Proportional commission every engine charges on buys.

        ``commission_pct_buy`` if set explicitly, otherwise
        ``schedule_commission_pct``.
        """
        return float(self.commission_pct_buy)

    @property
    def effective_commission_pct_sell(self) -> float:
        """Proportional commission every engine charges on sells. Same rule as buys."""
        return float(self.commission_pct_sell)

    def commission_buy(self, notional: float) -> float:
        return self.commission_fixed_buy + notional * self.effective_commission_pct_buy

    def commission_sell(self, notional: float) -> float:
        return self.commission_fixed_sell + notional * self.effective_commission_pct_sell

    @classmethod
    def from_yaml(cls, path: str) -> BacktestConfig:
        """Load configuration from a YAML file."""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        # Flatten nested sections if present
        flat = {}
        for key, val in data.items():
            if isinstance(val, dict):
                flat.update(val)
            else:
                flat[key] = val
        # Only pass fields that BacktestConfig knows about
        import dataclasses
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in flat.items() if k in valid_fields}
        return cls(**filtered)

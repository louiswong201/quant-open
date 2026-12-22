"""Commission and kernel cost translation: one rate, honoured by every engine."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from quant_framework.backtest._dataframe_runner import UnifiedEngine
from quant_framework.backtest.backtest_engine import BacktestEngine
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.fill_simulator import CostModelFillSimulator
from quant_framework.backtest.kernel_common import (
    config_to_kernel_costs,
    scale_funding_for_leverage,
)
from quant_framework.backtest.kernels import run_kernel_detailed
from quant_framework.backtest.protocols import BarData, Order, OrderSide
from quant_framework.strategy.base_strategy import BaseStrategy


def _ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0003, 0.02, n))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(close, open_) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(close, open_) * (1 - rng.uniform(0, 0.01, n))
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": rng.uniform(1e6, 2e6, n)},
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )
    df.attrs["symbol"] = "TEST"
    return df


class _Toggle(BaseStrategy):
    """Buys every 10th bar and sells 5 bars later, whatever the prices."""

    def __init__(self, shares=None):
        super().__init__("toggle", initial_capital=100_000.0)
        self._size = {} if shares is None else {"shares": shares}

    def on_bar(self, data, current_date, current_prices=None):
        i = len(data) - 1
        if i % 10 == 0:
            return {"action": "buy", "symbol": "TEST", **self._size}
        if i % 10 == 5:
            return {"action": "sell", "symbol": "TEST", **self._size}
        return {"action": "hold"}


class _StubDataManager:
    def __init__(self, df: pd.DataFrame):
        self._df = df.reset_index().rename(columns={"index": "date"})

    def load_data(self, symbol, start_date, end_date):
        return self._df.copy()

    def calculate_indicators(self, df):
        return df


def _with_commission(cfg: BacktestConfig, rate: float) -> BacktestConfig:
    return dataclasses.replace(cfg, commission_pct_buy=rate, commission_pct_sell=rate)


RATES = (0.0, 0.001, 0.01)


# ---------------------------------------------------------------------------
# Strict monotonicity: a higher commission must cost a trading strategy money
# ---------------------------------------------------------------------------

def test_kernel_return_strictly_decreases_with_commission():
    df = _ohlcv()
    c, o, h, l = (df[k].values for k in ("close", "open", "high", "low"))
    base = BacktestConfig.crypto(stop_loss_pct=0.4)
    zeros = np.zeros(len(c))
    results = [run_kernel_detailed("MA", (5, 20), c, o, h, l, _with_commission(base, r), funding=zeros) for r in RATES]
    assert all(res.n_trades > 10 for res in results)
    rets = [res.ret_pct for res in results]
    assert rets[0] > rets[1] > rets[2], rets


@pytest.mark.parametrize("base", [BacktestConfig(), BacktestConfig.crypto()], ids=["default", "crypto"])
def test_unified_engine_return_strictly_decreases_with_commission(base):
    df = _ohlcv()
    base = dataclasses.replace(base, allow_fractional_shares=True)
    results = [UnifiedEngine(_with_commission(base, r)).run(df, _Toggle(), 100_000.0) for r in RATES]
    assert all(res.n_trades > 10 for res in results)
    rets = [res.total_return_pct for res in results]
    assert rets[0] > rets[1] > rets[2], rets


def test_backtest_engine_event_loop_return_strictly_decreases_with_commission():
    df = _ohlcv()
    finals = []
    for r in RATES:
        engine = BacktestEngine(_StubDataManager(df), config=_with_commission(BacktestConfig.crypto(), r))
        res = engine.run(_Toggle(shares=500), "TEST", "", "")
        assert len(res["trades"]) > 10
        finals.append(res["final_value"])
    assert finals[0] > finals[1] > finals[2], finals


# ---------------------------------------------------------------------------
# Presets charge their advertised rate in the kernel and in the Python fills
# ---------------------------------------------------------------------------

PRESETS = [
    ("crypto", lambda: BacktestConfig.crypto(), 0.0005),
    ("crypto_maker30", lambda: BacktestConfig.crypto(maker_ratio=0.3), 0.3 * 0.0002 + 0.7 * 0.0005),
    ("stock_ibkr", lambda: BacktestConfig.stock_ibkr(), 0.0005),
    ("conservative", lambda: BacktestConfig.conservative(), 0.0015),
    ("legacy_20bp", lambda: BacktestConfig.from_legacy_rate(0.002), 0.002),
]


def _python_fill_rate(cfg: BacktestConfig, side: OrderSide) -> float:
    bar = BarData(
        open=np.array([100.0]), high=np.array([101.0]), low=np.array([99.0]),
        close=np.array([100.0]), volume=np.array([1e9]), rolling_vol=np.array([0.02]),
    )
    order = Order(order_id="o", side=side, symbol="X", shares=10.0)
    fill = CostModelFillSimulator(cfg).execute_market(order, 100.0, bar, 0, pd.Timestamp("2024-01-01"))
    return fill.commission / (fill.exec_price * fill.exec_shares)


@pytest.mark.parametrize("name,make,rate", PRESETS, ids=[p[0] for p in PRESETS])
def test_preset_rate_in_kernel_and_python_engine(name, make, rate):
    cfg = make()
    assert cfg.effective_commission_pct_buy == pytest.approx(rate)
    assert cfg.effective_commission_pct_sell == pytest.approx(rate)
    assert config_to_kernel_costs(cfg)["cm"] == pytest.approx(rate)
    assert _python_fill_rate(cfg, OrderSide.BUY) == pytest.approx(rate)
    assert _python_fill_rate(cfg, OrderSide.SELL) == pytest.approx(rate)


def test_unified_engine_fills_charge_effective_rate():
    cfg = BacktestConfig.conservative()
    res = UnifiedEngine(cfg).run(_ohlcv(), _Toggle(), 100_000.0)
    assert res.n_trades > 10
    for t in res.trades:
        assert t["commission"] / (t["price"] * t["shares"]) == pytest.approx(0.0015)


def test_presets_set_asset_class():
    assert BacktestConfig.stock_ibkr().asset_class == "us_equity"
    assert BacktestConfig.crypto().asset_class == "crypto_perp"


def test_kernel_round_trip_matches_asymmetric_python_rates():
    cfg = BacktestConfig(commission_pct_buy=0.001, commission_pct_sell=0.003)
    assert 2 * config_to_kernel_costs(cfg)["cm"] == pytest.approx(0.004)
    assert _python_fill_rate(cfg, OrderSide.BUY) == pytest.approx(0.001)
    assert _python_fill_rate(cfg, OrderSide.SELL) == pytest.approx(0.003)


# ---------------------------------------------------------------------------
# Fee schedule and explicit overrides
# ---------------------------------------------------------------------------

def test_default_maker_ratio_is_zero_so_market_orders_pay_taker():
    cfg = BacktestConfig()
    assert cfg.maker_ratio == 0.0
    assert cfg.effective_commission_pct_buy == pytest.approx(cfg.commission_pct_taker)


def test_explicit_rate_overrides_schedule_on_crypto():
    cfg = BacktestConfig(commission_pct_buy=0.002, commission_pct_sell=0.002)
    assert cfg.effective_commission_pct_buy == 0.002
    assert config_to_kernel_costs(cfg)["cm"] == pytest.approx(0.002)


def test_replace_rederives_schedule_rate_but_keeps_explicit_rate():
    derived = dataclasses.replace(BacktestConfig.crypto(), maker_ratio=0.5)
    assert derived.effective_commission_pct_buy == pytest.approx(0.00035)
    explicit = dataclasses.replace(BacktestConfig.conservative(), slippage_bps_buy=1.0)
    assert explicit.effective_commission_pct_buy == pytest.approx(0.0015)


def test_non_crypto_without_rate_uses_flat_default():
    cfg = BacktestConfig(asset_class="us_equity")
    assert cfg.effective_commission_pct_buy == pytest.approx(0.001)


@pytest.mark.parametrize("kwargs", [
    dict(maker_ratio=0.3, commission_pct_buy=0.001, commission_pct_sell=0.001),
    dict(commission_pct_taker=0.0004, commission_pct_buy=0.001),
    dict(asset_class="us_equity", maker_ratio=0.5),
])
def test_contradictory_commission_settings_warn(kwargs):
    with pytest.warns(UserWarning, match="maker"):
        BacktestConfig(**kwargs)


def test_consistent_settings_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BacktestConfig.crypto(maker_ratio=0.3)
        BacktestConfig.stock_ibkr()
        BacktestConfig.conservative()
        BacktestConfig(commission_pct_buy=0.01, commission_pct_sell=0.01)


@pytest.mark.parametrize("kwargs", [dict(asset_class="crypto"), dict(maker_ratio=1.5), dict(commission_pct_taker=-1e-4)])
def test_invalid_fee_schedule_raises(kwargs):
    with pytest.raises(ValueError):
        BacktestConfig(**kwargs)


# ---------------------------------------------------------------------------
# Slippage, funding, borrow and stop translation
# ---------------------------------------------------------------------------

def test_kernel_slippage_is_per_side():
    co = config_to_kernel_costs(BacktestConfig(slippage_bps_buy=10.0, slippage_bps_sell=0.0, leverage=4.0))
    assert co["sb"] == pytest.approx(1.002)
    assert co["ss"] == pytest.approx(1.0)


def test_unscaled_funding_is_still_charged_on_notional():
    cfg = BacktestConfig(daily_funding_rate=0.0003, funding_leverage_scaling=False, leverage=2.0, bars_per_day=6.0)
    assert config_to_kernel_costs(cfg)["dc"] == pytest.approx(0.0003 / 6 * 2)


def test_scaled_funding_adds_documented_surcharge():
    cfg = BacktestConfig(daily_funding_rate=0.0003, leverage=3.0, bars_per_day=6.0)
    assert config_to_kernel_costs(cfg)["dc"] == pytest.approx(0.0003 / 6 * 3 * 1.06)


def test_funding_for_bars_longer_than_a_day():
    assert scale_funding_for_leverage(0.0003, 1.0, 1.0 / 7.0) == pytest.approx(0.0021)


def test_short_borrow_is_charged_on_notional():
    cfg = BacktestConfig(short_borrow_rate_annual=0.03, leverage=2.0, bars_per_year=252.0)
    assert config_to_kernel_costs(cfg)["dc_short"] == pytest.approx(0.03 / 252 * 2)


def test_stop_defaults_to_liquidation_threshold():
    assert config_to_kernel_costs(BacktestConfig(liquidation_threshold_pct=0.5))["sl"] == pytest.approx(0.5)
    capped = BacktestConfig(stop_loss_pct=0.9, liquidation_threshold_pct=0.5, leverage=2.0)
    assert config_to_kernel_costs(capped)["sl"] == pytest.approx(0.5)
    assert config_to_kernel_costs(BacktestConfig(stop_loss_pct=0.3))["sl"] == pytest.approx(0.3)


@pytest.mark.parametrize("kwargs", [
    dict(take_profit_pct=0.1),
    dict(trailing_stop_pct=0.05),
    dict(commission_fixed_buy=1.0),
    dict(market_fill_mode="current_close"),
])
def test_kernel_warns_about_fields_it_ignores(kwargs):
    with pytest.warns(UserWarning, match="Rust kernels ignore"):
        config_to_kernel_costs(BacktestConfig(**kwargs))

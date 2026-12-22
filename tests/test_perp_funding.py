"""Perpetual bars, settlement-to-bar funding map, and signed kernel funding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_framework.backtest.api import _normalize_multi_data
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernel_common import config_to_kernel_costs
from quant_framework.backtest.kernels import eval_kernel_detailed, run_kernel
from quant_framework.backtest.robust_scan import _kernel_kwargs
from quant_framework.data.funding_rates import FundingRateLoader
from quant_framework.live.price_feed import BinanceFeed, BinanceCombinedFeed


def _ma_path(n=80, up=True):
    """Path that produces a MA crossover so the kernel actually holds a side."""
    if up:
        close = np.concatenate([np.linspace(120.0, 100.0, n // 2),
                                np.linspace(100.0, 130.0, n - n // 2)])
    else:
        close = np.concatenate([np.linspace(100.0, 130.0, n // 2),
                                np.linspace(130.0, 100.0, n - n // 2)])
    high = close * 1.001
    low = close * 0.999
    return close, close.copy(), high, low


_KW = dict(sb=1.0, ss=1.0, cm=0.0, lev=1.0, dc=0.0,
           dc_short=0.0, sl=10.0, pfrac=1.0, sl_slip=0.0)


class TestSettlementsToBars:
    def test_4h_charges_only_settlement_bars(self):
        bars = pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC")
        funding = pd.DataFrame({
            "timestamp": pd.to_datetime(
                ["2024-01-01 00:00:00+00:00", "2024-01-01 08:00:00+00:00",
                 "2024-01-01 16:00:00+00:00"]
            ),
            "funding_rate": [0.0001, -0.0002, 0.0003],
        })
        rates = FundingRateLoader.settlements_to_bars(funding, bars.to_numpy(), interval="4h")
        np.testing.assert_allclose(rates, [0.0001, 0.0, 0.0001 * 0 - 0.0002, 0.0, 0.0003, 0.0])

    def test_daily_bar_sums_three_settlements(self):
        bars = pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True)
        funding = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-01 00:00:00+00:00",
                "2024-01-01 08:00:00+00:00",
                "2024-01-01 16:00:00+00:00",
                "2024-01-02 00:00:00+00:00",
            ]),
            "funding_rate": [0.0001, 0.0002, 0.0003, 0.0004],
        })
        rates = FundingRateLoader.settlements_to_bars(funding, bars.to_numpy(), interval="1d")
        assert rates[0] == pytest.approx(0.0006)
        assert rates[1] == pytest.approx(0.0004)

    def test_forward_fill_map_is_not_used_for_charging(self):
        bars = pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC")
        funding = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-01 00:00:00+00:00"]),
            "funding_rate": [0.0001],
        })
        charged = FundingRateLoader.settlements_to_bars(funding, bars.to_numpy(), interval="4h")
        later = pd.DataFrame({
            "timestamp": pd.to_datetime(
                ["2024-01-01 00:00:00+00:00", "2024-01-01 08:00:00+00:00"]
            ),
            "funding_rate": [0.0001, 0.0002],
        })
        filled = FundingRateLoader.map_to_bars(later, bars.to_numpy(), interval="4h")
        assert charged[1] == 0.0
        assert filled[1] == pytest.approx(0.0001)


class TestSignedKernelFunding:
    def test_long_pays_and_short_receives_positive_rate(self):
        close, open_, high, low = _ma_path(up=True)
        n = len(close)
        _, _, _, eq_flat, _, pos_flat = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=np.zeros(n),
        )
        long_bars = np.flatnonzero(pos_flat == 1)
        assert len(long_bars) > 0
        i = int(long_bars[len(long_bars) // 2])
        funding = np.zeros(n)
        funding[i] = 0.001
        _, _, _, eq_paid, _, _ = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=funding,
        )
        assert eq_paid[i] < eq_flat[i]

        close, open_, high, low = _ma_path(up=False)
        _, _, _, eq0, _, pos0 = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=np.zeros(n),
        )
        short_bars = np.flatnonzero(pos0 == -1)
        assert len(short_bars) > 0
        j = int(short_bars[len(short_bars) // 2])
        funding = np.zeros(n)
        funding[j] = 0.001
        _, _, _, eq1, _, _ = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=funding,
        )
        # Short receives positive funding.
        assert eq1[j] > eq0[j]

    def test_negative_rate_reverses_the_cash_flow(self):
        close, open_, high, low = _ma_path(up=True)
        n = len(close)
        _, _, _, eq0, _, pos0 = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=np.zeros(n),
        )
        long_bars = np.flatnonzero(pos0 == 1)
        i = int(long_bars[len(long_bars) // 2])
        funding = np.zeros(n)
        funding[i] = -0.001
        _, _, _, eq1, _, _ = eval_kernel_detailed(
            "MA", (2, 5), close, open_, high, low, **_KW, funding=funding,
        )
        assert eq1[i] > eq0[i]

    def test_constant_unsigned_stress_charges_both_sides(self):
        cfg = BacktestConfig.crypto_constant_funding_stress(interval="4h")
        co = config_to_kernel_costs(cfg)
        assert co["funding_mode"] == "constant_unsigned"
        assert co["dc"] > 0
        crypto = config_to_kernel_costs(BacktestConfig.crypto(interval="4h"))
        assert crypto["funding_mode"] == "historical"
        assert crypto["dc"] == 0.0

    def test_funding_length_must_match_bars(self):
        c, o, h, l = _ma_path(n=16)
        with pytest.raises(ValueError, match="funding"):
            eval_kernel_detailed(
                "MA", (2, 3), c, o, h, l, 1.0, 1.0, 0.0, 1.0, 0.0,
                funding=np.zeros(3),
            )


class TestPerpEndpoints:
    def test_live_feed_uses_usdm_hosts(self):
        assert "fstream.binance.com" in BinanceFeed.WS_BASE
        assert "fstream.binance.com" in BinanceCombinedFeed.STREAM_BASE
        assert BinanceFeed.REST_HOSTS[0].endswith("fapi.binance.com")


class TestHistoricalFundingFailClosed:
    def test_crypto_without_funding_array_raises(self):
        c, o, h, l = _ma_path(n=40)
        cfg = BacktestConfig.crypto(interval="4h", stop_loss_pct=0.4)
        with pytest.raises(ValueError, match="funding"):
            run_kernel("MA", (2, 5), c, o, h, l, cfg)

    def test_normalize_keeps_every_symbol_and_its_funding(self):
        n = 8
        idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")

        def frame(shift, rate):
            close = np.linspace(100.0, 110.0, n) + shift
            return pd.DataFrame({
                "date": idx, "open": close, "high": close + 1, "low": close - 1,
                "close": close, "volume": 1.0, "funding_rate": np.full(n, rate),
            })

        packed, symbols = _normalize_multi_data({"BTC": frame(0, 0.001), "ETH": frame(1, -0.002)})
        assert symbols == ["BTC", "ETH"]
        assert set(packed) == {"BTC", "ETH"}
        assert packed["BTC"]["funding"][0] == pytest.approx(0.001)
        assert packed["ETH"]["funding"][0] == pytest.approx(-0.002)

    def test_funding_scale_changes_historical_charge(self):
        costs = config_to_kernel_costs(BacktestConfig.crypto(interval="4h"))
        costs = dict(costs)
        costs["funding_scale"] = 2.0
        kw = _kernel_kwargs(costs, np.array([0.001, 0.0]))
        np.testing.assert_allclose(kw["funding"], [0.002, 0.0])

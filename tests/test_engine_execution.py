"""Python engines: exit fills, timestamp alignment, sizing, fill inputs, Sharpe, funding."""

import importlib

import numpy as np
import pandas as pd
import pytest

from quant_framework.backtest.backtest_engine import (
    BacktestEngine,
    _align_multi_symbol_data,
    _prepare_bar_data,
)
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.fill_simulator import CostModelFillSimulator
from quant_framework.backtest.kernels import config_to_kernel_costs, eval_kernel_detailed
from quant_framework.backtest.portfolio import PortfolioTracker
from quant_framework.backtest.protocols import BarData, Fill, Order, OrderSide, OrderType
from quant_framework.strategy.base_strategy import BaseStrategy
from quant_framework.strategy.pairs_trading import PairsTradingStrategy

ENGINES = ("unified", "event")


def _cfg(**kw):
    base = dict(commission_pct_buy=0.0, commission_pct_sell=0.0, slippage_bps_buy=0.0,
                slippage_bps_sell=0.0, stop_loss_slippage_pct=0.0, allow_fractional_shares=True)
    base.update(kw)
    return BacktestConfig(**base)


def _flat(n=40, start="2024-01-01"):
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n, freq="D", tz="UTC"),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6,
    })


def _walk(n=120, vol=0.02, seed=0, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0.0, vol / 4, n))
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n, freq="D", tz="UTC"),
        "open": open_,
        "high": np.maximum(open_, close) * (1 + vol / 2),
        "low": np.minimum(open_, close) * (1 - vol / 2),
        "close": close,
        "volume": rng.uniform(5e5, 1.5e6, n),
    })


class _Scripted(BaseStrategy):
    """plan[i] = (action, shares or None) emitted at bar i."""

    def __init__(self, plan, symbol="SYN"):
        super().__init__("scripted", 1_000_000)
        self.plan = plan
        self.symbol = symbol

    def on_bar(self, data, current_date, current_prices=None):
        df = data if isinstance(data, pd.DataFrame) else next(iter(data.values()))
        step = self.plan.get(len(df) - 1)
        if step is None:
            return {"action": "hold"}
        sig = {"action": step[0], "symbol": self.symbol}
        if step[1]:
            sig["shares"] = step[1]
        return sig


class _BuyAll(BaseStrategy):
    def __init__(self, bar, symbols):
        super().__init__("buy_all", 1_000_000)
        self.bar = bar
        self.symbols = symbols
        self.done = False

    def on_bar(self, data, current_date, current_prices=None):
        df = data if isinstance(data, pd.DataFrame) else next(iter(data.values()))
        if len(df) - 1 == self.bar and not self.done:
            self.done = True
            return [{"action": "buy", "symbol": s} for s in self.symbols]
        return {"action": "hold"}


class _DateRecorder(BaseStrategy):
    def __init__(self):
        super().__init__("recorder", 1_000_000)
        self.calls = []

    def on_bar(self, data, current_date, current_prices=None):
        frames = data if isinstance(data, dict) else {"_": data}
        self.calls.append(
            (current_date, {k: pd.Timestamp(v["date"].iloc[-1]) for k, v in frames.items()})
        )
        return {"action": "hold"}


class _StubDM:
    def __init__(self, frames):
        self.frames = frames

    def load_data(self, symbol, start, end):
        return self.frames[symbol].copy()

    def calculate_indicators(self, df):
        return df


def _run(engine, strategy, frames, config, **engine_kw):
    if engine == "unified":
        if len(frames) == 1:
            (sym, df), = frames.items()
            data = df.copy()
            data.attrs["symbol"] = sym
        else:
            data = frames
        r = BacktestEngine(config=config, **engine_kw).run(strategy, data)
        return r, list(r["trades"])
    syms = list(frames)
    r = BacktestEngine(_StubDM(frames), config, **engine_kw).run(
        strategy, syms[0] if len(syms) == 1 else syms,
    )
    return r, (r["trades"].to_dict("records") if len(r["trades"]) else [])


# ---------------------------------------------------------------------------
# Stop / take-profit / trailing exits fill at their level, or the open on a gap
# ---------------------------------------------------------------------------

@pytest.fixture
def no_dynamic_fill(monkeypatch):
    """The event loop layers its calibrated impact model on every fill; these
    tests check the reference price, so run them on the plain cost model."""
    dynamic_fill = importlib.import_module("quant_framework.backtest.dynamic_fill")

    def _unavailable(*_a, **_k):
        raise ImportError("disabled for this test")

    monkeypatch.setattr(dynamic_fill, "DynamicFillEnhancer", _unavailable)


def _dip_frame():
    df = _flat()
    df.loc[20, ["open", "high", "low", "close"]] = [100.0, 101.0, 80.0, 100.0]
    return df


def _gap_frame():
    df = _flat()
    df.loc[30, ["open", "high", "low", "close"]] = [70.0, 70.0, 59.0, 60.0]
    return df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("frame, entry_bar, expected", [
    (_dip_frame, 10, 95.0),
    (_gap_frame, 25, 70.0),
], ids=["dip-fills-at-stop", "gap-fills-at-open"])
def test_stop_loss_fills_at_level_or_open(engine, frame, entry_bar, expected, no_dynamic_fill):
    _r, trades = _run(engine, _Scripted({entry_bar: ("buy", 100)}), {"SYN": frame()},
                      _cfg(stop_loss_pct=0.05))
    assert trades[0]["price"] == pytest.approx(100.0)
    assert trades[1]["price"] == pytest.approx(expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_stop_slippage_applies_in_both_engines(engine, no_dynamic_fill):
    _r, trades = _run(engine, _Scripted({10: ("buy", 100)}), {"SYN": _dip_frame()},
                      _cfg(stop_loss_pct=0.05, stop_loss_slippage_pct=0.01))
    assert trades[1]["price"] == pytest.approx(95.0 * 0.99)


@pytest.mark.parametrize("engine", ENGINES)
def test_take_profit_fills_at_target_without_stop_slippage(engine, no_dynamic_fill):
    df = _flat()
    df.loc[20, ["open", "high", "low", "close"]] = [100.0, 110.0, 99.0, 100.0]
    _r, trades = _run(engine, _Scripted({10: ("buy", 100)}), {"SYN": df},
                      _cfg(take_profit_pct=0.05, stop_loss_slippage_pct=0.01))
    assert trades[1]["price"] == pytest.approx(105.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_trailing_stop_fills_at_trailing_level(engine, no_dynamic_fill):
    df = _flat()
    df.loc[15, ["open", "high", "low", "close"]] = [100.0, 120.0, 115.0, 118.0]
    df.loc[16:, ["open", "high", "low", "close"]] = [118.0, 119.0, 117.0, 118.0]
    df.loc[20, ["open", "high", "low", "close"]] = [118.0, 119.0, 100.0, 117.0]
    _r, trades = _run(engine, _Scripted({10: ("buy", 100)}), {"SYN": df}, _cfg(trailing_stop_pct=0.10))
    assert trades[1]["price"] == pytest.approx(120.0 * 0.9)


def test_short_stop_fills_at_level_or_open():
    bar = BarData(
        open=np.array([101.0, 120.0]), high=np.array([110.0, 125.0]), low=np.array([99.0, 119.0]),
        close=np.array([100.0, 121.0]), volume=np.full(2, 1e6), rolling_vol=np.full(2, 0.02),
    )
    pt = PortfolioTracker(1e6, 2, _cfg(stop_loss_pct=0.05, allow_short=True))
    pt.apply_fill(Fill(Order("s", OrderSide.SELL, "X", 100.0), 100.0, 100.0, 0.0, 0, None))
    (dip,) = pt.process_bar_costs({"X": 100.0}, 0, None, {"X": bar})
    (gap,) = pt.process_bar_costs({"X": 121.0}, 1, None, {"X": bar})
    assert dip["action"] == "buy" and dip["price"] == pytest.approx(100.0 / 0.95)
    assert gap["price"] == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# Timestamp alignment
# ---------------------------------------------------------------------------

def test_unified_aligns_symbols_by_timestamp():
    rec = _DateRecorder()
    BacktestEngine(config=_cfg()).run(rec, {"A": _flat(100), "B": _flat(100, start="2024-01-11")})
    assert len(rec.calls) == 89
    for current_date, last_rows in rec.calls:
        assert set(last_rows) == {"A", "B"}
        assert all(ts == pd.Timestamp(current_date) for ts in last_rows.values())


def test_unified_runs_when_symbols_cover_different_spans():
    r = BacktestEngine(config=_cfg()).run(
        _DateRecorder(), {"A": _flat(100), "B": _flat(60, start="2024-01-21")},
    )
    assert len(r["portfolio_values"]) == 60


def test_unified_rejects_symbols_without_common_timestamps():
    with pytest.raises(ValueError, match="common timestamps"):
        BacktestEngine(config=_cfg()).run(
            _DateRecorder(), {"A": _flat(30), "B": _flat(30, start="2024-03-01")},
        )


def test_event_loop_alignment_does_not_backfill_warmup():
    a, b = _flat(), _flat()
    a["ma20"] = a["close"].rolling(20).mean()
    _idx, aligned = _align_multi_symbol_data({"A": a, "B": b})
    assert aligned["A"]["ma20"].iloc[:19].isna().all()
    assert aligned["A"]["ma20"].iloc[19:].notna().all()


def test_event_loop_alignment_handles_mixed_utc_offsets():
    dates = ["2024-03-07 00:00:00-05:00", "2024-03-08 00:00:00-05:00",
             "2024-03-11 00:00:00-04:00", "2024-03-12 00:00:00-04:00"]
    a = pd.DataFrame({"date": dates, "close": [1.0, 2.0, 3.0, 4.0]})
    b = pd.DataFrame({"date": dates[1:], "close": [5.0, 6.0, 7.0]})
    idx, aligned = _align_multi_symbol_data({"A": a, "B": b})
    assert len(idx) == 3
    assert aligned["A"]["close"].tolist() == [2.0, 3.0, 4.0]


# ---------------------------------------------------------------------------
# Strategy dispatch and sizing
# ---------------------------------------------------------------------------

def test_pairs_trading_trades_in_unified_engine():
    rng = np.random.default_rng(0)
    n = 400
    b = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.8 * spread[t - 1] + rng.normal(0.0, 1.0)
    frames = {}
    for sym, close in (("A", 2.0 * b + spread), ("B", b)):
        df = _flat(n)
        df["open"] = df["high"] = df["low"] = df["close"] = close
        frames[sym] = df
    r = BacktestEngine(config=_cfg(allow_short=True)).run(PairsTradingStrategy(), frames)
    assert r["n_trades"] > 0


def test_event_loop_sizes_signals_without_shares():
    _r, trades = _run("event", _Scripted({50: ("buy", None), 60: ("sell", None)}),
                      {"SYN": _walk()}, BacktestConfig())
    assert [t["action"] for t in trades] == ["buy", "sell"]
    assert trades[1]["shares"] == pytest.approx(trades[0]["shares"])


def test_event_loop_auto_sized_sell_closes_the_long():
    _r, trades = _run("event", _Scripted({50: ("buy", None), 60: ("sell", None)}),
                      {"SYN": _walk()}, _cfg(auto_position_sizing=True))
    assert trades[1]["shares"] == pytest.approx(trades[0]["shares"])


@pytest.mark.parametrize("engine", ENGINES)
def test_portfolio_method_weights_size_engine_orders(engine):
    frames = {"HI": _walk(vol=0.04, seed=1), "LO": _walk(vol=0.01, seed=2)}
    _r, trades = _run(
        engine, _BuyAll(80, ["HI", "LO"]), frames, _cfg(auto_position_sizing=True),
        portfolio_method="inv_vol", portfolio_rebalance_freq="daily",
        portfolio_max_weight=1.0, portfolio_lookback=60,
    )
    notional = {t["symbol"]: t["price"] * t["shares"] for t in trades}
    assert notional.get("LO", 0.0) > 2.0 * notional.get("HI", 0.0) > 0.0


# ---------------------------------------------------------------------------
# Fill inputs, fill records, Sharpe
# ---------------------------------------------------------------------------

def test_pending_fill_uses_previous_bar_volume_and_volatility():
    cfg = _cfg(impact_bps_buy_coeff=50.0, adaptive_impact=True, max_participation_rate=0.5)
    df = _walk(60)
    df2 = df.copy()
    df2.loc[30, "close"] *= 1.10
    df2.loc[30, "volume"] = 1000.0
    fills = []
    for frame in (df, df2):
        sim = CostModelFillSimulator(cfg)
        sim.reset_bar()
        order = Order("o", OrderSide.BUY, "X", 1000.0, OrderType.MARKET, submitted_bar=29)
        (fill,), _ = sim.try_fill_pending([order], "X", _prepare_bar_data(frame, 20), 30,
                                          pd.Timestamp("2024-01-31"))
        fills.append((fill.exec_price, fill.exec_shares))
    assert fills[0] == fills[1]


def test_unified_open_fill_ignores_fill_bar_close_and_volume():
    cfg = _cfg(impact_bps_buy_coeff=50.0, adaptive_impact=True)
    df = _walk(80)
    df2 = df.copy()
    df2.loc[51, "close"] *= 1.10
    df2.loc[51, "volume"] *= 0.001
    prices = [_run("unified", _Scripted({50: ("buy", 100)}), {"SYN": d}, cfg)[1][0]["price"]
              for d in (df, df2)]
    assert prices[0] == prices[1]


def test_unified_fills_carry_bar_dates_and_fractional_impact():
    df = _walk(80)
    _r, trades = _run("unified", _Scripted({50: ("buy", 0.5)}), {"SYN": df},
                      _cfg(impact_bps_buy_coeff=50.0))
    assert pd.Timestamp(trades[0]["date"]) == df["date"].iloc[51]
    assert trades[0]["price"] > df["open"].iloc[51]


def test_unified_sharpe_counts_flat_bars():
    r, _t = _run("unified", _Scripted({50: ("buy", 100), 60: ("sell", 100)}), {"SYN": _walk(300)},
                 _cfg(bars_per_year=365))
    dr = np.asarray(r["daily_returns"])
    dr = dr[np.isfinite(dr)]
    assert (dr == 0).mean() > 0.5
    assert r["sharpe_ratio"] == pytest.approx(dr.mean() / dr.std(ddof=1) * np.sqrt(365))


def test_run_kernel_passes_cost_args_by_keyword():
    df = _walk(400)
    df = df.copy()
    df["funding_rate"] = 0.0
    cfg = BacktestConfig.crypto(stop_loss_pct=0.3, interval="1d")

    class _Kernel(BaseStrategy):
        kernel_name = "MA"
        kernel_params = (5, 20)

        def on_bar(self, data, current_date, current_prices=None):
            return {"action": "hold"}

    out = BacktestEngine(_StubDM({"SYN": df}), cfg)._run_kernel(_Kernel("k", 1_000_000), "SYN", "", "")
    k = config_to_kernel_costs(cfg)
    arrays = [df[col].to_numpy(dtype=np.float64) for col in ("close", "open", "high", "low")]
    ret, _dd, nt, *_ = eval_kernel_detailed(
        "MA", (5, 20), *arrays, k["sb"], k["ss"], k["cm"], k["lev"], k["dc"],
        dc_short=k["dc_short"], sl=k["sl"], pfrac=k["pfrac"], sl_slip=k["sl_slip"],
        funding=np.zeros(len(df)),
    )
    assert nt > 0
    assert out["ret_pct"] == pytest.approx(ret)
    assert out["n_trades"] == nt


# ---------------------------------------------------------------------------
# PortfolioTracker funding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bars_per_day, n_bars, position_fraction, leverage", [
    (1.0, 3, 1.0, 1.0),
    (6.0, 18, 0.5, 1.0),
    (24.0, 72, 1.0, 1.0),
    (1 / 7, 3, 1.0, 1.0),
    (6.0, 18, 1.0, 3.0),
], ids=["1d", "4h-half-fraction", "1h", "1w", "4h-3x"])
def test_tracker_funding_is_daily_rate_on_notional(bars_per_day, n_bars, position_fraction, leverage):
    cfg = _cfg(daily_funding_rate=0.001, bars_per_day=bars_per_day,
               position_fraction=position_fraction, leverage=leverage)
    pt = PortfolioTracker(1_000_000.0, n_bars, cfg)
    pt.apply_fill(Fill(Order("b", OrderSide.BUY, "X", 1000.0), 100.0, 1000.0, 0.0, 0, None))
    for i in range(n_bars):
        pt.process_bar_costs({"X": 100.0}, i, None)
    surcharge = 1.0 + 0.02 * leverage if leverage > 1 else 1.0
    days = n_bars / bars_per_day
    assert pt.to_results_dict()["total_funding_paid"] == pytest.approx(100_000.0 * 0.001 * days * surcharge)

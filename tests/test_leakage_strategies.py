"""
Look-ahead / state-leak regression tests for strategies: KAMA cache,
MLStrategy target, Lorentzian labels and ADX filter, cross-sectional
rebalancing and universe, inverse-vol sizing in ARE/MSM.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_framework
from quant_framework.strategy.adaptive_regime_ensemble import AdaptiveRegimeEnsemble
from quant_framework.strategy.cross_sectional import CrossSectionalMomentum
from quant_framework.strategy.kama_strategy import KAMAStrategy
from quant_framework.strategy.lorentzian_strategy import LorentzianClassificationStrategy
from quant_framework.strategy.microstructure_momentum import MicrostructureMomentum
from quant_framework.strategy.ml_strategy import MLStrategy

DATA_DIR = Path(quant_framework.__file__).resolve().parents[1] / "data"
T0 = pd.Timestamp("2024-01-01")


def _walk(n: int, seed: int, drift: float = 0.0005, vol: float = 0.01, start: float = 100.0):
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    high = close * (1.0 + np.abs(rng.normal(0.0, vol / 2, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, vol / 2, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    volume = rng.lognormal(10.0, 0.5, n)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


def _load(symbol: str, interval: str):
    path = DATA_DIR / interval / f"{symbol}_{interval}.csv"
    if not path.exists():
        pytest.skip(f"{path} not available")
    df = pd.read_csv(path)
    return {k: np.ascontiguousarray(df[k].values, dtype=np.float64)
            for k in ("open", "high", "low", "close", "volume")}


# ── KAMA cache ───────────────────────────────────────────────────────

def _kama_signals_interleaved(a, b, n):
    """One instance sees symbol A then symbol B on every bar, like a multi-symbol engine."""
    s = KAMAStrategy()
    arr_a, arr_b = dict(a, symbol="AAA"), dict(b, symbol="BBB")
    out = []
    for i in range(n):
        s.on_bar_fast(arr_a, i, T0)
        out.append(s.on_bar_fast(arr_b, i, T0)["action"])
    return out


def _kama_signals_alone(b, n):
    s = KAMAStrategy()
    arr_b = dict(b, symbol="BBB")
    return [s.on_bar_fast(arr_b, i, T0)["action"] for i in range(n)]


class TestKAMACache:
    def test_other_symbol_does_not_leak_into_signals(self):
        a = _walk(400, seed=1, drift=0.002)
        b = _walk(400, seed=2, drift=-0.002, start=50.0)
        assert _kama_signals_interleaved(a, b, 400) == _kama_signals_alone(b, 400)

    def test_new_dataset_same_symbol_recomputes(self):
        a = _walk(300, seed=3)
        b = _walk(300, seed=4, start=20.0)
        reused = KAMAStrategy()
        for i in range(300):
            reused.on_bar_fast(dict(a, symbol="X"), i, T0)
        fresh = KAMAStrategy()
        i = 299
        assert reused.on_bar_fast(dict(b, symbol="X"), i, T0) == fresh.on_bar_fast(dict(b, symbol="X"), i, T0)
        np.testing.assert_array_equal(reused._kama_cache["X"][1], fresh._kama_cache["X"][1])

    @pytest.mark.parametrize("interval", ["1h", "4h"])
    def test_real_btc_then_eth(self, interval):
        btc, eth = _load("BTC", interval), _load("ETH", interval)
        n = min(len(btc["close"]), len(eth["close"]), 600)
        btc = {k: v[:n] for k, v in btc.items()}
        eth = {k: v[:n] for k, v in eth.items()}
        assert _kama_signals_interleaved(btc, eth, n) == _kama_signals_alone(eth, n)


# ── MLStrategy target ───────────────────────────────────────────────

class _RecordingModel:
    def __init__(self):
        self.X = None
        self.y = None

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)

    def predict(self, X):
        return np.zeros(len(X))


class TestMLStrategyTarget:
    def _frame(self, n=200, seed=5):
        a = _walk(n, seed=seed)
        df = pd.DataFrame({k: a[k] for k in ("open", "high", "low", "close", "volume")})
        df["ret1"] = df["close"].pct_change()
        return df

    def test_training_target_is_next_bar_direction(self):
        df = self._frame()
        model = _RecordingModel()
        MLStrategy(model, ["ret1"], lookback=100).on_bar(df, T0)
        assert model.y is not None

        rows = df.index[1:-1]
        expected = np.sign(df["close"].shift(-1) / df["close"] - 1.0).loc[rows].values
        np.testing.assert_array_equal(model.y, expected)
        np.testing.assert_array_equal(model.X[:, 0], df["ret1"].loc[rows].values)

    def test_current_bar_label_is_never_used(self):
        df = self._frame()
        model = _RecordingModel()
        MLStrategy(model, ["ret1"], lookback=100).on_bar(df, T0)
        assert len(model.y) == len(df) - 2
        assert df["ret1"].iloc[-1] not in model.X[:, 0]

    def test_model_does_not_learn_the_current_bar_sign(self):
        from sklearn.tree import DecisionTreeClassifier

        df = self._frame(n=600, seed=9)
        s = MLStrategy(DecisionTreeClassifier(max_depth=2, random_state=0), ["ret1"], lookback=400)
        s.on_bar(df.iloc[:400], T0)
        pred = s.model.predict(df[["ret1"]].iloc[400:].values)
        same_bar = np.sign(df["ret1"].iloc[400:].values)
        assert np.mean(pred == same_bar) < 0.9


# ── Lorentzian ──────────────────────────────────────────────────────

def _lorentzian(**kw):
    params = dict(ema_period=50, sma_period=50, adx_period=10, train_window=200)
    params.update(kw)
    return LorentzianClassificationStrategy(**params)


class TestLorentzianLabels:
    def test_labels_are_forward_looking(self):
        s = _lorentzian()
        close = _walk(300, seed=6)["close"]
        lb = s.lookback_bars
        labels = s._compute_labels(close)
        expected = np.sign(close[lb:] - close[:-lb]).astype(np.int8)
        np.testing.assert_array_equal(labels[:-lb], expected)
        assert np.all(labels[-lb:] == 0)

    def test_training_window_ends_at_last_known_label(self, monkeypatch):
        s = _lorentzian(use_ema_filter=False, use_sma_filter=False, adx_threshold=0.0)
        a = _walk(400, seed=7)
        seen = []
        orig = s._lorentzian_knn

        def spy(features, labels, query, train_start, train_end):
            seen.append((train_end, labels.copy()))
            return orig(features, labels, query, train_start, train_end)

        monkeypatch.setattr(s, "_lorentzian_knn", spy)
        i = 350
        s.on_bar_fast(dict(a, symbol="X"), i, T0)
        assert seen
        train_end, labels = seen[-1]
        lb = s.lookback_bars
        assert train_end == i - lb + 1
        j = train_end - 1
        assert labels[j] == np.sign(a["close"][j + lb] - a["close"][j])

    def test_adx_threshold_blocks_entries(self):
        a = dict(_walk(450, seed=8, drift=0.001), symbol="X")
        n = len(a["close"])

        def actions(threshold):
            s = _lorentzian(adx_threshold=threshold)
            return [s.on_bar_fast(a, i, T0)["action"] for i in range(s.min_lookback, n)]

        assert "buy" in actions(0.0)
        assert "buy" not in actions(1e9)


# ── Cross-sectional ─────────────────────────────────────────────────

def _cs_data(n=40, symbols=("A", "B", "C", "D", "E", "F"), tz=None):
    dates = pd.date_range("2024-01-01", periods=n, freq="D", tz=tz)
    data = {}
    for k, sym in enumerate(symbols):
        close = 100.0 * np.exp(np.linspace(0.0, 0.02 * (k - 2.5), n))
        data[sym] = pd.DataFrame({"close": close}, index=dates)
    return data, dates


def _run_cs(strategy, data, dates, n_bars):
    signals = []
    for t in range(n_bars):
        view = {s: df.iloc[: t + 1] for s, df in data.items()}
        prices = {s: float(df["close"].iloc[t]) for s, df in data.items()}
        signals.append(strategy.on_bar(view, dates[t], prices))
    return signals


class TestCrossSectional:
    def test_rebalance_freq_one_trades_every_bar(self):
        data, dates = _cs_data()
        s = CrossSectionalMomentum(lookback=5, top_k=1, rebalance_freq=1)
        signals = _run_cs(s, data, dates, 12)[5:]
        assert all(len(sig) > 0 for sig in signals)

    def test_rebalance_schedule(self):
        data, dates = _cs_data()
        s = CrossSectionalMomentum(lookback=0, top_k=1, rebalance_freq=3)
        active = [t + 1 for t, sig in enumerate(_run_cs(s, data, dates, 10)) if sig]
        assert active == [1, 4, 7, 10]

    def test_universe_manager_excludes_removed_symbol(self):
        from quant_framework.data.universe_manager import UniverseManager

        data, dates = _cs_data(tz="UTC")
        um = UniverseManager()
        um.set_initial_universe(list(data), pd.Timestamp("2023-12-01"))
        best = "F"
        um.remove_symbol(best, pd.Timestamp("2024-01-15"))
        s = CrossSectionalMomentum(lookback=5, top_k=1, rebalance_freq=1, universe=um)
        signals = _run_cs(s, data, dates, 30)
        bought_before = {x["symbol"] for sig in signals[5:14] for x in sig if x["action"] == "buy"}
        bought_after = {x["symbol"] for sig in signals[14:] for x in sig if x["action"] == "buy"}
        assert best in bought_before
        assert best not in bought_after

    def test_crypto_universe_drops_delisted(self):
        from quant_framework.data.universe import CryptoUniverse

        data, dates = _cs_data(symbols=("BTC", "ETH", "SOL", "XRP", "ADA", "LUNA"))
        dates = pd.date_range("2022-05-01", periods=len(dates), freq="D", tz="UTC")
        data = {s: df.set_axis(dates) for s, df in data.items()}
        s = CrossSectionalMomentum(lookback=5, top_k=1, rebalance_freq=1, universe=CryptoUniverse())
        signals = _run_cs(s, data, dates, 30)
        delist_idx = list(dates).index(pd.Timestamp("2022-05-13", tz="UTC"))
        traded_after = {x["symbol"] for sig in signals[delist_idx:] for x in sig}
        assert "LUNA" not in traded_after

    def test_callable_universe(self):
        data, dates = _cs_data()
        s = CrossSectionalMomentum(lookback=5, top_k=1, rebalance_freq=1,
                                   universe=lambda d: [sym for sym in data if sym != "F"])
        traded = {x["symbol"] for sig in _run_cs(s, data, dates, 20) for x in sig}
        assert traded and "F" not in traded

    def test_warns_without_universe(self, caplog):
        with caplog.at_level(logging.WARNING, logger="quant_framework.strategy.cross_sectional"):
            CrossSectionalMomentum()
        assert any("survivor" in r.getMessage() for r in caplog.records)


# ── Inverse-vol sizing ──────────────────────────────────────────────

class TestInverseVolSizing:
    def test_are_entry_carries_inverse_vol_shares(self, monkeypatch):
        s = AdaptiveRegimeEnsemble()
        s.portfolio_value = 1_000_000
        a = dict(_walk(400, seed=10), symbol="X")
        monkeypatch.setattr(s, "_compute_signal", lambda *args, **kw: (1.0, 0.01, 1.0))
        i = 399
        sig = s.on_bar_fast(a, i, T0)
        assert sig["action"] == "buy"
        assert sig["shares"] == s._inverse_vol_size(float(a["close"][i]), 0.01) > 0

    def test_msm_entry_carries_inverse_vol_shares(self, monkeypatch):
        s = MicrostructureMomentum()
        s.portfolio_value = 1_000_000
        a = dict(_walk(400, seed=11), symbol="X")
        yz_ann = (s.vol_min + s.vol_max) / 2.0
        monkeypatch.setattr(s, "_compute_signal",
                            lambda *args, **kw: (s.entry_ofi_roc + 1.0, 1.0, yz_ann, 0.0, 1.0))
        i = 399
        sig = s.on_bar_fast(a, i, T0)
        assert sig["action"] == "buy"
        assert sig["shares"] == s._inverse_vol_size(float(a["close"][i]), yz_ann) > 0

    def test_are_real_signals_are_sized(self):
        a = dict(_walk(400, seed=12, drift=0.002), symbol="X")
        s = AdaptiveRegimeEnsemble(entry_threshold=0.0)
        buys = [sig for i in range(s.min_lookback, 400)
                if (sig := s.on_bar_fast(a, i, T0))["action"] == "buy"]
        assert buys
        assert all(isinstance(b.get("shares"), int) and b["shares"] > 0 for b in buys)

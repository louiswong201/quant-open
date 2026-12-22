"""Every kernel entry point agrees with eval_kernel, and live / multi-TF
signals use only what is known at each bar's close.

Runs on the downloaded CSVs in data/ when present (BTC/ETH 4h, NVDA 1d for
gaps) and always on synthetic OHLC with opening gaps.
"""
import os

import numpy as np
import pandas as pd
import pytest

from quant_framework.backtest import BacktestConfig
from quant_framework.backtest.kernel_common import _equity_from_fused_positions
from quant_framework.backtest.kernels import (
    DEFAULT_PARAM_GRIDS,
    KERNEL_NAMES,
    KERNEL_PARAM_NAMES,
    _import_quant_core,
    config_to_kernel_costs,
    eval_kernel,
    eval_kernel_detailed,
    eval_kernel_targets,
    resolve_kernel_params,
)
from quant_framework.backtest.multi_tf import compute_fused_positions, wfo_multi_tf
from quant_framework.live.kernel_adapter import KernelAdapter

_DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _load(sym, iv):
    path = os.path.join(_DATA, iv, f"{sym}_{iv}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def _synthetic(n=3000, seed=0, freq="4h", gap_every=0):
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0.0, 0.002, n))
    if gap_every:
        o[::gap_every] *= np.exp(rng.normal(0.0, 0.06, len(o[::gap_every])))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0.0, 0.006, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0.0, 0.006, n)))
    date = pd.date_range("2022-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"date": date, "open": o, "high": h, "low": l, "close": c, "volume": 1.0})


def _frames():
    frames = [(f"{s}_{iv}", _load(s, iv)) for s, iv in (("BTC", "4h"), ("ETH", "4h"), ("NVDA", "1d"))]
    frames = [(name, df) for name, df in frames if df is not None]
    frames.append(("synthetic_gaps", _synthetic(gap_every=7)))
    return frames


FRAMES = _frames()


def _arrays(df):
    return tuple(np.ascontiguousarray(df[k].to_numpy(dtype=np.float64)) for k in ("close", "open", "high", "low"))


def _costs(lev):
    k = config_to_kernel_costs(BacktestConfig.crypto(leverage=float(lev), interval="4h"))
    pos = (k["sb"], k["ss"], k["cm"], k["lev"], k["dc"])
    kw = dict(dc_short=k["dc_short"], sl=k["sl"], pfrac=k["pfrac"], sl_slip=k["sl_slip"])
    return pos, kw


def _params(name, n, salt):
    grid = DEFAULT_PARAM_GRIDS[name]
    rng = np.random.default_rng(sum(map(ord, name)) * 1009 + salt)
    return [grid[int(i)] for i in rng.choice(len(grid), size=min(n, len(grid)), replace=False)]


@pytest.mark.parametrize("lev", [1, 3, 5, 10])
@pytest.mark.parametrize("frame", FRAMES, ids=[f[0] for f in FRAMES])
def test_kernel_paths_agree(frame, lev):
    """eval_kernel == eval_kernel_detailed == execute_signals(targets) for all 18 kernels."""
    qc = _import_quant_core()
    c, o, h, l = _arrays(frame[1])
    pos, kw = _costs(lev)
    exe = dict(sb=pos[0], ss=pos[1], cm=pos[2], lev=pos[3], dc=pos[4], **kw)
    bad = []
    for name in KERNEL_NAMES:
        for p in _params(name, 6, lev):
            r1, d1, t1 = eval_kernel(name, p, c, o, h, l, *pos, **kw)
            r2, d2, t2, eq, _, _ = eval_kernel_detailed(name, p, c, o, h, l, *pos, **kw)
            targets = eval_kernel_targets(name, p, c, o, h, l, *pos, **kw)
            r3, d3, t3 = qc.execute_signals_py(targets, c, o, h, l, **exe)
            if not (abs(r1 - r2) < 1e-9 and abs(d1 - d2) < 1e-9 and t1 == t2
                    and abs((eq[-1] - 1.0) * 100.0 - r1) < 1e-6
                    and abs(r1 - r3) < 1e-9 and abs(d1 - d3) < 1e-9 and t1 == t3):
                bad.append((name, tuple(p), r1, r2, (eq[-1] - 1.0) * 100.0, r3))
    assert not bad, f"{len(bad)} disagreements, e.g. {bad[:3]}"


@pytest.mark.parametrize("lev", [1, 5])
@pytest.mark.parametrize("frame", FRAMES, ids=[f[0] for f in FRAMES])
def test_python_fused_executor_matches_kernel(frame, lev):
    """The multi-TF executor reproduces the kernel when fed its targets (same stop/gap model)."""
    c, o, h, l = _arrays(frame[1])
    pos, kw = _costs(lev)
    for name in KERNEL_NAMES:
        p = DEFAULT_PARAM_GRIDS[name][len(DEFAULT_PARAM_GRIDS[name]) // 2]
        r1, _, t1 = eval_kernel(name, p, c, o, h, l, *pos, **kw)
        targets = eval_kernel_targets(name, p, c, o, h, l, *pos, **kw)
        r4, _, t4, _, _ = _equity_from_fused_positions(
            targets, c, o, h, l, *pos, kw["dc_short"], kw["sl"], kw["pfrac"], kw["sl_slip"],
        )
        assert r4 == pytest.approx(r1, abs=1e-7), name
        assert t4 == t1, name


def test_executed_position_follows_previous_target():
    c, o, h, l = _arrays(FRAMES[0][1])
    pos, kw = _costs(3)
    for name in KERNEL_NAMES:
        p = DEFAULT_PARAM_GRIDS[name][0]
        targets = eval_kernel_targets(name, p, c, o, h, l, *pos, **kw)
        executed = eval_kernel_detailed(name, p, c, o, h, l, *pos, **kw)[5]
        moved = executed[1:] != targets[:-1]
        # Only an intrabar stop can leave the executed position short of the target.
        assert np.all(executed[1:][moved] == 0), name


@pytest.mark.parametrize("history_bars", [None, 2000])
@pytest.mark.parametrize("name", ["MA", "MACD", "Bollinger", "Turtle", "KAMA", "MESA", "RegimeEMA", "Consensus"])
def test_kernel_adapter_target_matches_backtest_every_bar(name, history_bars):
    df = FRAMES[0][1].iloc[:2600].reset_index(drop=True)
    cfg = BacktestConfig.crypto(interval="4h")
    k = config_to_kernel_costs(cfg)
    c, o, h, l = _arrays(df)
    p = DEFAULT_PARAM_GRIDS[name][len(DEFAULT_PARAM_GRIDS[name]) // 2]
    targets = eval_kernel_targets(
        name, p, c, o, h, l, k["sb"], k["ss"], k["cm"], k["lev"], k["dc"],
        dc_short=k["dc_short"], sl=k["sl"], pfrac=k["pfrac"], sl_slip=k["sl_slip"],
    )
    adapter = KernelAdapter(name, p, cfg, history_bars=history_bars)
    window = 300
    mismatches = []
    first = window - 1
    for end in range(first, len(df)):
        sig = adapter.generate_signal(df.iloc[max(0, end - window + 1):end + 1], "X")
        if adapter.get_position() != int(targets[end]):
            mismatches.append(end)
        if sig is not None and end > first:
            assert int(targets[end]) != int(targets[end - 1]), (name, end)
    assert not mismatches, f"{name}: {len(mismatches)} bars differ, first at {mismatches[:5]}"


class TestParamResolution:
    @pytest.mark.parametrize("name", KERNEL_NAMES)
    def test_each_named_key_lands_in_its_slot(self, name):
        names = KERNEL_PARAM_NAMES[name]
        grid = DEFAULT_PARAM_GRIDS[name]
        base = grid[0]
        for i, key in enumerate(names):
            alt = next((g[i] for g in grid if g[i] != base[i]), None)
            if alt is None:
                continue
            got = resolve_kernel_params(name, {key: alt})
            assert got[i] == alt, (name, key)
            assert all(got[j] == base[j] for j in range(len(names)) if j != i), (name, key)

    def test_regime_ema_documented_keys(self):
        names = KERNEL_PARAM_NAMES["RegimeEMA"]
        got = resolve_kernel_params("RegimeEMA", {"fast_ema": 10, "slow_ema": 40, "vol_threshold": 0.02})
        assert got[names.index("fast_ema")] == 10
        assert got[names.index("slow_ema")] == 40
        assert got[names.index("vol_threshold")] == 0.02
        legacy = resolve_kernel_params("RegimeEMA", {"ema_fast": 10, "ema_slow": 40, "vol_threshold": 0.02})
        assert legacy == got

    @pytest.mark.parametrize("bad", [{"fast": 3}, {"short": 5, "ma_short": 6}])
    def test_unknown_or_duplicate_keys_raise(self, bad):
        with pytest.raises(ValueError):
            resolve_kernel_params("MA", bad)

    def test_wrong_tuple_length_raises(self):
        with pytest.raises(ValueError):
            resolve_kernel_params("MA", (5,))
        with pytest.raises(ValueError):
            KernelAdapter("Consensus", (10, 50, 14))

    def test_adapter_rejects_unknown_dict_key(self):
        with pytest.raises(ValueError):
            KernelAdapter("RegimeEMA", {"bogus": 1})


def _hourly_and_4h(n_hours=24 * 200, seed=3):
    h1 = _synthetic(n=n_hours, seed=seed, freq="1h")
    g = h1.set_index("date").resample("4h", label="left", closed="left")
    h4 = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
    }).dropna().reset_index()
    return h1, h4


@pytest.mark.parametrize("mode", ["trend_filter", "consensus", "primary"])
def test_multi_tf_fused_positions_are_causal(mode):
    """Changing the last hour of a 4h bar must not change any earlier fused position."""
    h1, h4 = _hourly_and_4h()
    cfg = BacktestConfig.crypto(stop_loss_pct=0.03, interval="1h", leverage=5.0)
    tf = {"1h": ("MA", (5, 20)), "4h": ("MA", (10, 30))}

    def fused(a1, a4):
        return np.asarray(compute_fused_positions(
            tf, {"1h": a1.set_index("date"), "4h": a4.set_index("date")}, cfg, mode=mode))

    base = fused(h1, h4)
    checked = 0
    for j in range(60, len(h4) - 1, 17):
        t0 = h4["date"].iloc[j]
        idx = h1.index[(h1["date"] >= t0) & (h1["date"] < t0 + pd.Timedelta(hours=4))]
        if len(idx) != 4:
            continue
        a1, a4 = h1.copy(), h4.copy()
        last = idx[-1]
        crash = float(a1.loc[last, "open"]) * 0.85
        a1.loc[last, ["low", "close"]] = [crash, crash]
        a4.loc[j, ["low", "close"]] = [min(float(a4.loc[j, "low"]), crash), crash]
        pert = fused(a1, a4)
        assert np.array_equal(base[:last], pert[:last]), (mode, str(t0))
        checked += 1
    assert checked > 5


def test_multi_tf_coarse_target_waits_for_coarse_close():
    """A 4h target reaches the 1h grid only from the hour ending with the 4h close."""
    h1, h4 = _hourly_and_4h(n_hours=24 * 60)
    cfg = BacktestConfig.crypto(interval="1h")
    fused = np.asarray(compute_fused_positions(
        {"1h": ("MA", (5, 20)), "4h": ("MA", (10, 30))},
        {"1h": h1.set_index("date"), "4h": h4.set_index("date")}, cfg, mode="primary"))
    k = config_to_kernel_costs(BacktestConfig.crypto(interval="4h"))
    c, o, h, l = _arrays(h4)
    t4 = eval_kernel_targets("MA", (10, 30), c, o, h, l, k["sb"], k["ss"], k["cm"], k["lev"], k["dc"],
                             dc_short=k["dc_short"], sl=k["sl"], pfrac=k["pfrac"], sl_slip=k["sl_slip"])
    hour_of_bar = ((h1["date"] - h1["date"].iloc[0]) // pd.Timedelta(hours=1)).to_numpy()
    for i in range(8, len(h1)):
        closed = (hour_of_bar[i] + 1) // 4 - 1
        expected = int(t4[closed]) if closed >= 0 else 0
        assert fused[i] == expected, i


def test_wfo_multi_tf_with_no_windows_is_not_a_perfect_dsr():
    out = wfo_multi_tf(
        {"1h": ("MA", (5, 20))}, {"1h": _synthetic(n=20, freq="1h")},
        windows=[(0.5, 0.6, 0.7)], n_mc_paths=0,
    )
    assert out["dsr_p"] == 0.0
    assert out["oos_trades"] == 0


def test_wfo_multi_tf_deflates_with_the_bar_year(monkeypatch):
    import sys

    seen = {}
    mtf = sys.modules["quant_framework.backtest.multi_tf"]

    def _capture(sharpe, n_trials, n_bars, *args, **kwargs):
        seen.update(sharpe=sharpe, n_bars=n_bars, bars_per_year=kwargs.get("bars_per_year"))
        return 0.5

    monkeypatch.setattr(mtf, "deflated_sharpe", _capture)
    h1, h4 = _hourly_and_4h(n_hours=24 * 40)
    h4 = h4.copy()
    h4["funding_rate"] = 0.0
    wfo_multi_tf(
        {"4h": ("MA", (5, 20))}, {"4h": h4.set_index("date")},
        BacktestConfig.crypto(interval="4h"),
        windows=[(0.0, 0.0, 1.0)], n_mc_paths=0,
    )
    assert seen["bars_per_year"] == 2190
    assert seen["n_bars"] == len(h4)

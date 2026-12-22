"""scripts/comprehensive_backtest.py: fail-closed selection and out-of-sample phases."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant_framework
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernel_common import config_to_kernel_costs
from quant_framework.backtest.robust_scan import RobustScanResult

_SCRIPT = Path(quant_framework.__file__).resolve().parents[1] / "scripts" / "comprehensive_backtest.py"


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("comprehensive_backtest_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cb = _load_pipeline()


def _info(sharpe, trades=30, dsr_p=0.96, mc_pos=0.8, mc_mean=1.0, params=(5, 20)):
    return {
        "params": params, "oos_ret": 10.0, "sharpe": sharpe, "dsr_p": dsr_p, "wf_score": sharpe,
        "ann_ret": 10.0, "oos_dd": 5.0, "oos_trades": trades, "mc_mean": mc_mean,
        "mc_pct_positive": mc_pos, "bootstrap_mean": 1.0,
    }


def _strategies(selection):
    return getattr(selection, "strategies", selection)


def _ohlcv_df(n=800, seed=3, start="2024-01-01"):
    rng = np.random.RandomState(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.015, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n, freq="4h", tz="UTC"),
        "open": open_,
        "high": np.maximum(open_, close) * 1.004,
        "low": np.minimum(open_, close) * 0.996,
        "close": close,
        "volume": rng.uniform(1e3, 2e3, n),
        "funding_rate": np.zeros(n),
    })


def _arrays(df):
    out = {k: np.ascontiguousarray(df[col].values, dtype=np.float64)
           for k, col in (("c", "close"), ("o", "open"), ("h", "high"), ("l", "low"))}
    if "funding_rate" in df.columns:
        out["funding"] = np.ascontiguousarray(df["funding_rate"].values, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Phase 2: fail closed
# ---------------------------------------------------------------------------

def test_phase2_fails_closed_when_nothing_passes():
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(0.2), "RSI": _info(0.1)}})
    assert _strategies(cb.phase2_select(scan)) == []


def test_phase2_relaxed_only_when_allowed_and_labelled():
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(0.2), "RSI": _info(0.1)}})
    sel = cb.phase2_select(scan, allow_relaxed=True)
    assert sel.mode == "relaxed" and sel.relaxed
    assert [s.strategy for s in sel.strategies] == ["MA", "RSI"]
    strict = cb.phase2_select(RobustScanResult(per_symbol={"BTC": {"MA": _info(1.0)}}), allow_relaxed=True)
    assert strict.mode == "strict" and not strict.relaxed


def test_phase2_mc_gate_rejects_combos_without_robustness_results():
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(1.0, mc_pos=0.0, mc_mean=0.0)}})
    assert _strategies(cb.phase2_select(scan)) == []


def test_require_selection_exits_with_instructions():
    with pytest.raises(SystemExit, match="--allow-relaxed"):
        cb.require_selection(cb.Selection([], "none", "strict"))


def _run_main(monkeypatch, tmp_path, argv):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _ohlcv_df().to_csv(data_dir / "BTC_4h.csv", index=False)
    scan = RobustScanResult(per_symbol={"BTC": {"MA": _info(0.2)}}, total_combos=1)
    monkeypatch.setattr(cb, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(cb, "DATA_4H", str(data_dir))
    monkeypatch.setattr(cb, "REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(cb, "CRYPTO_SYMBOLS", ["BTC"])
    monkeypatch.setattr(cb, "phase1_robust_scan", lambda *a, **k: scan)
    monkeypatch.setattr(sys, "argv", ["comprehensive_backtest.py", *argv])
    cb.main()


def test_main_requires_funding_rate_column(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df = _ohlcv_df().drop(columns=["funding_rate"])
    df.to_csv(data_dir / "BTC_4h.csv", index=False)
    monkeypatch.setattr(cb, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(cb, "DATA_4H", str(data_dir))
    monkeypatch.setattr(cb, "CRYPTO_SYMBOLS", ["BTC"])
    monkeypatch.setattr(sys, "argv", ["comprehensive_backtest.py", "--fast"])
    with pytest.raises(SystemExit, match="funding_rate"):
        cb.main()


def test_main_stops_when_nothing_passes(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, ["--fast", "--single-holdout"])
    assert exc.value.code not in (0, None)
    assert not (tmp_path / "reports").exists()


def test_main_relaxed_run_is_labelled_everywhere(monkeypatch, tmp_path, caplog):
    _run_main(monkeypatch, tmp_path, ["--fast", "--allow-relaxed", "--single-holdout"])
    report = next((tmp_path / "reports").glob("*.md")).read_text()
    payload = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert "RELAXED MODE" in report
    assert payload["selection_mode"] == "relaxed"
    assert "RELAXED MODE" in caplog.text


# ---------------------------------------------------------------------------
# Phase 3: out-of-sample only
# ---------------------------------------------------------------------------

def _selected(symbol="TEST", strategy="MA", params=(5, 20)):
    return cb.SelectedStrategy(
        symbol=symbol, strategy=strategy, params=params, oos_ret=0.0, sharpe=1.0, dsr_p=0.96,
        wf_score=1.0, ann_ret=0.0, oos_dd=0.0, oos_trades=10, mc_mean=0.0,
        mc_pct_positive=1.0, bootstrap_mean=0.0,
    )


def _window_split(eval_start_frac=cb.DEFAULT_EVAL_START_FRAC):
    return cb.split_selection_eval_windows(eval_start_frac=eval_start_frac)


def test_phase3_reports_only_evaluation_test_windows():
    df = _ohlcv_df()
    n = len(df)
    dates = pd.DatetimeIndex(df["date"])
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    split = _window_split()
    (res,) = cb.phase3_detailed(
        [_selected()], {"TEST": _arrays(df)}, {"TEST": dates}, cfg, window_split=split,
    )
    first_eval_test = int(n * split.evaluation_windows[0][1])
    assert res.equity.index[0] == dates[first_eval_test]
    # Stitched evaluation tests cover [first_eval_test, n).
    assert res.equity.index[-1] == dates[-1]
    assert len(res.windows) == len(split.evaluation_windows)
    # Must not include any selection-span bar.
    assert res.equity.index[0] >= dates[int(n * split.eval_start_frac)]


def test_phase3_does_not_rescan_evaluation_windows(monkeypatch):
    df = _ohlcv_df()
    calls = []
    real_scan = cb.scan_all_kernels

    def spy(c, o, h, l, config, **kw):
        calls.append(len(c))
        return real_scan(c, o, h, l, config, **kw)

    monkeypatch.setattr(cb, "scan_all_kernels", spy)
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    split = _window_split()
    frozen = (5, 20)
    (res,) = cb.phase3_detailed(
        [_selected(params=frozen)], {"TEST": _arrays(df)}, {"TEST": pd.DatetimeIndex(df["date"])},
        cfg, window_split=split,
    )
    assert calls == []
    assert tuple(res.params) == frozen
    assert all(tuple(f.params) == frozen and not f.gated for f in res.windows)


def test_phase3_selection_and_eval_equity_do_not_overlap():
    df = _ohlcv_df(n=1200)
    n = len(df)
    dates = pd.DatetimeIndex(df["date"])
    cfg = BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h")
    split = _window_split()
    # Selection-span stitch (what Phase 1/2 see).
    sel_splits = cb.wf_splits(n, windows=list(split.selection_windows))
    sel_fits = cb.wf_fit("MA", _arrays(df), cfg, sel_splits)
    sel_eq, _ = cb.wf_oos_equity(
        "MA", sel_fits, _arrays(df), dates, cfg, sel_splits,
    )
    (eval_res,) = cb.phase3_detailed(
        [_selected()], {"TEST": _arrays(df)}, {"TEST": dates}, cfg, window_split=split,
    )
    assert sel_eq.index[-1] < eval_res.equity.index[0]


# ---------------------------------------------------------------------------
# Phase 4: ERC weights, walk-forward estimation, timestamp alignment
# ---------------------------------------------------------------------------

def _orthogonal_returns(vols, reps=20):
    h = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)
    cols = h[:, 1:1 + len(vols)] * np.asarray(vols)
    return np.tile(cols, (reps, 1))


def test_risk_parity_weights_equalise_risk_contributions():
    hist = _orthogonal_returns([0.01, 0.02, 0.03])
    w = cb.allocation_weights("Risk Parity (ERC)", hist)
    np.testing.assert_allclose(w, [6 / 11, 3 / 11, 2 / 11], atol=1e-6)
    cov = np.cov(hist, rowvar=False)
    rc = w * (cov @ w)
    np.testing.assert_allclose(rc, rc.mean(), rtol=1e-5)


def test_inverse_vol_weights():
    w = cb.allocation_weights("Inverse Volatility", _orthogonal_returns([0.01, 0.02, 0.03]))
    np.testing.assert_allclose(w, [6 / 11, 3 / 11, 2 / 11], atol=1e-9)


def _detailed(symbol, strategy, equity):
    return cb.DetailedResult(symbol=symbol, strategy=strategy, params=(1,), metrics={},
                             equity=equity, n_trades=1)


def _sleeves(n=600, seed=0, tail_shock=0.0):
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    out = []
    for j, (sym, vol) in enumerate((("AAA", 0.01), ("BBB", 0.02), ("CCC", 0.03))):
        r = rng.normal(0.0005, vol, n)
        r[-50:] += tail_shock * (j + 1)
        out.append(_detailed(sym, "MA", pd.Series(np.cumprod(1 + r), index=idx)))
    return out


def test_phase4_weights_use_only_earlier_blocks():
    base = cb.phase4_portfolio(_sleeves(), 2190.0)
    shocked = cb.phase4_portfolio(_sleeves(tail_shock=0.05), 2190.0)
    for p, q in zip(base, shocked):
        assert [rb["weights"] for rb in p.rebalances] == [rb["weights"] for rb in q.rebalances]
        assert p.equity.iloc[-1] != q.equity.iloc[-1]


def test_phase4_evaluates_after_the_first_block():
    sleeves = _sleeves()
    n_blocks = max(2, len(_window_split().evaluation_windows))
    (ew, iv, erc) = cb.phase4_portfolio(sleeves, 2190.0, n_blocks=n_blocks)
    first_eval = sleeves[0].equity.index[len(sleeves[0].equity) // n_blocks]
    assert ew.equity.index[1] == first_eval
    assert [rb["date"] for rb in erc.rebalances][0] == first_eval
    assert erc.weights["AAA"] > erc.weights["BBB"] > erc.weights["CCC"]


def test_main_uses_selection_windows_only_for_phase1(monkeypatch, tmp_path):
    """Phase 1 must not receive evaluation windows (no peeking)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _ohlcv_df().to_csv(data_dir / "BTC_4h.csv", index=False)
    captured = {}

    def fake_scan(data, config, window_split, fast=False):
        captured["windows"] = list(window_split.selection_windows)
        captured["eval"] = list(window_split.evaluation_windows)
        captured["role_frac"] = window_split.eval_start_frac
        return RobustScanResult(
            per_symbol={"BTC": {"MA": _info(1.0)}},
            total_combos=1,
            role="selection",
            wf_windows=tuple(window_split.selection_windows),
            eval_start_frac=window_split.eval_start_frac,
        )

    monkeypatch.setattr(cb, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(cb, "DATA_4H", str(data_dir))
    monkeypatch.setattr(cb, "REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(cb, "CRYPTO_SYMBOLS", ["BTC"])
    monkeypatch.setattr(cb, "phase1_robust_scan", fake_scan)
    monkeypatch.setattr(cb, "selection_span_pbo", lambda *a, **k: {})
    monkeypatch.setattr(sys, "argv", ["comprehensive_backtest.py", "--fast", "--skip-pbo", "--single-holdout"])
    cb.main()
    split = _window_split()
    assert captured["windows"] == list(split.selection_windows)
    assert captured["eval"] == list(split.evaluation_windows)
    payload = __import__("json").loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert payload["window_split"]["eval_start_frac"] == split.eval_start_frac
    assert payload["scan_stats"]["role"] == "selection"
    report = next((tmp_path / "reports").glob("*.md")).read_text()
    assert "PBO was not computed" in report
    assert payload["pbo_computed"] is False


def test_phase4_aligns_sleeves_by_timestamp():
    idx = pd.date_range("2025-01-01", periods=700, freq="4h", tz="UTC")
    a_idx, b_idx = idx[:600], idx[100:]
    a = np.ones(600)
    a[550:] = 1.1
    b = np.ones(600)
    b[400:] = 1.2
    port = cb.phase4_portfolio(
        [_detailed("AAA", "MA", pd.Series(a, index=a_idx)),
         _detailed("BBB", "MA", pd.Series(b, index=b_idx))], 2190.0)[0]
    assert port.equity.index.isin(a_idx.intersection(b_idx)).all()
    rets = port.equity.pct_change().dropna()
    jumps = rets[rets.abs() > 1e-12]
    assert list(jumps.index) == [b_idx[400], a_idx[550]]
    np.testing.assert_allclose(jumps.values, [0.5 * 0.2, 0.5 * 0.1])


# ---------------------------------------------------------------------------
# Phase 5: scenarios really are cheaper / more expensive
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("base", [
    BacktestConfig.crypto(stop_loss_pct=0.4, interval="4h"),
    BacktestConfig.crypto(leverage=3.0, stop_loss_pct=0.2, interval="4h"),
    BacktestConfig.stock_ibkr(interval="1d"),
])
def test_cost_scenarios_are_strictly_ordered_in_the_kernel(base):
    sc = {k: config_to_kernel_costs(v) for k, v in cb.cost_scenarios(base).items()}
    for key in ("cm", "dc", "sl_slip", "funding_scale"):
        if sc["base"][key] > 0:
            assert sc["optimistic"][key] < sc["base"][key] < sc["pessimistic"][key], key
    assert sc["optimistic"]["sb"] < sc["base"]["sb"] < sc["pessimistic"]["sb"]
    assert sc["pessimistic"]["cm"] == pytest.approx(2 * sc["base"]["cm"])
    for key in ("lev", "sl", "pfrac", "bars_per_year"):
        assert sc["optimistic"][key] == sc["base"][key] == sc["pessimistic"][key]

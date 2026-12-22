#!/usr/bin/env python3
"""Real-data checks for the funding fail-closed and halt-recovery fixes.

Uses the downloaded USDT-M 4h CSVs under data/4h.  Unit tests alone are not
treated as evidence that the research path charges real settlements.
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_framework.backtest.api import _normalize_multi_data, optimize
from quant_framework.backtest.config import BacktestConfig, safe_stop_loss
from quant_framework.backtest.kernels import KERNEL_NAMES, run_kernel
from quant_framework.backtest.robust_scan import (
    run_robust_scan,
    split_selection_eval_windows,
)
from quant_framework.live.price_feed import (
    BarEvent,
    BinanceCombinedFeed,
    PriceFeedManager,
    _merge_window_with_klines,
)

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "comprehensive_backtest_real", ROOT / "scripts" / "comprehensive_backtest.py",
)
cb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cb
_spec.loader.exec_module(cb)

SYMBOLS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT"]
DATA = ROOT / "data" / "4h"


def load_all():
    frames = {}
    for sym in SYMBOLS:
        path = DATA / f"{sym}_4h.csv"
        df = cb.load_csv(str(path))
        if "funding_rate" not in df.columns:
            raise SystemExit(f"{path} missing funding_rate")
        frames[sym] = df
    return frames


def funding_shape(frames):
    rows = []
    for sym, df in frames.items():
        rates = df["funding_rate"].to_numpy(dtype=float)
        hours = pd.to_datetime(df["date"], utc=True).dt.hour
        settle = hours.isin([0, 8, 16]).to_numpy()
        rows.append({
            "symbol": sym,
            "bars": int(len(df)),
            "start": str(df["date"].iloc[0]),
            "end": str(df["date"].iloc[-1]),
            "nonzero": int(np.count_nonzero(rates)),
            "nonzero_off_settlement": int(np.count_nonzero(rates[~settle])),
            "mean_abs_settlement": float(np.mean(np.abs(rates[settle]))),
            "forward_fill_would_charge_bars": int(len(rates)),
        })
    return rows


def kernel_arms(frames):
    sl = safe_stop_loss(1.0)
    hist = BacktestConfig.crypto(leverage=1.0, stop_loss_pct=sl, interval="4h")
    stress = BacktestConfig.crypto_constant_funding_stress(
        leverage=1.0, stop_loss_pct=sl, interval="4h",
    )
    out = []
    for sym, df in frames.items():
        c = df["close"].to_numpy(dtype=float)
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        fr = df["funding_rate"].to_numpy(dtype=float)
        real = run_kernel("MA", (10, 50), c, o, h, l, hist, funding=fr)
        zero = run_kernel("MA", (10, 50), c, o, h, l, hist, funding=np.zeros(len(c)))
        named = run_kernel("MA", (10, 50), c, o, h, l, stress)
        raised = False
        try:
            run_kernel("MA", (10, 50), c, o, h, l, hist)
        except ValueError:
            raised = True
        out.append({
            "symbol": sym,
            "ma_hist_ret": real.ret_pct,
            "ma_zero_funding_ret": zero.ret_pct,
            "ma_constant_stress_ret": named.ret_pct,
            "hist_differs_from_zero": abs(real.ret_pct - zero.ret_pct) > 1e-9,
            "missing_funding_raises": raised,
        })
    return out


def scan_real(frames):
    data = {}
    for sym, df in frames.items():
        data[sym] = cb.df_to_arrays(df)
    split = split_selection_eval_windows()
    cfg = BacktestConfig.crypto(leverage=1.0, stop_loss_pct=safe_stop_loss(1.0), interval="4h")
    scan = run_robust_scan(
        symbols=list(data),
        data=data,
        config=cfg,
        strategies=KERNEL_NAMES,
        wf_windows=list(split.selection_windows),
        embargo=split.embargo,
        n_mc_paths=10,
        n_shuffle_paths=8,
        n_bootstrap_paths=8,
        bootstrap_block=20,
        role="selection",
        eval_start_frac=split.eval_start_frac,
        parallel_symbols="serial",
    )
    selection = cb.phase2_select(scan, allow_relaxed=False)
    best = None
    for sym, strats in scan.per_symbol.items():
        for name, info in strats.items():
            row = {
                "symbol": sym,
                "strategy": name,
                "sharpe": info.get("sharpe"),
                "dsr_p": info.get("dsr_p"),
                "n_trials": info.get("n_trials"),
            }
            if best is None or (row["dsr_p"] or 0) > (best["dsr_p"] or 0):
                best = row
    packed, symbols = _normalize_multi_data(frames)
    return {
        "n_trials": scan.n_trials,
        "strict_pass": len(selection.strategies),
        "selection_mode": selection.mode,
        "best_dsr": best,
        "optimize_symbols": symbols,
        "optimize_packed": sorted(packed),
        "optimize_has_funding": all("funding" in packed[s] for s in packed),
    }


async def halt_on_real_btc(df: pd.DataFrame):
    """Drop one real 4h bar, merge it back the way reconnect does, and replay."""
    bars = []
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.date).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        bars.append(BarEvent("BTCUSDT", ts, float(row.open), float(row.high),
                             float(row.low), float(row.close), float(row.volume), "4h"))
    # Use a mid-sample window so the gap is inside real BTC history.
    window = bars[100:112]
    # One missing 4h bar is only a 2.0-interval gap; halt needs > 2.5 intervals.
    dropped = {4, 5}
    mgr = PriceFeedManager(interval="4h")
    feed = BinanceCombinedFeed("BTCUSDT", ["4h"])
    got = []
    mgr.on_bar(lambda b: got.append(b.timestamp))
    mgr._multi_tf_feeds["BTCUSDT"] = feed

    async def ingest(bar):
        key = f"{bar.symbol}:{bar.interval}"
        state = mgr._feed_state.setdefault(
            key, mgr._blank_state(interval="4h", symbol=bar.symbol),
        )
        await mgr._ingest_bar(key, state, bar)

    for i, bar in enumerate(window):
        if i in dropped:
            continue
        feed._windows["4h"].append(bar)
        await ingest(bar)
    halted_after_gap = mgr.is_halted("BTCUSDT")
    klines = []
    for bar in window:
        ts_ms = int(bar.timestamp.timestamp() * 1000)
        klines.append([ts_ms, bar.open, bar.high, bar.low, bar.close, bar.volume, ts_ms])
    added = _merge_window_with_klines(feed._windows["4h"], "BTCUSDT", "4h", klines)
    for bar in added:
        await ingest(bar)
    expected = [b.timestamp for b in window]
    return {
        "halted_after_gap": halted_after_gap,
        "recovered": not mgr.is_halted("BTCUSDT"),
        "dispatched": len(got),
        "expected": len(expected),
        "same_timestamps": got == expected,
        "missing": [str(ts) for ts in expected if ts not in got],
        "gap_bars": [str(window[i].timestamp) for i in sorted(dropped)],
        # Historical bar timestamps fail the live age check; recovery is
        # judged by halt state and the bars the strategy actually received.
        "halted_after_recovery": bool(mgr.get_health()["halted"]),
    }


def main():
    frames = load_all()
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "funding_shape": funding_shape(frames),
        "kernel_arms": kernel_arms(frames),
        "scan": scan_real(frames),
        "halt": asyncio.run(halt_on_real_btc(frames["BTC"])),
    }
    out = ROOT / "reports" / "real_perp_fix_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    arms_ok = all(r["hist_differs_from_zero"] and r["missing_funding_raises"] for r in report["kernel_arms"])
    halt_ok = report["halt"]["same_timestamps"] and report["halt"]["recovered"]
    scan_ok = sorted(report["scan"]["optimize_packed"]) == sorted(SYMBOLS) and report["scan"]["optimize_has_funding"]
    if not (arms_ok and halt_ok and scan_ok):
        raise SystemExit("real-data validation failed")


if __name__ == "__main__":
    main()

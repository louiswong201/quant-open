#!/usr/bin/env python3
"""Before/after: spot + constant unsigned funding vs perp + historical signed funding.

Both arms use the PR #2 selection/eval window split.  Selection logic is
unchanged (this branch is main @ 96d17f1, not the frozen-params PR).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from quant_framework.backtest.config import BacktestConfig, safe_stop_loss
from quant_framework.backtest.kernels import KERNEL_NAMES
from quant_framework.backtest.robust_scan import (
    DEFAULT_EMBARGO,
    DEFAULT_EVAL_START_FRAC,
    DEFAULT_WF_WINDOWS,
    run_robust_scan,
    split_selection_eval_windows,
)

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "comprehensive_backtest_compare_funding", _ROOT / "scripts" / "comprehensive_backtest.py",
)
cb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cb
_spec.loader.exec_module(cb)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("compare_funding")


def load_arm(symbols, folder: Path, require_funding: bool):
    data, dates = {}, {}
    for sym in symbols:
        path = folder / f"{sym}_4h.csv"
        df = cb.load_csv(str(path))
        arrays = cb.df_to_arrays(df)
        if require_funding and "funding" not in arrays:
            raise SystemExit(f"{path} missing funding_rate")
        data[sym] = arrays
        dates[sym] = pd.DatetimeIndex(df["date"])
        log.info("%s %s: %d bars %s → %s funding=%s",
                 folder.name, sym, len(df), dates[sym][0], dates[sym][-1],
                 "yes" if "funding" in arrays else "no")
    return data, dates


def run_arm(name, data, dates, config, window_split, *, fast=True):
    t0 = time.time()
    scan = run_robust_scan(
        symbols=list(data.keys()),
        data=data,
        config=config,
        strategies=KERNEL_NAMES,
        wf_windows=list(window_split.selection_windows),
        embargo=window_split.embargo,
        n_mc_paths=10 if fast else 30,
        n_shuffle_paths=8 if fast else 20,
        n_bootstrap_paths=8 if fast else 20,
        bootstrap_block=20,
        role="selection",
        eval_start_frac=window_split.eval_start_frac,
        parallel_symbols="serial",
    )
    selection = cb.phase2_select(scan, allow_relaxed=False)
    detailed = cb.phase3_detailed(
        selection.strategies, data, dates, config, window_split=window_split, top_n=30,
    ) if selection.strategies else []
    portfolios = cb.phase4_portfolio(
        detailed, config.bars_per_year,
        n_blocks=max(2, len(window_split.evaluation_windows)),
    ) if detailed else []

    n_tested = sum(len(v) for v in scan.per_symbol.values())
    eval_sharpes = [d.metrics["sharpe"] for d in detailed]
    port = {p.name: p.metrics["sharpe"] for p in portfolios}
    return {
        "arm": name,
        "n_tested": n_tested,
        "n_passed": len(selection.strategies),
        "pass_rate": f"{len(selection.strategies)}/{n_tested}",
        "best_selection_sharpe": max((s.sharpe for s in selection.strategies), default=float("nan")),
        "best_selection_dsr_p": max((s.dsr_p for s in selection.strategies), default=float("nan")),
        "eval_sharpe_mean": float(np.mean(eval_sharpes)) if eval_sharpes else None,
        "eval_sharpe_median": float(np.median(eval_sharpes)) if eval_sharpes else None,
        "eval_sharpe_max": float(np.max(eval_sharpes)) if eval_sharpes else None,
        "portfolio_sharpes": port,
        "selected": [
            {"symbol": s.symbol, "strategy": s.strategy, "sharpe": s.sharpe, "dsr_p": s.dsr_p}
            for s in selection.strategies[:40]
        ],
        "elapsed_s": time.time() - t0,
    }


def main():
    symbols = cb.CRYPTO_SYMBOLS
    spot_dir = _ROOT / "data" / "spot_4h"
    perp_dir = _ROOT / "data" / "4h"
    window_split = split_selection_eval_windows(
        DEFAULT_WF_WINDOWS, eval_start_frac=DEFAULT_EVAL_START_FRAC, embargo=DEFAULT_EMBARGO,
    )
    sl = safe_stop_loss(1.0)

    before_data, before_dates = load_arm(symbols, spot_dir, require_funding=False)
    after_data, after_dates = load_arm(symbols, perp_dir, require_funding=True)

    before = run_arm(
        "before_spot_constant",
        before_data, before_dates,
        BacktestConfig.crypto_constant_funding_stress(leverage=1.0, stop_loss_pct=sl, interval="4h"),
        window_split,
    )
    after = run_arm(
        "after_perp_historical",
        after_data, after_dates,
        BacktestConfig.crypto(leverage=1.0, stop_loss_pct=sl, interval="4h"),
        window_split,
    )

    n = len(next(iter(after_data.values()))["c"])
    out = {
        "data": {
            "symbols": symbols,
            "n_bars_perp": n,
            "perp_start": str(after_dates[symbols[0]][0]),
            "perp_end": str(after_dates[symbols[0]][-1]),
            "spot_start": str(before_dates[symbols[0]][0]),
            "spot_end": str(before_dates[symbols[0]][-1]),
        },
        "before": before,
        "after": after,
    }
    reports = _ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "perp_funding_comparison.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()

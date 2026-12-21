#!/usr/bin/env python3
"""Before/after comparison: selection peeking vs hard selection/eval split.

Both arms score Phase-3/4 metrics on the *same* evaluation holdout.  The only
difference is whether Phase-2 gates may observe that holdout.

  before = scan on ALL walk-forward windows (legacy peeking)
  after  = scan on selection windows only (fixed)

Writes JSON + a short markdown summary under reports/.
"""
from __future__ import annotations

import json
import logging
import os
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
    "comprehensive_backtest_compare", _ROOT / "scripts" / "comprehensive_backtest.py",
)
cb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cb
_spec.loader.exec_module(cb)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("compare_windows")


def load_data(symbols):
    data, dates = {}, {}
    for sym in symbols:
        path = _ROOT / "data" / "4h" / f"{sym}_4h.csv"
        df = cb.load_csv(str(path))
        data[sym] = cb.df_to_arrays(df)
        dates[sym] = pd.DatetimeIndex(df["date"])
        log.info("%s: %d bars %s → %s", sym, len(df), dates[sym][0], dates[sym][-1])
    return data, dates


def run_arm(name, data, dates, config, wf_windows, window_split, *, fast=True):
    t0 = time.time()
    role = "selection" if name == "after" else "full"
    scan = run_robust_scan(
        symbols=list(data.keys()),
        data=data,
        config=config,
        strategies=KERNEL_NAMES,
        wf_windows=list(wf_windows),
        embargo=window_split.embargo,
        n_mc_paths=10 if fast else 30,
        n_shuffle_paths=8 if fast else 20,
        n_bootstrap_paths=8 if fast else 20,
        bootstrap_block=20,
        role=role,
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
    best_dsr = max((s.dsr_p for s in selection.strategies), default=float("nan"))
    best_sel_sharpe = max((s.sharpe for s in selection.strategies), default=float("nan"))
    eval_sharpes = [d.metrics["sharpe"] for d in detailed]
    port = {p.name: p.metrics["sharpe"] for p in portfolios}

    summary = {
        "arm": name,
        "role": scan.role,
        "wf_windows": [list(w) for w in scan.wf_windows],
        "n_tested": n_tested,
        "n_passed": len(selection.strategies),
        "pass_rate": f"{len(selection.strategies)}/{n_tested}",
        "best_selection_sharpe": best_sel_sharpe,
        "best_selection_dsr_p": best_dsr,
        "n_eval_sleeves": len(detailed),
        "eval_sharpe_mean": float(np.mean(eval_sharpes)) if eval_sharpes else None,
        "eval_sharpe_median": float(np.median(eval_sharpes)) if eval_sharpes else None,
        "eval_sharpe_max": float(np.max(eval_sharpes)) if eval_sharpes else None,
        "portfolio_sharpes": port,
        "selected": [
            {"symbol": s.symbol, "strategy": s.strategy, "sharpe": s.sharpe,
             "dsr_p": s.dsr_p, "ann_ret": s.ann_ret, "oos_dd": s.oos_dd}
            for s in selection.strategies[:40]
        ],
        "eval_detailed": [
            {"symbol": d.symbol, "strategy": d.strategy,
             "span": f"{d.equity.index[0]:%Y-%m-%d}→{d.equity.index[-1]:%Y-%m-%d}",
             **{k: d.metrics[k] for k in ("ret_pct", "ann_ret", "sharpe", "max_dd")}}
            for d in detailed[:30]
        ],
        "elapsed_s": time.time() - t0,
    }
    return summary, selection, detailed, portfolios


def main():
    symbols = cb.CRYPTO_SYMBOLS
    data, dates = load_data(symbols)
    config = BacktestConfig.crypto(
        leverage=1.0, stop_loss_pct=safe_stop_loss(1.0), interval="4h",
    )
    window_split = split_selection_eval_windows(
        DEFAULT_WF_WINDOWS, eval_start_frac=DEFAULT_EVAL_START_FRAC, embargo=DEFAULT_EMBARGO,
    )
    n = len(next(iter(data.values()))["c"])
    cut = window_split.bar_cut(n)
    cut_date = dates[symbols[0]][cut]
    eval_start = dates[symbols[0]][int(n * window_split.evaluation_test_start_frac)]
    log.info("Cut frac=%.2f → bar %d (%s); first eval test %s",
             window_split.eval_start_frac, cut, cut_date, eval_start)

    before, _, _, _ = run_arm(
        "before_peeking", data, dates, config, DEFAULT_WF_WINDOWS, window_split, fast=True,
    )
    after, _, _, _ = run_arm(
        "after_separated", data, dates, config, window_split.selection_windows,
        window_split, fast=True,
    )

    out = {
        "data": {
            "symbols": symbols,
            "n_bars": n,
            "date_start": str(dates[symbols[0]][0]),
            "date_end": str(dates[symbols[0]][-1]),
            "eval_start_frac": window_split.eval_start_frac,
            "selection_end_date": str(cut_date),
            "first_eval_test_date": str(eval_start),
            "selection_windows": [list(w) for w in window_split.selection_windows],
            "evaluation_windows": [list(w) for w in window_split.evaluation_windows],
        },
        "before": before,
        "after": after,
    }
    reports = _ROOT / "reports"
    reports.mkdir(exist_ok=True)
    json_path = reports / "selection_eval_window_comparison.json"
    json_path.write_text(json.dumps(out, indent=2, default=str))

    lines = [
        "# Selection vs Evaluation Window — Before/After",
        "",
        f"- Bars: {n} ({dates[symbols[0]][0]:%Y-%m-%d} → {dates[symbols[0]][-1]:%Y-%m-%d})",
        f"- Cut: {window_split.eval_start_frac:.0%} → selection ends {cut_date:%Y-%m-%d}; "
        f"first eval test {eval_start:%Y-%m-%d}",
        f"- Both arms score Phase 3/4 on the same evaluation holdout.",
        "",
        "| Metric | Before (peeking) | After (separated) |",
        "|--------|------------------|-------------------|",
        f"| Pass count | {before['pass_rate']} | {after['pass_rate']} |",
        f"| Best selection Sharpe | {before['best_selection_sharpe']:+.3f} | {after['best_selection_sharpe']:+.3f} |",
        f"| Best selection DSR p | {before['best_selection_dsr_p']:.3f} | {after['best_selection_dsr_p']:.3f} |",
        f"| Eval sleeve Sharpe mean | {before['eval_sharpe_mean']} | {after['eval_sharpe_mean']} |",
        f"| Eval sleeve Sharpe median | {before['eval_sharpe_median']} | {after['eval_sharpe_median']} |",
        f"| Eval sleeve Sharpe max | {before['eval_sharpe_max']} | {after['eval_sharpe_max']} |",
    ]
    for method in ("Equal Weight", "Inverse Volatility", "Risk Parity (ERC)"):
        b = before["portfolio_sharpes"].get(method)
        a = after["portfolio_sharpes"].get(method)
        lines.append(f"| Portfolio {method} Sharpe | {b} | {a} |")
    lines.append("")
    md_path = reports / "selection_eval_window_comparison.md"
    md_path.write_text("\n".join(lines) + "\n")
    log.info("Wrote %s and %s", json_path, md_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

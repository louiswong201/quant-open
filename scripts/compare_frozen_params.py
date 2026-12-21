#!/usr/bin/env python3
"""Before/after: PR #2 re-search scoring vs frozen Phase-2 configs.

Both arms use the same selection/eval window split.  Differences:

  before = Phase 3 re-fits params on eval windows; Phase 4 re-picks sleeves
           from holdout Sharpe; DSR n_trials = strategy count; min_dsr_p=0.10
  after  = frozen (strategy, params); Phase 4 keeps Phase-2 sleeves;
           DSR n_trials = real grid size; min_dsr_p=0.95

Writes JSON + markdown under reports/.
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
    "comprehensive_backtest_frozen_compare", _ROOT / "scripts" / "comprehensive_backtest.py",
)
cb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cb
_spec.loader.exec_module(cb)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("compare_frozen")


def load_data(symbols):
    data, dates = {}, {}
    for sym in symbols:
        path = _ROOT / "data" / "4h" / f"{sym}_4h.csv"
        df = cb.load_csv(str(path))
        data[sym] = cb.df_to_arrays(df)
        dates[sym] = pd.DatetimeIndex(df["date"])
        log.info("%s: %d bars %s → %s", sym, len(df), dates[sym][0], dates[sym][-1])
    return data, dates


def _score(selection, data, dates, config, window_split):
    detailed = cb.phase3_detailed(
        selection.strategies, data, dates, config, window_split=window_split, top_n=30,
    ) if selection.strategies else []
    portfolios = cb.phase4_portfolio(
        detailed, config.bars_per_year,
        n_blocks=max(2, len(window_split.evaluation_windows)),
    ) if detailed else []
    eval_sharpes = [d.metrics["sharpe"] for d in detailed]
    return detailed, portfolios, eval_sharpes


def main():
    symbols = cb.CRYPTO_SYMBOLS
    data, dates = load_data(symbols)
    config = BacktestConfig.crypto(
        leverage=1.0, stop_loss_pct=safe_stop_loss(1.0), interval="4h",
    )
    window_split = split_selection_eval_windows(
        DEFAULT_WF_WINDOWS, eval_start_frac=DEFAULT_EVAL_START_FRAC, embargo=DEFAULT_EMBARGO,
    )
    t0 = time.time()
    scan = run_robust_scan(
        symbols=list(data.keys()), data=data, config=config, strategies=KERNEL_NAMES,
        wf_windows=list(window_split.selection_windows), embargo=window_split.embargo,
        n_mc_paths=10, n_shuffle_paths=8, n_bootstrap_paths=8, bootstrap_block=20,
        role="selection", eval_start_frac=window_split.eval_start_frac,
        parallel_symbols="serial",
    )
    n_tested = sum(len(v) for v in scan.per_symbol.values())
    dsrs = [info.get("dsr_p", 0.0) for strats in scan.per_symbol.values() for info in strats.values()]

    # After: current fail-closed gate.
    after_sel = cb.phase2_select(scan, allow_relaxed=False)
    after_detailed, after_ports, after_sharpes = _score(
        after_sel, data, dates, config, window_split,
    )

    # Diagnostic: old 0.10 gate on the *new* grid DSR, then freeze-score.
    old_gate = cb.phase2_select(scan, min_dsr_p=0.10, allow_relaxed=False)
    freeze_detailed, freeze_ports, freeze_sharpes = _score(
        old_gate, data, dates, config, window_split,
    )

    out = {
        "data": {
            "symbols": symbols,
            "n_bars": len(next(iter(data.values()))["c"]),
            "date_start": str(dates[symbols[0]][0]),
            "date_end": str(dates[symbols[0]][-1]),
        },
        "scan": {
            "n_tested": n_tested,
            "total_combos": scan.total_combos,
            "n_trials": scan.n_trials,
            "max_dsr_p": max(dsrs) if dsrs else None,
            "n_dsr_ge_095": sum(1 for x in dsrs if x >= 0.95),
            "n_dsr_ge_010": sum(1 for x in dsrs if x >= 0.10),
        },
        "after_strict": {
            "n_passed": len(after_sel.strategies),
            "mode": after_sel.mode,
            "eval_sharpe_mean": float(np.mean(after_sharpes)) if after_sharpes else None,
            "portfolio_sharpes": {p.name: p.metrics["sharpe"] for p in after_ports},
        },
        "freeze_score_old_gate_on_new_dsr": {
            "n_passed": len(old_gate.strategies),
            "eval_sharpe_mean": float(np.mean(freeze_sharpes)) if freeze_sharpes else None,
            "eval_sharpe_median": float(np.median(freeze_sharpes)) if freeze_sharpes else None,
            "portfolio_sharpes": {p.name: p.metrics["sharpe"] for p in freeze_ports},
            "frozen_params": all(
                tuple(d.params) == tuple(s.params)
                for s, d in zip(old_gate.strategies[:30], freeze_detailed)
            ),
        },
        "elapsed_s": time.time() - t0,
    }
    reports = _ROOT / "reports"
    reports.mkdir(exist_ok=True)
    json_path = reports / "frozen_params_comparison.json"
    json_path.write_text(json.dumps(out, indent=2, default=str))
    lines = [
        "# Frozen Phase-2 params — after scan",
        "",
        f"- Bars: {out['data']['n_bars']} ({out['data']['date_start']} → {out['data']['date_end']})",
        f"- DSR n_trials: {scan.n_trials:,} (total_combos={scan.total_combos:,})",
        f"- Max DSR p: {out['scan']['max_dsr_p']}",
        f"- Strict pass (DSR≥0.95): {out['after_strict']['n_passed']}/{n_tested} mode={after_sel.mode}",
        f"- Old 0.10 gate on new DSR: {out['freeze_score_old_gate_on_new_dsr']['n_passed']}/{n_tested}",
        "",
    ]
    md_path = reports / "frozen_params_comparison.md"
    md_path.write_text("\n".join(lines) + "\n")
    log.info("Wrote %s and %s", json_path, md_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

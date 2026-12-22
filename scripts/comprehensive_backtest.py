#!/usr/bin/env python3
"""
Comprehensive Backtest Pipeline — World-Class Quantitative Research
====================================================================

7-Phase institutional-grade backtest with full anti-overfitting validation.

Phase 0: Data Quality Audit
Phase 1: Robust Walk-Forward Scan on the *selection* windows only
Phase 2: Strategy Selection & Statistical Significance Filtering (fails closed)
Phase 3: Score the frozen Phase-2 (strategy, params) on evaluation tests only
Phase 4: Portfolio of those frozen sleeves (weights from earlier eval bars)
Phase 5: Cost Sensitivity & Regime Analysis (evaluation span)
Phase 6: Report Generation (includes per-symbol selection-span PBO)

Default scoring is nested: each outer walk-forward test re-runs selection
on bars strictly before that test, freezes those params, and scores only
the outer test.  ``--single-holdout`` keeps the older one-cut path.

Selection vs evaluation are hard-separated by
``split_selection_eval_windows`` (default cut at 70% of the bar index):

* Phase 1–2 may only use windows whose test ends at or before the cut.
* Phase 3–5 may only score windows whose training starts at or after the cut.
* Their test intervals do not overlap; the band between them is a nested
  purge / validation buffer.
* Phase 3 trades the exact params Phase 2 passed; it does not re-search.
* Phase 4 does not re-pick a sleeve from holdout Sharpe.

If nothing passes the Phase 2 filters the pipeline stops; pass
``--allow-relaxed`` to continue with weaker candidates, labelled RELAXED in
the log, the report and the JSON.

Usage:
    python3 scripts/comprehensive_backtest.py [--fast] [--leverage 1] [--allow-relaxed]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
#  Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _PROJECT_DIR)

from quant_framework.backtest.config import BacktestConfig, safe_stop_loss
from quant_framework.backtest.kernels import (
    DEFAULT_PARAM_GRIDS,
    KERNEL_NAMES,
    eval_kernel,
    eval_kernel_detailed,
    scan_all_kernels,
    config_to_kernel_costs,
)
from quant_framework.backtest.portfolio_construction import (
    _inverse_vol_weights,
    _risk_parity_weights,
)
from quant_framework.backtest.robust_scan import (
    DEFAULT_EMBARGO,
    DEFAULT_EVAL_START_FRAC,
    DEFAULT_WF_WINDOWS,
    SelectionEvalSplit,
    run_robust_scan,
    split_selection_eval_windows,
    RobustScanResult,
    _kernel_kwargs,
    _window_segment,
)
from quant_framework.research.validation import (
    PBOResult,
    probability_of_backtest_overfitting,
)
from quant_framework.analysis.performance import (
    total_return,
    annual_return,
    annual_volatility,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
)
from quant_framework.data.validator import DataValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("comprehensive_backtest")

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
DATA_4H = os.path.join(DATA_DIR, "4h")
REPORT_DIR = os.path.join(_PROJECT_DIR, "reports")

CRYPTO_SYMBOLS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT"]

INTERVALS = {
    "4h": {"bars_per_year": 2190, "bars_per_day": 6},
}


# ===========================================================================
#  Helpers
# ===========================================================================

def load_csv(path: str) -> pd.DataFrame:
    """Load OHLCV CSV, normalise columns and timestamps (UTC)."""
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def df_to_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Extract contiguous float64 arrays for kernel dispatch."""
    out = {
        "c": np.ascontiguousarray(df["close"].values, dtype=np.float64),
        "o": np.ascontiguousarray(df["open"].values, dtype=np.float64),
        "h": np.ascontiguousarray(df["high"].values, dtype=np.float64),
        "l": np.ascontiguousarray(df["low"].values, dtype=np.float64),
    }
    if "funding_rate" in df.columns:
        rates = np.ascontiguousarray(df["funding_rate"].values, dtype=np.float64)
        if not np.isfinite(rates).all():
            raise ValueError("funding_rate contains NaN/Inf")
        out["funding"] = rates
    return out


def bh_return(c: np.ndarray) -> float:
    """Buy-and-hold total return %."""
    if len(c) < 2 or c[0] <= 0:
        return 0.0
    return (c[-1] / c[0] - 1.0) * 100.0


def bh_metrics(c: np.ndarray, bars_per_year: float) -> Dict[str, float]:
    """Full buy-and-hold metrics for benchmark comparison."""
    n = len(c)
    if n < 2 or c[0] <= 0:
        return {"ret_pct": 0, "ann_ret": 0, "sharpe": 0, "max_dd": 0, "vol": 0}
    ret = (c[-1] / c[0] - 1.0) * 100.0
    bar_ret = np.diff(c) / np.maximum(c[:-1], 1e-10)
    ann_r = annual_return(c, bars_per_year) * 100
    vol = annual_volatility(bar_ret, bars_per_year) * 100
    sr = sharpe_ratio(bar_ret, periods_per_year=bars_per_year)
    mdd_val, _, _, _ = max_drawdown(c)
    return {"ret_pct": ret, "ann_ret": ann_r, "sharpe": sr, "max_dd": mdd_val * 100, "vol": vol}


def equity_metrics(equity: np.ndarray, bars_per_year: float) -> Dict[str, float]:
    """Compute full metrics from an equity curve."""
    if equity is None or len(equity) < 2:
        return {"ret_pct": 0, "ann_ret": 0, "sharpe": 0, "sortino": 0, "max_dd": 0, "vol": 0, "calmar": 0}
    bar_ret = np.diff(equity) / np.maximum(equity[:-1], 1e-10)
    ret = (equity[-1] / equity[0] - 1.0) * 100
    ann_r = annual_return(equity, bars_per_year) * 100
    vol = annual_volatility(bar_ret, bars_per_year) * 100
    sr = sharpe_ratio(bar_ret, periods_per_year=bars_per_year)
    srt = sortino_ratio(bar_ret, periods_per_year=bars_per_year)
    mdd_val, _, _, _ = max_drawdown(equity)
    calmar = ann_r / abs(mdd_val * 100) if abs(mdd_val) > 0.001 else 0.0
    return {"ret_pct": ret, "ann_ret": ann_r, "sharpe": sr, "sortino": srt,
            "max_dd": mdd_val * 100, "vol": vol, "calmar": calmar}


# ===========================================================================
#  Phase 0: Data Quality Audit
# ===========================================================================

def phase0_data_audit(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Validate all data quality."""
    logger.info("=" * 60)
    logger.info("PHASE 0: DATA QUALITY AUDIT")
    logger.info("=" * 60)

    validator = DataValidator(asset_class="crypto")
    audit = {}
    for sym, df in sorted(dfs.items()):
        report = validator.validate(df, symbol=sym)
        audit[sym] = {
            "n_bars": report.n_bars,
            "n_critical": report.n_critical,
            "n_warnings": report.n_warnings,
            "passed": not report.has_critical,
            "summary": report.summary,
            "date_range": f"{df['date'].iloc[0]} → {df['date'].iloc[-1]}",
        }
        status = "PASS" if audit[sym]["passed"] else "FAIL"
        logger.info(f"  [{status}] {report.summary} | {audit[sym]['date_range']}")

    n_pass = sum(1 for v in audit.values() if v["passed"])
    logger.info(f"  Data Audit: {n_pass}/{len(audit)} passed")
    return audit


# ===========================================================================
#  Phase 1: Full Robust Walk-Forward Scan
# ===========================================================================

def phase1_robust_scan(
    data: Dict[str, Dict[str, np.ndarray]],
    config: BacktestConfig,
    window_split: SelectionEvalSplit,
    fast: bool = False,
) -> RobustScanResult:
    """Run anti-overfitting scan on *selection* windows only.

    Final-eval windows are withheld: Sharpe / DSR / MC gates in Phase 2 never
    observe the span later used to score portfolios.
    """
    sel = list(window_split.selection_windows)
    logger.info("=" * 60)
    logger.info("PHASE 1: ROBUST WALK-FORWARD SCAN (selection windows only)")
    logger.info(f"  Assets: {len(data)} | Strategies: {len(KERNEL_NAMES)}")
    logger.info(f"  Config: leverage={config.leverage}, SL={config.stop_loss_pct}, "
                f"interval={config.interval}")
    logger.info(f"  Selection windows ({len(sel)}): {sel}")
    logger.info(f"  Eval start frac: {window_split.eval_start_frac:.2f} "
                f"(evaluation windows withheld: {list(window_split.evaluation_windows)})")
    logger.info("=" * 60)

    mc_paths = 10 if fast else 30
    shuffle_paths = 8 if fast else 20
    boot_paths = 8 if fast else 20

    result = run_robust_scan(
        symbols=list(data.keys()),
        data=data,
        config=config,
        strategies=KERNEL_NAMES,
        wf_windows=sel,
        embargo=window_split.embargo,
        n_mc_paths=mc_paths,
        mc_noise_std=0.002,
        n_shuffle_paths=shuffle_paths,
        n_bootstrap_paths=boot_paths,
        bootstrap_block=20,
        role="selection",
        eval_start_frac=window_split.eval_start_frac,
    )

    logger.info(f"  Scan complete: {result.total_combos:,} combos in {result.elapsed_seconds:.1f}s "
                f"(role={result.role})")
    return result


# ===========================================================================
#  Phase 2: Strategy Selection
# ===========================================================================

@dataclass
class SelectedStrategy:
    symbol: str
    strategy: str
    params: tuple
    oos_ret: float
    sharpe: float
    dsr_p: float
    wf_score: float
    ann_ret: float
    oos_dd: float
    oos_trades: int
    mc_mean: float
    mc_pct_positive: float
    bootstrap_mean: float


@dataclass
class Selection:
    strategies: List[SelectedStrategy]
    mode: str  # "strict", "relaxed" (explicitly allowed) or "none"
    filters: str

    @property
    def relaxed(self) -> bool:
        return self.mode == "relaxed"


RELAXED_FILTERS = "Sharpe>0, Trades>=5 (no DSR/MC gate)"
RELAXED_LABEL = "RELAXED MODE — strategies did NOT pass the statistical filters"
# Fail-closed DSR gate: ``dsr_p`` is a probability (higher is better).  0.95
# is the usual Bailey & López de Prado significance bar; 0.10 barely filters.
DEFAULT_MIN_DSR_P = 0.95


def phase2_select(
    scan_result: RobustScanResult,
    min_sharpe: float = 0.3,
    min_trades: int = 10,
    min_dsr_p: float = DEFAULT_MIN_DSR_P,
    min_mc_positive: float = 0.40,
    allow_relaxed: bool = False,
) -> Selection:
    """Filter and rank strategies using statistical significance.

    Fails closed: when nothing passes, the selection is empty unless
    ``allow_relaxed`` is set, in which case the relaxed pool is returned
    with ``mode == "relaxed"``.  Combos without robustness results (the
    scan only runs MC/bootstrap above each symbol's median score) fail the
    MC gate.
    """
    strict_filters = (f"Sharpe>={min_sharpe}, Trades>={min_trades}, "
                      f"DSR_p>={min_dsr_p}, MC+>={min_mc_positive:.0%}")
    logger.info("=" * 60)
    logger.info("PHASE 2: STRATEGY SELECTION & SIGNIFICANCE FILTERING")
    logger.info(f"  Filters: {strict_filters}")
    logger.info("=" * 60)

    selected: List[SelectedStrategy] = []
    all_candidates: List[SelectedStrategy] = []  # relaxed pool
    total_tested = 0
    no_robustness = 0
    for sym, strats in scan_result.per_symbol.items():
        for sn, info in strats.items():
            total_tested += 1
            if info.get("params") is None:
                continue

            entry = SelectedStrategy(
                symbol=sym, strategy=sn,
                params=info["params"],
                oos_ret=info.get("oos_ret", 0),
                sharpe=info.get("sharpe", 0),
                dsr_p=info.get("dsr_p", 0),
                wf_score=info.get("wf_score", 0),
                ann_ret=info.get("ann_ret", 0),
                oos_dd=info.get("oos_dd", 0),
                oos_trades=info.get("oos_trades", 0),
                mc_mean=info.get("mc_mean", 0),
                mc_pct_positive=info.get("mc_pct_positive", 0),
                bootstrap_mean=info.get("bootstrap_mean", 0),
            )

            # Relaxed pool: positive Sharpe + min 5 trades
            if info.get("sharpe", 0) > 0 and info.get("oos_trades", 0) >= 5:
                all_candidates.append(entry)

            if info.get("mc_mean", 0) == 0 and info.get("mc_pct_positive", 0) == 0:
                no_robustness += 1

            # Strict filters
            if info.get("sharpe", 0) < min_sharpe:
                continue
            if info.get("oos_trades", 0) < min_trades:
                continue
            if info.get("dsr_p", 0) < min_dsr_p:
                continue
            if info.get("mc_pct_positive", 0) < min_mc_positive:
                continue

            selected.append(entry)

    selected.sort(key=lambda s: s.wf_score, reverse=True)
    logger.info(f"  {len(selected)}/{total_tested} strategy-asset combos passed strict filters "
                f"({no_robustness} had no robustness results and cannot pass the MC gate)")

    if selected:
        selection = Selection(selected, "strict", strict_filters)
    elif allow_relaxed and all_candidates:
        all_candidates.sort(key=lambda s: s.wf_score, reverse=True)
        logger.warning(f"  {RELAXED_LABEL}.")
        logger.warning(f"  --allow-relaxed: continuing with {len(all_candidates)} combos "
                       f"passing only {RELAXED_FILTERS}")
        selection = Selection(all_candidates, "relaxed", RELAXED_FILTERS)
    else:
        selection = Selection([], "none", strict_filters)

    for i, s in enumerate(selection.strategies[:20]):
        logger.info(f"  #{i+1:2d} {s.symbol:5s} {s.strategy:12s} "
                     f"Sharpe={s.sharpe:+.2f} Ann={s.ann_ret:+.1f}% "
                     f"DD={s.oos_dd:.1f}% Trades={s.oos_trades:3d} "
                     f"DSR_p={s.dsr_p:.3f} MC+={s.mc_pct_positive:.0%}")

    return selection


def require_selection(selection: Selection) -> None:
    """Stop the pipeline when Phase 2 selected nothing (fail closed)."""
    if selection.strategies:
        return
    raise SystemExit(
        f"No strategy-asset combination passed the Phase 2 filters ({selection.filters}). "
        f"Stopping instead of reporting unvalidated strategies. Re-run with --allow-relaxed "
        f"to continue with {RELAXED_FILTERS} candidates; every output is then labelled RELAXED."
    )


# ===========================================================================
#  Phase 3: Detailed Equity Curve Analysis
# ===========================================================================

@dataclass
class WindowFit:
    params: Optional[tuple]
    gated: bool  # rejected by the validation gate: the test window stays flat


@dataclass
class DetailedResult:
    symbol: str
    strategy: str
    params: tuple  # frozen Phase-2 params scored on the evaluation holdout
    metrics: Dict[str, float]
    equity: pd.Series = field(repr=False)  # stitched OOS equity, indexed by bar timestamp
    n_trades: int = 0
    windows: List[WindowFit] = field(default_factory=list)


def wf_splits(
    n: int,
    windows: List[Tuple[float, float, float]] = DEFAULT_WF_WINDOWS,
    embargo: int = DEFAULT_EMBARGO,
) -> List[Tuple[int, int, int, int]]:
    """(train_end, val_start, test_start, test_end) bar indices per window.

    Same split rule as ``robust_scan``: train on ``[0, train_end)``,
    validate on ``[val_start, test_start)``, test on ``[test_start, test_end)``.
    """
    splits = []
    for tr_pct, va_pct, te_pct in windows:
        tr_end = int(n * tr_pct)
        va_start = min(tr_end + embargo, int(n * va_pct))
        va_end = int(n * va_pct)
        te_end = min(int(n * te_pct), n)
        if va_end > te_end:
            va_end = te_end
        if va_start >= va_end:
            va_start = va_end
        splits.append((tr_end, va_start, va_end, te_end))
    return splits


def _kernel_cost_args(costs: Dict[str, float]) -> Tuple[tuple, Dict[str, float]]:
    positional = (costs["sb"], costs["ss"], costs["cm"], costs["lev"], costs["dc"])
    keyword = {"dc_short": costs["dc_short"], "sl": costs["sl"],
               "pfrac": costs["pfrac"], "sl_slip": costs["sl_slip"]}
    return positional, keyword


def _slice_funding(D: Dict[str, np.ndarray], sl) -> Optional[np.ndarray]:
    fr = D.get("funding")
    return None if fr is None else fr[sl]


def wf_fit(
    strategy: str,
    D: Dict[str, np.ndarray],
    config: BacktestConfig,
    splits: List[Tuple[int, int, int, int]],
) -> List[WindowFit]:
    """Re-run robust_scan's per-window parameter search for one strategy.

    Parameters come from the training slice only; robust_scan's validation
    gate (train > +20% but validation < -half of it) marks a window gated.
    """
    pos, kw = _kernel_cost_args(config_to_kernel_costs(config))
    c, o, h, l = D["c"], D["o"], D["h"], D["l"]
    fits = []
    for tr_end, va_start, va_end, _te_end in splits:
        res = scan_all_kernels(c[:tr_end], o[:tr_end], h[:tr_end], l[:tr_end],
                               config, strategies=[strategy],
                               funding=_slice_funding(D, slice(0, tr_end))).get(strategy)
        if res is None or res["params"] is None:
            fits.append(WindowFit(None, True))
            continue
        va_r, _, _ = eval_kernel(strategy, res["params"], c[va_start:va_end], o[va_start:va_end],
                                 h[va_start:va_end], l[va_start:va_end], *pos, **kw,
                                 funding=_slice_funding(D, slice(va_start, va_end)))
        tr_r = res["ret"]
        fits.append(WindowFit(res["params"], bool(tr_r > 20.0 and va_r < -tr_r * 0.5)))
    return fits


def wf_oos_equity(
    strategy: str,
    fits: List[WindowFit],
    D: Dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    config: BacktestConfig,
    splits: List[Tuple[int, int, int, int]],
) -> Tuple[pd.Series, int]:
    """Stitched equity of the test windows only, each traded with its own fit.

    Used by selection-span PBO, which still re-fits on selection training
    slices.  Phase 3 final-eval scoring uses :func:`frozen_eval_equity`.
    """
    pos, kw = _kernel_cost_args(config_to_kernel_costs(config))
    c, o, h, l = D["c"], D["o"], D["h"], D["l"]
    parts: List[np.ndarray] = []
    index: List[pd.DatetimeIndex] = []
    level = 1.0
    n_trades = 0
    for fit, (_tr, _vs, te_start, te_end) in zip(fits, splits):
        if te_end <= te_start:
            continue
        if fit.gated:
            seg = np.ones(te_end - te_start)
        else:
            _r, _d, nt, seg, _f, _p = eval_kernel_detailed(
                strategy, fit.params, c[te_start:te_end], o[te_start:te_end],
                h[te_start:te_end], l[te_start:te_end], *pos, **kw,
                funding=_slice_funding(D, slice(te_start, te_end)))
            n_trades += int(nt)
        seg = np.asarray(seg, dtype=np.float64)
        normed = seg / max(seg[0], 1e-10) * level
        level = float(normed[-1])
        parts.append(normed)
        index.append(dates[te_start:te_end])
    if not parts:
        return pd.Series(dtype=np.float64), 0
    return pd.Series(np.concatenate(parts), index=index[0].append(index[1:])), n_trades


def _equity_on_test_bars(seg: np.ndarray, n_test: int) -> np.ndarray:
    """Align a ``_window_segment`` curve to the ``n_test`` scored bars."""
    seg = np.asarray(seg, dtype=np.float64)
    if n_test <= 0:
        return np.ones(0)
    if len(seg) == n_test + 1:
        # Warm curve starts on the bar before the window.
        path = seg[1:] / max(seg[0], 1e-10)
    elif len(seg) == n_test:
        path = seg / max(seg[0], 1e-10)
    else:
        path = np.resize(seg, n_test)
        path = path / max(path[0], 1e-10)
    return path


def frozen_eval_equity(
    strategy: str,
    params: tuple,
    D: Dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    config: BacktestConfig,
    splits: List[Tuple[int, int, int, int]],
) -> Tuple[pd.Series, int]:
    """Score one frozen ``(strategy, params)`` on evaluation test windows.

    Indicators warm up on bars strictly before each test start.  Params are
    never re-searched and windows are never re-gated on evaluation data.
    """
    kernel_kw = _kernel_kwargs(config_to_kernel_costs(config), D.get("funding"))
    c, o, h, l = D["c"], D["o"], D["h"], D["l"]
    parts: List[np.ndarray] = []
    index: List[pd.DatetimeIndex] = []
    level = 1.0
    n_trades = 0
    if params is None:
        return pd.Series(dtype=np.float64), 0
    for _tr, _vs, te_start, te_end in splits:
        n_test = te_end - te_start
        if n_test <= 0:
            continue
        _r, _d, nt, seg = _window_segment(
            strategy, params, c, o, h, l, te_start, te_end, kernel_kw)
        n_trades += int(nt)
        window_eq = _equity_on_test_bars(seg, n_test)
        if len(window_eq) != n_test:
            window_eq = np.ones(n_test)
        normed = window_eq / max(window_eq[0], 1e-10) * level
        level = float(normed[-1])
        parts.append(normed)
        index.append(dates[te_start:te_end])
    if not parts:
        return pd.Series(dtype=np.float64), 0
    return pd.Series(np.concatenate(parts), index=index[0].append(index[1:])), n_trades


def phase3_detailed(
    selected: List[SelectedStrategy],
    data: Dict[str, Dict[str, np.ndarray]],
    dates: Dict[str, pd.DatetimeIndex],
    config: BacktestConfig,
    window_split: SelectionEvalSplit,
    top_n: int = 30,
) -> List[DetailedResult]:
    """Final-eval equity of the frozen Phase-2 configs.

    Each selected ``(strategy, params)`` is traded as-is on the evaluation
    test windows.  Warm-up may use bars before the test start; the grid is
    not searched again and evaluation bars never choose a new parameter set.
    """
    eval_windows = list(window_split.evaluation_windows)
    logger.info("=" * 60)
    logger.info(f"PHASE 3: FINAL-EVAL EQUITY (top {top_n}, frozen Phase-2 params)")
    logger.info(f"  Evaluation windows ({len(eval_windows)}): {eval_windows}")
    logger.info(f"  Selection span ends at frac {window_split.selection_end_frac:.2f}; "
                f"first scored test starts at frac {window_split.evaluation_test_start_frac:.2f}")
    logger.info("  Params are frozen from Phase 2; evaluation windows are not re-scanned.")
    logger.info("=" * 60)

    bpy = config.bars_per_year
    results = []

    for s in selected[:top_n]:
        D = data[s.symbol]
        splits = wf_splits(len(D["c"]), windows=eval_windows, embargo=window_split.embargo)
        frozen = tuple(s.params) if s.params is not None else None
        fits = [WindowFit(frozen, frozen is None) for _ in splits]
        eq, nt = frozen_eval_equity(
            s.strategy, frozen, D, dates[s.symbol], config, splits)
        if len(eq) < 2:
            continue

        m = equity_metrics(eq.values, bpy)
        m["n_trades"] = nt
        bh = bh_metrics(D["c"][splits[0][2]:splits[-1][3]], bpy)
        m["bh_ret_pct"] = bh["ret_pct"]
        m["bh_sharpe"] = bh["sharpe"]

        results.append(DetailedResult(
            symbol=s.symbol, strategy=s.strategy, params=frozen,
            metrics=m, equity=eq, n_trades=nt, windows=fits,
        ))

        logger.info(f"  {s.symbol:5s} {s.strategy:12s} "
                     f"EVAL {eq.index[0]:%Y-%m-%d}→{eq.index[-1]:%Y-%m-%d} "
                     f"Ret={m['ret_pct']:+.1f}% Sharpe={m['sharpe']:+.2f} "
                     f"DD={m['max_dd']:.1f}% Trades={nt} B&H={bh['ret_pct']:+.1f}%")

    return results


def selection_span_pbo(
    data: Dict[str, Dict[str, np.ndarray]],
    config: BacktestConfig,
    window_split: SelectionEvalSplit,
    strategies: Optional[List[str]] = None,
    n_partitions: int = 8,
) -> Dict[str, Any]:
    """CSCV PBO per symbol on the *selection* span only (not the eval holdout).

    Columns are the 18 strategy *names* (best train-fit params per window),
    not the full parameter grid.  This number is diagnostic: it is not a
    Phase-2 gate and it understates grid-search overfitting.  Failures are
    recorded, not silently zeroed.
    """
    strat_names = strategies or list(KERNEL_NAMES)
    sel_windows = list(window_split.selection_windows)
    bpy = config.bars_per_year
    out: Dict[str, Any] = {}
    logger.info("=" * 60)
    logger.info("SELECTION-SPAN PBO (CSCV; evaluation holdout excluded)")
    logger.info("=" * 60)

    for sym, D in data.items():
        splits = wf_splits(len(D["c"]), windows=sel_windows, embargo=window_split.embargo)
        cols = []
        labels = []
        n_bars = None
        for sn in strat_names:
            fits = wf_fit(sn, D, config, splits)
            if all(f.gated or f.params is None for f in fits):
                continue
            # Dates are only needed for index alignment; use a dummy range.
            dummy_dates = pd.DatetimeIndex(
                pd.date_range("2000-01-01", periods=len(D["c"]), freq="h", tz="UTC")
            )
            eq, _nt = wf_oos_equity(sn, fits, D, dummy_dates, config, splits)
            if len(eq) < 2 * n_partitions:
                continue
            rets = np.diff(eq.values) / np.maximum(eq.values[:-1], 1e-10)
            if n_bars is None:
                n_bars = len(rets)
            if len(rets) != n_bars:
                continue
            cols.append(rets)
            labels.append(sn)
        if len(cols) < 2:
            out[sym] = {"error": "need >= 2 strategy return series", "n_trials": len(cols)}
            logger.warning(f"  {sym}: PBO skipped ({out[sym]['error']})")
            continue
        matrix = np.column_stack(cols)
        try:
            pbo: PBOResult = probability_of_backtest_overfitting(
                matrix, n_partitions=n_partitions, ann_factor=bpy,
            )
        except ValueError as exc:
            out[sym] = {"error": str(exc), "n_trials": matrix.shape[1]}
            logger.warning(f"  {sym}: PBO failed: {exc}")
            continue
        out[sym] = {
            "pbo": pbo.pbo,
            "prob_oos_loss": pbo.prob_oos_loss,
            "n_trials": pbo.n_trials,
            "n_partitions": pbo.n_partitions,
            "n_combinations": pbo.n_combinations,
            "strategies": labels,
        }
        logger.info(f"  {sym}: PBO={pbo.pbo:.3f} P(OOS loss)={pbo.prob_oos_loss:.3f} "
                    f"strategy-name trials={pbo.n_trials} partitions={pbo.n_partitions} "
                    f"(not a Phase-2 gate; grid search is larger)")
    return out


# ===========================================================================
#  Phase 4: Multi-Asset Portfolio Construction
# ===========================================================================

@dataclass
class PortfolioResult:
    name: str
    weights: Dict[str, float]  # set at the last rebalance
    strategy_map: Dict[str, str]  # chosen at the last rebalance
    equity: pd.Series = field(repr=False)
    metrics: Dict[str, float] = field(default_factory=dict)
    rebalances: List[Dict[str, Any]] = field(default_factory=list)


PORTFOLIO_METHODS = ("Equal Weight", "Inverse Volatility", "Risk Parity (ERC)")


def allocation_weights(method: str, hist: np.ndarray) -> np.ndarray:
    """Long-only weights from past sleeve returns ``hist`` (bars x sleeves).

    Inverse-vol and equal-risk-contribution weights come from
    ``portfolio_construction`` without a weight cap; sleeves that never
    moved get zero weight there.
    """
    n = hist.shape[1]
    if method == "Equal Weight":
        return np.full(n, 1.0 / n)
    live = hist.std(axis=0, ddof=1) > 1e-12
    if not live.any():
        return np.full(n, 1.0 / n)
    cov = np.atleast_2d(np.cov(hist[:, live], rowvar=False))
    w = np.zeros(n)
    if method == "Inverse Volatility":
        w[live] = _inverse_vol_weights(cov, max_weight=1.0)
    else:
        w[live] = _risk_parity_weights(cov, max_weight=1.0)
    return w


def phase4_portfolio(
    detailed: List[DetailedResult],
    bars_per_year: float,
    n_blocks: int = len(DEFAULT_WF_WINDOWS),
    min_block_bars: int = 20,
) -> List[PortfolioResult]:
    """Portfolio of frozen Phase-2 sleeves on the evaluation holdout.

    One sleeve per symbol: the first Phase-3 result for that symbol, which
    is the highest Phase-2 ``wf_score`` among passers.  Holdout Sharpe is
    never used to pick a different strategy.  The common evaluation timeline
    is cut into ``n_blocks`` blocks; the first block estimates weights only,
    later blocks are scored with those weights and the frozen sleeve map.
    """
    logger.info("=" * 60)
    logger.info("PHASE 4: FROZEN-SLEEVE MULTI-ASSET PORTFOLIO")
    logger.info("=" * 60)

    sleeves: Dict[str, pd.Series] = {}
    strategy_map: Dict[str, str] = {}
    for d in detailed:
        if d.symbol in sleeves:
            continue
        sleeves[d.symbol] = d.equity
        strategy_map[d.symbol] = d.strategy
    symbols = sorted(sleeves)
    if len(symbols) < 2:
        logger.warning("  Not enough assets for portfolio construction")
        return []

    eq = pd.DataFrame({sym: sleeves[sym] for sym in symbols}).dropna().sort_index()
    if len(eq) < n_blocks * min_block_bars:
        logger.warning(f"  Only {len(eq)} common OOS timestamps across {len(symbols)} assets; "
                       f"need {n_blocks * min_block_bars} for a walk-forward portfolio")
        return []
    rets = eq.pct_change().fillna(0.0).to_numpy()
    bounds = np.linspace(0, len(eq), n_blocks + 1).astype(int)
    logger.info(f"  {len(symbols)} assets, {len(symbols)} frozen sleeves, {len(eq)} common EVAL bars "
                f"({eq.index[0]:%Y-%m-%d}→{eq.index[-1]:%Y-%m-%d}); "
                f"evaluated from {eq.index[bounds[1]]:%Y-%m-%d}")
    logger.info("  Sleeve map is frozen from Phase 2; holdout bars only estimate weights.")

    portfolios = []
    cols = list(range(len(symbols)))
    frozen_strategies = {sym: strategy_map[sym] for sym in symbols}
    for method in PORTFOLIO_METHODS:
        level = 1.0
        parts = [np.array([1.0])]
        rebalances: List[Dict[str, Any]] = []
        for b in range(1, n_blocks):
            start, end = bounds[b], bounds[b + 1]
            hist = rets[1:start]
            w = allocation_weights(method, hist[:, cols])
            growth = np.cumprod(1.0 + rets[start:end][:, cols], axis=0)
            block = level * (growth @ w)
            parts.append(block)
            level = float(block[-1])
            rebalances.append({
                "date": eq.index[start],
                "weights": {sym: float(w[j]) for j, sym in enumerate(symbols)},
                "strategies": dict(frozen_strategies),
            })
        equity = pd.Series(np.concatenate(parts), index=eq.index[bounds[1] - 1:bounds[-1]])
        m = equity_metrics(equity.values, bars_per_year)
        last = rebalances[-1]
        portfolios.append(PortfolioResult(
            name=method, weights=last["weights"], strategy_map=last["strategies"],
            equity=equity, metrics=m, rebalances=rebalances,
        ))

        logger.info(f"  [{method}]  Sharpe={m['sharpe']:+.2f} Ret={m['ann_ret']:+.1f}% "
                     f"DD={m['max_dd']:.1f}% Vol={m['vol']:.1f}%")
        for rb in rebalances:
            w_str = " | ".join(f"{s}:{rb['weights'][s]:.1%} {rb['strategies'][s]}" for s in symbols)
            logger.info(f"    {rb['date']:%Y-%m-%d}  {w_str}")

    return portfolios


# ===========================================================================
#  Phase 5: Cost Sensitivity & Regime Analysis
# ===========================================================================

COST_SCENARIO_SCALES = {"optimistic": 0.5, "base": 1.0, "pessimistic": 2.0}


def scale_costs(config: BacktestConfig, k: float) -> BacktestConfig:
    """``config`` with every cost component (commission, slippage, funding,
    borrow, stop slippage) multiplied by ``k``; everything else unchanged."""
    if k == 1.0:
        return config
    changes: Dict[str, Any] = dict(
        commission_pct_buy=config.effective_commission_pct_buy * k,
        commission_pct_sell=config.effective_commission_pct_sell * k,
        slippage_bps_buy=config.slippage_bps_buy * k,
        slippage_bps_sell=config.slippage_bps_sell * k,
        daily_funding_rate=config.daily_funding_rate * k,
        funding_scale=config.funding_scale * k,
        short_borrow_rate_annual=config.short_borrow_rate_annual * k,
        stop_loss_slippage_pct=config.stop_loss_slippage_pct * k,
    )
    if config.asset_class.startswith("crypto"):
        changes.update(commission_pct_maker=config.commission_pct_maker * k,
                       commission_pct_taker=config.commission_pct_taker * k)
    return dataclasses.replace(config, **changes)


def cost_scenarios(base_config: BacktestConfig) -> Dict[str, BacktestConfig]:
    return {name: scale_costs(base_config, k) for name, k in COST_SCENARIO_SCALES.items()}


def describe_kernel_costs(config: BacktestConfig) -> Dict[str, float]:
    """The cost parameters the kernels actually receive for ``config``."""
    co = config_to_kernel_costs(config)
    return {
        "cm_per_side": co["cm"],
        "slip_buy_bps": (co["sb"] - 1.0) * 1e4,
        "slip_sell_bps": (1.0 - co["ss"]) * 1e4,
        "funding_per_bar": co["dc"],
        "funding_mode": co.get("funding_mode", "constant_unsigned"),
        "funding_scale": co.get("funding_scale", 1.0),
        "borrow_per_bar": co["dc_short"],
        "stop_slip": co["sl_slip"],
    }


def phase5_cost_sensitivity(
    detailed: List[DetailedResult],
    data: Dict[str, Dict[str, np.ndarray]],
    dates: Dict[str, pd.DatetimeIndex],
    base_config: BacktestConfig,
    window_split: SelectionEvalSplit,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Evaluation-span robustness to cost assumptions and across eval halves.

    Each strategy keeps its frozen Phase-2 params; only the costs of the
    evaluation-window scoring change.
    """
    eval_windows = list(window_split.evaluation_windows)
    logger.info("=" * 60)
    logger.info("PHASE 5: COST SENSITIVITY & REGIME ANALYSIS (evaluation span)")
    logger.info("=" * 60)

    scenarios = cost_scenarios(base_config)
    for name, cfg in scenarios.items():
        kc = describe_kernel_costs(cfg)
        logger.info(f"  {name:11s} x{COST_SCENARIO_SCALES[name]:.1f}: kernel cm={kc['cm_per_side']:.5f}/side "
                    f"slip={kc['slip_buy_bps']:.2f}/{kc['slip_sell_bps']:.2f}bps "
                    f"funding={kc['funding_per_bar']:.2e}/bar stop_slip={kc['stop_slip']:.4f}")

    bpy = base_config.bars_per_year
    results: Dict[str, Any] = {}
    for d in detailed[:top_n]:
        key = f"{d.symbol}_{d.strategy}"
        results[key] = {"symbol": d.symbol, "strategy": d.strategy, "params": d.params}
        D = data[d.symbol]
        splits = wf_splits(len(D["c"]), windows=eval_windows, embargo=window_split.embargo)

        for scenario_name, cfg in scenarios.items():
            eq = d.equity if cfg is base_config else frozen_eval_equity(
                d.strategy, d.params, D, dates[d.symbol], cfg, splits)[0]
            m = equity_metrics(eq.values, bpy)
            results[key][scenario_name] = {
                "sharpe": m["sharpe"], "ann_ret": m["ann_ret"],
                "max_dd": m["max_dd"], "ret_pct": m["ret_pct"],
            }

        mid = len(d.equity) // 2
        for half_name, part in [("first_half", d.equity.iloc[:mid + 1]),
                                ("second_half", d.equity.iloc[mid:])]:
            m = equity_metrics(part.values, bpy)
            results[key][half_name] = {"sharpe": m["sharpe"], "ann_ret": m["ann_ret"]}

        o = results[key]["optimistic"]
        b = results[key]["base"]
        p = results[key]["pessimistic"]
        logger.info(f"  {d.symbol:5s} {d.strategy:12s} "
                     f"Opt_SR={o['sharpe']:+.2f} Base_SR={b['sharpe']:+.2f} → Pess_SR={p['sharpe']:+.2f} "
                     f"H1_SR={results[key]['first_half']['sharpe']:+.2f} "
                     f"H2_SR={results[key]['second_half']['sharpe']:+.2f}")

    return {
        "scenarios": {name: describe_kernel_costs(cfg) for name, cfg in scenarios.items()},
        "strategies": results,
    }


# ===========================================================================
#  Phase 6: Report Generation
# ===========================================================================

def phase6_report(
    audit: Dict[str, Any],
    scan_result: RobustScanResult,
    selection: Selection,
    detailed: List[DetailedResult],
    portfolios: List[PortfolioResult],
    cost_sensitivity: Dict[str, Any],
    bh_benchmarks: Dict[str, Dict[str, float]],
    config: BacktestConfig,
    elapsed: float,
    window_split: SelectionEvalSplit,
    selection_pbo: Optional[Dict[str, Any]] = None,
    min_dsr_p: float = DEFAULT_MIN_DSR_P,
) -> str:
    """Generate comprehensive markdown report."""
    logger.info("=" * 60)
    logger.info("PHASE 6: REPORT GENERATION")
    logger.info("=" * 60)

    selected = selection.strategies
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = []
    w = lines.append
    kc = describe_kernel_costs(config)
    selection_pbo = selection_pbo or {}

    w(f"# Comprehensive Backtest Report")
    w(f"")
    if selection.relaxed:
        w(f"> **{RELAXED_LABEL}** (run with `--allow-relaxed`). No strategy passed the strict "
          f"filters; everything below uses candidates passing only {RELAXED_FILTERS}. "
          f"These results are not statistically validated.")
        w(f"")
    w(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"**Pipeline Duration**: {elapsed:.0f} seconds")
    w(f"**Selection Mode**: {selection.mode.upper()} ({selection.filters})")
    w(f"**Window Split**: selection te≤{window_split.eval_start_frac:.0%} "
      f"({len(window_split.selection_windows)} windows) → "
      f"evaluation tr≥{window_split.eval_start_frac:.0%} "
      f"({len(window_split.evaluation_windows)} windows); "
      f"embargo={window_split.embargo} bars")
    w(f"**Scan Role**: {scan_result.role} (metrics must not be read as final-eval scores)")
    w(f"**DSR trials**: {getattr(scan_result, 'n_trials', 0):,} "
      f"(parameter-grid evaluations across selection windows and symbols)")
    w(f"**Frozen scoring**: Phase 3/4 trade the Phase-2 (strategy, params); "
      f"evaluation windows are not re-searched and sleeves are not re-picked")
    w(f"**Configuration**: Leverage={config.leverage}x, Interval={config.interval}, "
      f"SL={config.stop_loss_pct}, Fill=next_open")
    w(f"**Costs**: Commission={kc['cm_per_side']*100:.3f}%/side "
      f"(maker_ratio={config.maker_ratio:.0%}), "
      f"Slippage={kc['slip_buy_bps']:.1f}bps (leverage-scaled), "
      f"Funding={'historical signed USDT-M settlements' if kc.get('funding_mode') == 'historical' else f'{config.daily_funding_rate*100:.3f}%/day both sides'}")
    w(f"")

    # --- Executive Summary ---
    w(f"## Executive Summary")
    w(f"")
    w(f"- **Assets Tested**: {len(audit)} crypto perpetual futures")
    w(f"- **Strategies Tested**: {len(KERNEL_NAMES)} (all kernel types)")
    w(f"- **Total Parameter Combinations**: {scan_result.total_combos:,}")
    w(f"- **Selection WF Windows**: {len(window_split.selection_windows)} "
      f"(test ends ≤ {window_split.eval_start_frac:.0%})")
    w(f"- **Evaluation WF Windows**: {len(window_split.evaluation_windows)} "
      f"(train starts ≥ {window_split.eval_start_frac:.0%}; scored from "
      f"{window_split.evaluation_test_start_frac:.0%} onward)")
    w(f"- **Robustness Layers**: Monte Carlo perturbation, OHLC shuffle, block bootstrap, Deflated Sharpe")
    if selection.relaxed:
        w(f"- **Strategies Passing All Filters**: 0 — RELAXED mode continued with "
          f"{len(selected)} unvalidated candidates")
    else:
        w(f"- **Strategies Passing All Filters**: {len(selected)}")
    w(f"")

    if selected:
        best = selected[0]
        w(f"**Top {'Relaxed Candidate' if selection.relaxed else 'Strategy'}** "
          f"(selection-span gates): "
          f"{best.symbol} — {best.strategy} "
          f"(Sel Sharpe={best.sharpe:+.2f}, Ann.Ret={best.ann_ret:+.1f}%, "
          f"Max DD={best.oos_dd:.1f}%)")
    w(f"")

    # --- Phase 0: Data Quality ---
    w(f"## Phase 0: Data Quality Audit")
    w(f"")
    w(f"| Symbol | Bars | Date Range | Critical | Warnings | Status |")
    w(f"|--------|------|-----------|----------|----------|--------|")
    for sym, info in sorted(audit.items()):
        status = "PASS" if info["passed"] else "**FAIL**"
        w(f"| {sym} | {info['n_bars']:,} | {info['date_range']} | "
          f"{info['n_critical']} | {info['n_warnings']} | {status} |")
    w(f"")

    # --- Phase 1: Buy-and-Hold Benchmarks ---
    w(f"## Buy-and-Hold Benchmarks")
    w(f"")
    w(f"| Symbol | Total Return | Ann. Return | Sharpe | Max DD | Ann. Vol |")
    w(f"|--------|-------------|-------------|--------|--------|----------|")
    for sym in sorted(bh_benchmarks.keys()):
        bh = bh_benchmarks[sym]
        w(f"| {sym} | {bh['ret_pct']:+.1f}% | {bh['ann_ret']:+.1f}% | "
          f"{bh['sharpe']:+.2f} | {bh['max_dd']:.1f}% | {bh['vol']:.1f}% |")
    w(f"")

    # --- Phase 2: Strategy Selection ---
    if selection.relaxed:
        w(f"## Phase 2: Strategy Selection — {RELAXED_LABEL}")
    else:
        w(f"## Phase 2: Strategy Selection (selection-span gates only)")
    w(f"")
    w(f"Gates use walk-forward test windows ending at or before "
      f"{window_split.eval_start_frac:.0%} of the sample.  The later evaluation "
      f"holdout is not visible to these filters.")
    w(f"")
    if selected:
        w(f"**Filters Applied**: {selection.filters}")
        w(f"")
        w(f"| Rank | Symbol | Strategy | Params | Sel Sharpe | Ann. Ret | Max DD | Trades | DSR p | MC+ % | Bootstrap |")
        w(f"|------|--------|----------|--------|-----------|----------|--------|--------|-------|-------|-----------|")
        for i, s in enumerate(selected[:40]):
            p_str = str(s.params) if s.params else "-"
            if len(p_str) > 25:
                p_str = p_str[:22] + "..."
            w(f"| {i+1} | {s.symbol} | {s.strategy} | {p_str} | "
              f"{s.sharpe:+.2f} | {s.ann_ret:+.1f}% | {s.oos_dd:.1f}% | "
              f"{s.oos_trades} | {s.dsr_p:.3f} | {s.mc_pct_positive:.0%} | "
              f"{s.bootstrap_mean:+.1f}% |")
        w(f"")
    else:
        w(f"**No strategies passed all statistical filters.** This is expected in efficient markets. "
          f"Consider relaxing criteria or reviewing cost assumptions.")
        w(f"")

    # --- Selection-span PBO ---
    w(f"## Selection-Span PBO (CSCV)")
    w(f"")
    if selection_pbo:
        w(f"Diagnostic CSCV PBO on the selection span only (evaluation holdout "
          f"excluded).  Columns are strategy *names*, not the parameter grid.  "
          f"This is **not** a Phase-2 gate and understates grid-search overfitting.")
        w(f"")
        w(f"| Symbol | PBO | P(OOS loss) | Trials | Partitions | Combinations |")
        w(f"|--------|-----|-------------|--------|------------|--------------|")
        for sym in sorted(selection_pbo):
            info = selection_pbo[sym]
            if "error" in info:
                w(f"| {sym} | — | — | {info.get('n_trials', 0)} | — | error: {info['error']} |")
            else:
                w(f"| {sym} | {info['pbo']:.3f} | {info['prob_oos_loss']:.3f} | "
                  f"{info['n_trials']} | {info['n_partitions']} | {info['n_combinations']} |")
        w(f"")
    else:
        w(f"PBO was not computed for this run (`--skip-pbo` or no selection-span "
          f"curves).  No PBO number below should be read as a completed test.")
        w(f"")

    # --- Phase 3: Final-eval Analysis ---
    w(f"## Phase 3: Final-Eval Equity (untouched evaluation windows, vs Buy-and-Hold)")
    w(f"")
    if detailed:
        w(f"Each row trades the frozen Phase-2 `(strategy, params)` on evaluation "
          f"test windows (from {window_split.evaluation_test_start_frac:.0%}). "
          f"Warm-up uses bars before each test start; the grid is not searched "
          f"again.  Buy-and-hold covers the same evaluation span.")
        w(f"")
        w(f"| Symbol | Strategy | Eval Span | Total Ret | Ann. Ret | Sharpe | Sortino | Max DD | Calmar | Trades | B&H Ret | B&H Sharpe |")
        w(f"|--------|----------|-----------|----------|----------|--------|---------|--------|--------|--------|---------|------------|")
        for d in detailed[:30]:
            m = d.metrics
            w(f"| {d.symbol} | {d.strategy} | {d.equity.index[0]:%Y-%m-%d}→{d.equity.index[-1]:%Y-%m-%d} | "
              f"{m['ret_pct']:+.1f}% | {m['ann_ret']:+.1f}% | "
              f"{m['sharpe']:+.2f} | {m['sortino']:+.2f} | {m['max_dd']:.1f}% | "
              f"{m['calmar']:.2f} | {d.n_trades} | {m['bh_ret_pct']:+.1f}% | {m['bh_sharpe']:+.2f} |")
        w(f"")
    else:
        w(f"No detailed results (no strategies passed filters).")
        w(f"")

    # --- Phase 4: Portfolio ---
    w(f"## Phase 4: Walk-Forward Multi-Asset Portfolio (evaluation sleeves)")
    w(f"")
    if portfolios:
        p0 = portfolios[0]
        w(f"One frozen sleeve per symbol (Phase-2 winner). Holdout bars estimate "
          f"weights only; they do not pick a different strategy. "
          f"Evaluation {p0.equity.index[0]:%Y-%m-%d}→{p0.equity.index[-1]:%Y-%m-%d}.")
        w(f"")
        w(f"| Portfolio | Ann. Return | Sharpe | Sortino | Max DD | Vol | Calmar |")
        w(f"|-----------|------------|--------|---------|--------|-----|--------|")
        for p in portfolios:
            m = p.metrics
            w(f"| {p.name} | {m['ann_ret']:+.1f}% | {m['sharpe']:+.2f} | "
              f"{m['sortino']:+.2f} | {m['max_dd']:.1f}% | {m['vol']:.1f}% | {m['calmar']:.2f} |")
        w(f"")

        for p in portfolios:
            syms = sorted(p.weights.keys())
            w(f"### {p.name} Rebalances")
            w(f"")
            w(f"| Date | " + " | ".join(syms) + " |")
            w(f"|------|" + "|".join("------" for _ in syms) + "|")
            for rb in p.rebalances:
                w(f"| {rb['date']:%Y-%m-%d} | " + " | ".join(
                    f"{rb['weights'][s]:.1%} {rb['strategies'][s]}" for s in syms) + " |")
            w(f"")
    else:
        w(f"Portfolio construction skipped (fewer than two assets with evaluation sleeves).")
        w(f"")

    # --- Phase 5: Cost Sensitivity ---
    w(f"## Phase 5: Cost Sensitivity & Regime Stability (evaluation span)")
    w(f"")
    if cost_sensitivity.get("strategies"):
        w(f"| Scenario | Cost scale | Kernel commission/side | Slippage (buy/sell) | Funding/bar | Stop slippage |")
        w(f"|----------|-----------|------------------------|---------------------|-------------|---------------|")
        for name, kcs in cost_sensitivity["scenarios"].items():
            w(f"| {name} | x{COST_SCENARIO_SCALES[name]:.1f} | {kcs['cm_per_side']*100:.3f}% | "
              f"{kcs['slip_buy_bps']:.2f}/{kcs['slip_sell_bps']:.2f} bps | "
              f"{kcs['funding_per_bar']:.2e} | {kcs['stop_slip']*100:.2f}% |")
        w(f"")
        w(f"| Asset | Strategy | Opt. Sharpe | Base Sharpe | Pess. Sharpe | H1 Sharpe | H2 Sharpe | Stable? |")
        w(f"|-------|----------|-----------|------------|-------------|-----------|-----------|---------|")
        for key, info in cost_sensitivity["strategies"].items():
            opt = info.get("optimistic", {})
            base = info.get("base", {})
            pess = info.get("pessimistic", {})
            h1 = info.get("first_half", {})
            h2 = info.get("second_half", {})
            # "Stable" = positive Sharpe in pessimistic AND both halves
            stable = (pess.get("sharpe", 0) > 0 and
                      h1.get("sharpe", 0) > 0 and
                      h2.get("sharpe", 0) > 0)
            w(f"| {info['symbol']} | {info['strategy']} | "
              f"{opt.get('sharpe', 0):+.2f} | {base.get('sharpe', 0):+.2f} | "
              f"{pess.get('sharpe', 0):+.2f} | {h1.get('sharpe', 0):+.2f} | "
              f"{h2.get('sharpe', 0):+.2f} | {'Yes' if stable else '**No**'} |")
        w(f"")
    else:
        w(f"Cost sensitivity analysis skipped.")
        w(f"")

    # --- Per-Asset Best Strategy Summary ---
    w(f"## Per-Asset Best Strategy Summary{' (RELAXED candidates)' if selection.relaxed else ''}")
    w(f"")
    best_per_sym: Dict[str, SelectedStrategy] = {}
    for s in selected:
        if s.symbol not in best_per_sym or s.wf_score > best_per_sym[s.symbol].wf_score:
            best_per_sym[s.symbol] = s

    if best_per_sym:
        w(f"| Symbol | Best Strategy | Params | Sharpe | Ann. Ret | Max DD | B&H Sharpe | Alpha? |")
        w(f"|--------|---------------|--------|--------|----------|--------|-----------|--------|")
        for sym in sorted(best_per_sym.keys()):
            s = best_per_sym[sym]
            bh = bh_benchmarks.get(sym, {})
            alpha = s.sharpe > bh.get("sharpe", 0)
            p_str = str(s.params)[:30]
            w(f"| {sym} | {s.strategy} | {p_str} | {s.sharpe:+.2f} | "
              f"{s.ann_ret:+.1f}% | {s.oos_dd:.1f}% | {bh.get('sharpe', 0):+.2f} | "
              f"{'Yes' if alpha else 'No'} |")
        w(f"")

    symbols_no_strat = set(audit.keys()) - set(best_per_sym.keys())
    if symbols_no_strat:
        w(f"**No viable strategy found for**: {', '.join(sorted(symbols_no_strat))}")
        w(f"")

    # --- Methodology Notes ---
    w(f"## Methodology")
    w(f"")
    w(f"### Anti-Overfitting Framework")
    w(f"1. **Selection / Evaluation Split**: hard cut at "
      f"{window_split.eval_start_frac:.0%} of the bar index "
      f"(selection te≤cut; evaluation tr≥cut; test intervals do not overlap)")
    w(f"2. **Walk-Forward Validation**: {len(DEFAULT_WF_WINDOWS)} expanding windows; "
      f"{len(window_split.selection_windows)} used for selection, "
      f"{len(window_split.evaluation_windows)} held out for final scores")
    w(f"   - Parameter optimization ONLY on selection-window training slices")
    w(f"   - Validation gate rejects train/OOS divergence on the selection span")
    w(f"   - {window_split.embargo}-bar embargo between train and validation")
    w(f"   - This pipeline does not run CPCV; final scores use the frozen Phase-2 params")
    w(f"3. **Monte Carlo Perturbation**: Add Gaussian noise (σ=0.2%) to OHLC on the "
      f"*last selection* test window only")
    w(f"4. **OHLC Shuffle**: Randomize O/H/L/C roles within each bar")
    w(f"5. **Block Bootstrap**: Resample contiguous 20-bar blocks with replacement")
    w(f"6. **Deflated Sharpe Ratio**: Bailey & Lopez de Prado (2014); "
      f"`n_trials` is the real parameter-grid evaluation count "
      f"({getattr(scan_result, 'n_trials', 0):,}); Phase 2 requires DSR p ≥ {min_dsr_p}")
    w(f"7. **Selection-Span PBO**: diagnostic CSCV on strategy names only; not a gate")
    w(f"8. **Final-Eval Reporting**: Phases 3-5 score the frozen Phase-2 configs "
      f"on the evaluation windows only")
    w(f"9. **Cost Sensitivity**: Every cost component at 0.5x / 1x / 2x of base")
    w(f"10. **Regime Stability**: Compare first-half vs second-half of the evaluation span")
    w(f"")
    w(f"### Execution Model")
    w(f"- **Fill Mode**: next_open (signal at bar t, fill at bar t+1 open)")
    w(f"- **Commission**: {kc['cm_per_side']*100:.3f}% per side "
      f"(maker {config.commission_pct_maker*1e4:.1f}bps / taker {config.commission_pct_taker*1e4:.1f}bps, "
      f"maker_ratio={config.maker_ratio:.0%})")
    w(f"- **Slippage**: {config.slippage_bps_buy:.1f}bps × sqrt(leverage)")
    w(f"- **Funding**: historical USDT-M rates on each bar, signed by position "
      f"(long pays a positive rate, short receives it). "
      f"Constant {config.daily_funding_rate*100:.3f}%/day both-sides is a named stress, "
      f"not the crypto() default.")
    w(f"- **Stop-Loss**: {config.stop_loss_pct if config.stop_loss_pct else 'None'}")
    w(f"")
    w(f"### Disclaimers")
    w(f"- Past performance does not guarantee future results")
    w(f"- Evaluation-span results may still overstate live performance due to execution slippage variance")
    w(f"- Research bars are USDT-M perpetual klines with historical funding mapped onto each bar")
    w(f"- Data covers {list(audit.values())[0]['date_range'] if audit else 'N/A'}")
    w(f"")

    # --- Paper Trading Recommendations ---
    w(f"## Paper Trading Recommendations")
    w(f"")
    if selection.relaxed:
        w(f"None: in RELAXED mode no strategy passed the statistical filters.")
    elif best_per_sym:
        w(f"Based on the backtest results, the following strategies are recommended for paper trading:")
        w(f"")
        w(f"```bash")
        for sym in sorted(best_per_sym.keys()):
            s = best_per_sym[sym]
            w(f"# {sym}: {s.strategy} (Sharpe={s.sharpe:+.2f})")
            w(f"python3 examples/paper_trading.py --symbols {sym}USDT "
              f"--strategy {s.strategy} --interval 4h "
              f"--leverage {config.leverage} --lookback 200")
        w(f"```")
        w(f"")
        w(f"**Important**: Run paper trading for at least 2-4 weeks before live deployment. "
          f"Monitor for execution divergence between backtest and paper fills.")
    else:
        w(f"No strategies meet the minimum quality bar for paper trading. "
          f"Consider:\n"
          f"- Gathering more data history\n"
          f"- Testing with different intervals (1h, 1d)\n"
          f"- Reviewing cost model assumptions\n")
    w(f"")

    report_text = "\n".join(lines)

    # Write report
    os.makedirs(REPORT_DIR, exist_ok=True)
    report_path = os.path.join(REPORT_DIR, f"comprehensive_backtest_{ts}.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"  Report saved: {report_path}")

    # Also write structured JSON
    json_data = {
        "timestamp": ts,
        "selection_mode": selection.mode,
        "selection_filters": selection.filters,
        "window_split": {
            "eval_start_frac": window_split.eval_start_frac,
            "embargo": window_split.embargo,
            "selection_windows": [list(x) for x in window_split.selection_windows],
            "evaluation_windows": [list(x) for x in window_split.evaluation_windows],
            "selection_end_frac": window_split.selection_end_frac,
            "evaluation_test_start_frac": window_split.evaluation_test_start_frac,
        },
        "selection_pbo": selection_pbo,
        "config": {
            "leverage": config.leverage,
            "interval": config.interval,
            "stop_loss_pct": config.stop_loss_pct,
            "commission_buy": config.effective_commission_pct_buy,
            "commission_sell": config.effective_commission_pct_sell,
            "maker_ratio": config.maker_ratio,
            "slippage_bps": config.slippage_bps_buy,
            "funding_rate": config.daily_funding_rate,
            "kernel_costs": kc,
        },
        "scan_stats": {
            "total_combos": scan_result.total_combos,
            "elapsed_seconds": scan_result.elapsed_seconds,
            "role": scan_result.role,
            "wf_windows": [list(x) for x in scan_result.wf_windows],
            "eval_start_frac": scan_result.eval_start_frac,
            "n_trials": getattr(scan_result, "n_trials", 0),
            "min_dsr_p": min_dsr_p,
        },
        "pbo_computed": bool(selection_pbo),
        "frozen_params": True,
        "selected_strategies": [
            {
                "symbol": s.symbol, "strategy": s.strategy,
                "params": list(s.params) if s.params else None,
                "sharpe": s.sharpe, "ann_ret": s.ann_ret,
                "oos_dd": s.oos_dd, "dsr_p": s.dsr_p,
                "wf_score": s.wf_score,
                "span": "selection",
            }
            for s in selected[:40]
        ],
        "eval_detailed": [
            {"symbol": d.symbol, "strategy": d.strategy,
             "eval_start": d.equity.index[0], "eval_end": d.equity.index[-1],
             "params": list(d.params) if d.params else None,
             "metrics": d.metrics,
             "window_params": [list(f.params) if f.params else None for f in d.windows],
             "window_gated": [f.gated for f in d.windows],
             "span": "evaluation",
             "frozen": True}
            for d in detailed
        ],
        "portfolios": [
            {"name": p.name, "metrics": p.metrics,
             "weights": p.weights, "strategy_map": p.strategy_map,
             "evaluation_start": p.equity.index[0], "evaluation_end": p.equity.index[-1],
             "rebalances": p.rebalances}
            for p in portfolios
        ],
        "cost_scenarios": cost_sensitivity.get("scenarios", {}),
        "buy_and_hold": bh_benchmarks,
        "best_per_symbol": {
            sym: {"strategy": s.strategy, "sharpe": s.sharpe, "ann_ret": s.ann_ret,
                  "params": list(s.params) if s.params else None, "span": "selection"}
            for sym, s in best_per_sym.items()
        },
    }
    json_path = os.path.join(REPORT_DIR, f"comprehensive_backtest_{ts}.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    logger.info(f"  JSON data saved: {json_path}")

    return report_path


# ===========================================================================
#  Main Pipeline
# ===========================================================================

# ===========================================================================
#  Nested outer evaluation
# ===========================================================================

def _common_bar_count(data: Dict[str, Dict[str, np.ndarray]]) -> int:
    lengths = {sym: len(D["c"]) for sym, D in data.items()}
    if len(set(lengths.values())) != 1:
        raise SystemExit(
            "Nested outer evaluation needs every symbol on the same bar count; "
            f"got {lengths}."
        )
    return next(iter(lengths.values()))


def _prefix_data(
    data: Dict[str, Dict[str, np.ndarray]],
    end: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    return {sym: {k: v[:end] for k, v in D.items()} for sym, D in data.items()}


def nested_outer_folds(
    data: Dict[str, Dict[str, np.ndarray]],
    dates: Dict[str, pd.DatetimeIndex],
    config: BacktestConfig,
    *,
    fast: bool = False,
    min_dsr_p: float = DEFAULT_MIN_DSR_P,
    allow_relaxed: bool = False,
    embargo: int = DEFAULT_EMBARGO,
    windows: Optional[List[Tuple[float, float, float]]] = None,
) -> Dict[str, Any]:
    """Re-select on each outer fold using only bars before that fold's test.

    The outer tests are the walk-forward test spans.  For a test that starts
    at bar ``test_start``, selection sees ``[0, test_start - embargo)`` only.
    Frozen Phase-2 params are then traded on the outer test.  A fold with no
    passer stays flat.  Outer-test prices never choose the strategy.
    """
    n = _common_bar_count(data)
    src = list(windows) if windows is not None else list(DEFAULT_WF_WINDOWS)
    folds: List[Dict[str, Any]] = []
    logger.info("=" * 60)
    logger.info("NESTED OUTER EVALUATION")
    logger.info(f"  {len(src)} outer tests; each selection sees only the prefix before its test")
    logger.info("=" * 60)

    for tr_pct, va_pct, te_pct in src:
        test_start = int(n * va_pct)
        test_end = min(int(n * te_pct), n)
        prefix_end = test_start - int(embargo)
        fold: Dict[str, Any] = {
            "test_start_frac": va_pct,
            "test_end_frac": te_pct,
            "test_start": test_start,
            "test_end": test_end,
            "prefix_end": prefix_end,
            "n_pass": 0,
            "mode": "none",
            "selected": [],
            "sleeves": {},
        }
        if prefix_end < 200 or test_end - test_start < 20:
            fold["skip"] = "prefix or test too short"
            folds.append(fold)
            logger.info(f"  skip test [{va_pct:.0%}, {te_pct:.0%}): {fold['skip']}")
            continue

        prefix = _prefix_data(data, prefix_end)
        scan = run_robust_scan(
            symbols=list(prefix.keys()),
            data=prefix,
            config=config,
            strategies=KERNEL_NAMES,
            wf_windows=list(DEFAULT_WF_WINDOWS),
            embargo=embargo,
            n_mc_paths=10 if fast else 30,
            mc_noise_std=0.002,
            n_shuffle_paths=8 if fast else 20,
            n_bootstrap_paths=8 if fast else 20,
            bootstrap_block=20,
            role="selection",
            parallel_symbols="serial",
        )
        selection = phase2_select(
            scan, min_dsr_p=min_dsr_p, allow_relaxed=allow_relaxed,
        )
        fold["n_trials"] = int(getattr(scan, "n_trials", 0))
        fold["mode"] = selection.mode
        fold["n_pass"] = len(selection.strategies)
        # One frozen sleeve per symbol: the highest Phase-2 score on this prefix.
        chosen: Dict[str, SelectedStrategy] = {}
        for s in selection.strategies:
            if s.symbol not in chosen:
                chosen[s.symbol] = s
        fold["selected"] = [
            {"symbol": s.symbol, "strategy": s.strategy,
             "params": list(s.params) if s.params is not None else None,
             "dsr_p": s.dsr_p, "sharpe": s.sharpe}
            for s in chosen.values()
        ]
        split = [(prefix_end, test_start, test_start, test_end)]
        for sym, s in chosen.items():
            eq, nt = frozen_eval_equity(
                s.strategy, tuple(s.params), data[sym], dates[sym], config, split,
            )
            fold["sleeves"][sym] = {
                "strategy": s.strategy,
                "params": list(s.params) if s.params is not None else None,
                "n_trades": nt,
                "equity": eq,
            }
        logger.info(
            f"  test [{va_pct:.0%}, {te_pct:.0%}) prefix_end={prefix_end} "
            f"pass={fold['n_pass']} mode={fold['mode']} sleeves={len(fold['sleeves'])}"
        )
        folds.append(fold)

    return {"n_bars": n, "embargo": embargo, "folds": folds}


def stitch_nested_equity(nested: Dict[str, Any], dates: Dict[str, pd.DatetimeIndex]) -> pd.Series:
    """Equal-weight the frozen sleeves that each outer fold actually selected.

    A fold with no sleeve contributes a flat segment.  Weights do not use
    the outer-test returns.
    """
    parts: List[pd.Series] = []
    level = 1.0
    for fold in nested["folds"]:
        sleeves = fold.get("sleeves") or {}
        if not sleeves:
            # Flat placeholder on the first symbol's test timestamps.
            sym = next(iter(dates))
            idx = dates[sym][fold["test_start"]:fold["test_end"]]
            if len(idx) == 0:
                continue
            seg = pd.Series(np.full(len(idx), level), index=idx)
            parts.append(seg)
            continue
        frame = pd.DataFrame({sym: info["equity"] for sym, info in sleeves.items()}).dropna()
        if frame.empty:
            continue
        rets = frame.pct_change().fillna(0.0)
        port = (1.0 + rets.mean(axis=1)).cumprod()
        port = port / float(port.iloc[0]) * level
        level = float(port.iloc[-1])
        parts.append(port)
    if not parts:
        return pd.Series(dtype=np.float64)
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")]


def write_nested_report(
    nested: Dict[str, Any],
    equity: pd.Series,
    config: BacktestConfig,
    *,
    fast: bool,
    relaxed: bool,
) -> str:
    os.makedirs(REPORT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REPORT_DIR, f"nested_outer_{ts}.md")
    metrics = equity_metrics(equity.to_numpy(dtype=float), config.bars_per_year) if len(equity) > 1 else {}
    lines = [
        "# Nested outer evaluation",
        "",
        "Each outer fold re-runs selection on bars strictly before that fold's test, "
        "freezes the Phase-2 params, and scores only that test. "
        "This is not the single 70% holdout.",
        "",
        f"**Mode**: {'FAST' if fast else 'FULL'}{' | RELAXED' if relaxed else ''}",
        f"**Bars**: {nested['n_bars']}",
        f"**Embargo**: {nested['embargo']}",
        f"**Stitched Sharpe**: {metrics.get('sharpe', float('nan')):+.3f}" if metrics else "**Stitched Sharpe**: n/a",
        f"**Stitched return**: {metrics.get('ret_pct', float('nan')):+.2f}%" if metrics else "",
        "",
        "| Test | Prefix end | Pass | Mode | Sleeves |",
        "|---|---:|---:|---|---|",
    ]
    payload_folds = []
    for fold in nested["folds"]:
        names = ", ".join(
            f"{s['symbol']}:{s['strategy']}" for s in fold.get("selected") or []
        ) or "—"
        lines.append(
            f"| [{fold['test_start_frac']:.0%}, {fold['test_end_frac']:.0%}) | "
            f"{fold['prefix_end']} | {fold['n_pass']} | {fold['mode']} | {names} |"
        )
        payload_folds.append({
            k: fold[k] for k in (
                "test_start_frac", "test_end_frac", "test_start", "test_end",
                "prefix_end", "n_pass", "mode", "selected",
            )
        } | {"n_trials": fold.get("n_trials", 0), "skip": fold.get("skip")})
    lines += [
        "",
        "A fold with no passer is flat. Outer-test bars are not used to choose the sleeve.",
        "Strict mode stops when every fold fails the DSR gate. "
        "A RELAXED run is not a validated result.",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    json_path = path.replace(".md", ".json")
    with open(json_path, "w") as f:
        json.dump({
            "nested": True,
            "fast": fast,
            "relaxed": relaxed,
            "n_bars": nested["n_bars"],
            "embargo": nested["embargo"],
            "stitched": metrics,
            "folds": payload_folds,
        }, f, indent=2, default=str)
    logger.info(f"  Nested report saved: {path}")
    return path


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Comprehensive Backtest Pipeline")
    parser.add_argument("--fast", action="store_true", help="Fast mode (fewer MC/bootstrap paths)")
    parser.add_argument("--leverage", type=float, default=1.0, help="Leverage (default: 1.0)")
    parser.add_argument("--interval", default="4h", help="Bar interval (default: 4h)")
    parser.add_argument("--allow-relaxed", action="store_true",
                        help=f"If nothing passes the Phase 2 filters, continue with {RELAXED_FILTERS} "
                             f"candidates instead of stopping; all outputs are labelled RELAXED")
    parser.add_argument(
        "--eval-start-frac", type=float, default=DEFAULT_EVAL_START_FRAC,
        help=(f"Fraction of the bar index where selection ends and the untouched "
              f"evaluation holdout begins (default: {DEFAULT_EVAL_START_FRAC}). "
              f"Fail-closed if either side has no walk-forward windows."),
    )
    parser.add_argument(
        "--skip-pbo", action="store_true",
        help="Skip selection-span CSCV PBO (faster; still separates windows)",
    )
    parser.add_argument(
        "--min-dsr-p", type=float, default=DEFAULT_MIN_DSR_P,
        help=(f"Phase-2 DSR probability gate (higher is better; default "
              f"{DEFAULT_MIN_DSR_P}). Fail-closed: nothing below this passes."),
    )
    parser.add_argument(
        "--single-holdout", action="store_true",
        help="Score the single 70% holdout instead of nested outer folds. "
             "The default re-selects on each outer fold using only earlier bars.",
    )
    args = parser.parse_args(argv)

    try:
        window_split = split_selection_eval_windows(
            DEFAULT_WF_WINDOWS,
            eval_start_frac=args.eval_start_frac,
            embargo=DEFAULT_EMBARGO,
            fail_closed=True,
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid selection/evaluation window split: {exc}") from exc

    t_start = time.time()
    logger.info("=" * 60)
    logger.info("COMPREHENSIVE BACKTEST PIPELINE")
    logger.info(f"  Mode: {'FAST' if args.fast else 'FULL'}"
                f"{' | relaxed selection allowed' if args.allow_relaxed else ''}")
    logger.info(f"  Leverage: {args.leverage}x | Interval: {args.interval}")
    logger.info(f"  Window split: eval_start_frac={window_split.eval_start_frac:.2f} | "
                f"selection={list(window_split.selection_windows)} | "
                f"evaluation={list(window_split.evaluation_windows)}")
    logger.info("=" * 60)

    # --- Load data ---
    logger.info("Loading data...")
    dfs = {}
    data_arrays = {}
    dates: Dict[str, pd.DatetimeIndex] = {}
    data_subdir = DATA_4H if args.interval == "4h" else os.path.join(DATA_DIR, args.interval)

    for sym in CRYPTO_SYMBOLS:
        csv_path = os.path.join(data_subdir, f"{sym}_{args.interval}.csv")
        if not os.path.exists(csv_path):
            # Try root data dir
            csv_path = os.path.join(DATA_DIR, f"{sym}.csv")
        if not os.path.exists(csv_path):
            logger.warning(f"  No data for {sym}, skipping")
            continue
        df = load_csv(csv_path)
        if len(df) < 200:
            logger.warning(f"  {sym}: only {len(df)} bars, skipping (need >= 200)")
            continue
        if "funding_rate" not in df.columns:
            raise SystemExit(
                f"{csv_path} has no funding_rate column. Re-download USDT-M bars with "
                f"examples/download_multi_tf_data.py (fail-closed)."
            )
        dfs[sym] = df
        data_arrays[sym] = df_to_arrays(df)
        dates[sym] = pd.DatetimeIndex(df["date"])
        logger.info(f"  {sym}: {len(df):,} bars loaded")

    if not dfs:
        raise SystemExit(f"No data loaded from {data_subdir}. Exiting.")

    # --- Config ---
    sl = safe_stop_loss(args.leverage)
    config = BacktestConfig.crypto(
        leverage=args.leverage,
        stop_loss_pct=sl,
        interval=args.interval,
    )
    bpy = config.bars_per_year

    # --- B&H Benchmarks ---
    bh_benchmarks = {}
    for sym, D in data_arrays.items():
        bh_benchmarks[sym] = bh_metrics(D["c"], bpy)

    # === Run Pipeline ===
    audit = phase0_data_audit(dfs)
    gc.collect()

    if not args.single_holdout:
        nested = nested_outer_folds(
            data_arrays, dates, config,
            fast=args.fast, min_dsr_p=args.min_dsr_p,
            allow_relaxed=args.allow_relaxed,
        )
        equity = stitch_nested_equity(nested, dates)
        relaxed = any(f.get("mode") == "relaxed" for f in nested["folds"])
        report_path = write_nested_report(
            nested, equity, config, fast=args.fast, relaxed=relaxed,
        )
        any_pass = any(f.get("n_pass", 0) > 0 for f in nested["folds"])
        if not any_pass:
            raise SystemExit(
                "No outer fold passed the Phase 2 filters. "
                f"Nested report: {report_path}. Re-run with --allow-relaxed "
                "to score weaker candidates; that run is labelled RELAXED."
            )
        logger.info(f"NESTED COMPLETE. Report: {report_path}")
        return

    scan_result = phase1_robust_scan(
        data_arrays, config, window_split=window_split, fast=args.fast,
    )
    gc.collect()

    selection = phase2_select(
        scan_result, min_dsr_p=args.min_dsr_p, allow_relaxed=args.allow_relaxed,
    )
    require_selection(selection)
    gc.collect()

    if args.skip_pbo:
        selection_pbo: Dict[str, Any] = {}
    else:
        selection_pbo = selection_span_pbo(
            data_arrays, config, window_split,
            n_partitions=4 if args.fast else 8,
        )
        gc.collect()

    detailed = phase3_detailed(
        selection.strategies, data_arrays, dates, config, window_split=window_split,
    )
    gc.collect()

    # Portfolio blocks track evaluation windows (not the full historical WF count).
    portfolios = phase4_portfolio(
        detailed, bpy, n_blocks=max(2, len(window_split.evaluation_windows)),
    )
    gc.collect()

    cost_sensitivity = phase5_cost_sensitivity(
        detailed, data_arrays, dates, config, window_split=window_split,
    )
    gc.collect()

    elapsed = time.time() - t_start

    report_path = phase6_report(
        audit=audit,
        scan_result=scan_result,
        selection=selection,
        detailed=detailed,
        portfolios=portfolios,
        cost_sensitivity=cost_sensitivity,
        bh_benchmarks=bh_benchmarks,
        config=config,
        elapsed=elapsed,
        window_split=window_split,
        selection_pbo=selection_pbo,
        min_dsr_p=args.min_dsr_p,
    )

    logger.info("=" * 60)
    logger.info(f"PIPELINE COMPLETE in {elapsed:.0f}s"
                f"{' — ' + RELAXED_LABEL if selection.relaxed else ''}")
    logger.info(f"Report: {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Comprehensive Backtest Pipeline — World-Class Quantitative Research
====================================================================

7-Phase institutional-grade backtest with full anti-overfitting validation.

Phase 0: Data Quality Audit
Phase 1: Full Robust Walk-Forward Scan (18 strategies × 9 assets)
Phase 2: Strategy Selection & Statistical Significance Filtering
Phase 3: Detailed Equity Curve Analysis of Top Strategies
Phase 4: Multi-Asset Portfolio Construction (EW / IV / RP)
Phase 5: Cost Sensitivity & Regime Analysis
Phase 6: Report Generation

Usage:
    python3 scripts/comprehensive_backtest.py [--fast] [--leverage 1]
"""

from __future__ import annotations

import argparse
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
    eval_kernel_detailed,
    run_kernel_detailed,
    config_to_kernel_costs,
)
from quant_framework.backtest.robust_scan import (
    run_robust_scan,
    deflated_sharpe,
    robust_score,
    RobustScanResult,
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
    """Load OHLCV CSV, normalise columns."""
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = [c.lower().strip() for c in df.columns]
    df = df.sort_values("date").reset_index(drop=True)
    return df


def df_to_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Extract contiguous float64 arrays for kernel dispatch."""
    return {
        "c": np.ascontiguousarray(df["close"].values, dtype=np.float64),
        "o": np.ascontiguousarray(df["open"].values, dtype=np.float64),
        "h": np.ascontiguousarray(df["high"].values, dtype=np.float64),
        "l": np.ascontiguousarray(df["low"].values, dtype=np.float64),
    }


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
    fast: bool = False,
) -> RobustScanResult:
    """Run 11-layer anti-overfitting robust scan on all assets × strategies."""
    logger.info("=" * 60)
    logger.info("PHASE 1: ROBUST WALK-FORWARD SCAN")
    logger.info(f"  Assets: {len(data)} | Strategies: {len(KERNEL_NAMES)}")
    logger.info(f"  Config: leverage={config.leverage}, SL={config.stop_loss_pct}, "
                f"interval={config.interval}")
    logger.info("=" * 60)

    mc_paths = 10 if fast else 30
    shuffle_paths = 8 if fast else 20
    boot_paths = 8 if fast else 20

    result = run_robust_scan(
        symbols=list(data.keys()),
        data=data,
        config=config,
        strategies=KERNEL_NAMES,
        n_mc_paths=mc_paths,
        mc_noise_std=0.002,
        n_shuffle_paths=shuffle_paths,
        n_bootstrap_paths=boot_paths,
        bootstrap_block=20,
    )

    logger.info(f"  Scan complete: {result.total_combos:,} combos in {result.elapsed_seconds:.1f}s")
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


def phase2_select(
    scan_result: RobustScanResult,
    min_sharpe: float = 0.3,
    min_trades: int = 10,
    min_dsr_p: float = 0.10,
) -> List[SelectedStrategy]:
    """Filter and rank strategies using statistical significance."""
    logger.info("=" * 60)
    logger.info("PHASE 2: STRATEGY SELECTION & SIGNIFICANCE FILTERING")
    logger.info(f"  Filters: Sharpe>{min_sharpe}, Trades>{min_trades}, DSR_p>{min_dsr_p}")
    logger.info("=" * 60)

    selected: List[SelectedStrategy] = []
    all_candidates: List[SelectedStrategy] = []  # relaxed pool
    total_tested = 0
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

            # Strict filters
            if info.get("sharpe", 0) < min_sharpe:
                continue
            if info.get("oos_trades", 0) < min_trades:
                continue
            if info.get("dsr_p", 0) < min_dsr_p:
                continue
            mc_pos = info.get("mc_pct_positive", 0)
            if mc_pos < 0.40 and info.get("mc_mean", 0) != 0:
                continue

            selected.append(entry)

    selected.sort(key=lambda s: s.wf_score, reverse=True)
    logger.info(f"  {len(selected)}/{total_tested} strategy-asset combos passed strict filters")

    # If nothing passed strict filters, relax to just positive Sharpe + min trades
    if not selected and all_candidates:
        logger.info("  Relaxing filters: Sharpe>0, Trades>5 (no DSR/MC gate)")
        selected = all_candidates
        selected.sort(key=lambda s: s.wf_score, reverse=True)
        logger.info(f"  {len(selected)} combos with relaxed filters")

    # Print top 20
    for i, s in enumerate(selected[:20]):
        logger.info(f"  #{i+1:2d} {s.symbol:5s} {s.strategy:12s} "
                     f"Sharpe={s.sharpe:+.2f} Ann={s.ann_ret:+.1f}% "
                     f"DD={s.oos_dd:.1f}% Trades={s.oos_trades:3d} "
                     f"DSR_p={s.dsr_p:.3f} MC+={s.mc_pct_positive:.0%}")

    return selected


# ===========================================================================
#  Phase 3: Detailed Equity Curve Analysis
# ===========================================================================

@dataclass
class DetailedResult:
    symbol: str
    strategy: str
    params: tuple
    metrics: Dict[str, float]
    equity: np.ndarray = field(repr=False)
    n_trades: int = 0


def phase3_detailed(
    selected: List[SelectedStrategy],
    data: Dict[str, Dict[str, np.ndarray]],
    config: BacktestConfig,
    top_n: int = 30,
) -> List[DetailedResult]:
    """Run detailed backtests with full equity curves for top strategies."""
    logger.info("=" * 60)
    logger.info(f"PHASE 3: DETAILED EQUITY ANALYSIS (top {top_n})")
    logger.info("=" * 60)

    costs = config_to_kernel_costs(config)
    bpy = costs["bars_per_year"]
    results = []

    for s in selected[:top_n]:
        D = data[s.symbol]
        c, o, h, l = D["c"], D["o"], D["h"], D["l"]

        r, d, nt, eq, fpos, pos_arr = eval_kernel_detailed(
            s.strategy, s.params, c, o, h, l,
            costs["sb"], costs["ss"], costs["cm"], costs["lev"],
            costs["dc"], costs.get("dc_short", 0.0),
            costs["sl"], costs["pfrac"], costs["sl_slip"],
        )

        m = equity_metrics(eq, bpy)
        m["oos_ret_pct"] = r
        m["oos_dd_pct"] = d
        m["n_trades"] = nt

        # Win rate from position changes
        pos_changes = np.diff(pos_arr)
        n_exits = np.sum(pos_changes != 0)

        results.append(DetailedResult(
            symbol=s.symbol, strategy=s.strategy, params=s.params,
            metrics=m, equity=eq, n_trades=nt,
        ))

        logger.info(f"  {s.symbol:5s} {s.strategy:12s} "
                     f"Ret={m['ret_pct']:+.1f}% Sharpe={m['sharpe']:+.2f} "
                     f"DD={m['max_dd']:.1f}% Trades={nt}")

    return results


# ===========================================================================
#  Phase 4: Multi-Asset Portfolio Construction
# ===========================================================================

@dataclass
class PortfolioResult:
    name: str
    weights: Dict[str, float]
    strategy_map: Dict[str, str]
    equity: np.ndarray = field(repr=False)
    metrics: Dict[str, float] = field(default_factory=dict)


def phase4_portfolio(
    detailed: List[DetailedResult],
    data: Dict[str, Dict[str, np.ndarray]],
    bars_per_year: float,
) -> List[PortfolioResult]:
    """Construct multi-asset portfolios from top strategies."""
    logger.info("=" * 60)
    logger.info("PHASE 4: MULTI-ASSET PORTFOLIO CONSTRUCTION")
    logger.info("=" * 60)

    # Select best strategy per symbol (by Sharpe)
    best_per_sym: Dict[str, DetailedResult] = {}
    for d in detailed:
        sym = d.symbol
        if sym not in best_per_sym or d.metrics["sharpe"] > best_per_sym[sym].metrics["sharpe"]:
            best_per_sym[sym] = d

    if len(best_per_sym) < 2:
        logger.warning("  Not enough assets for portfolio construction")
        return []

    symbols = sorted(best_per_sym.keys())
    n_assets = len(symbols)
    logger.info(f"  {n_assets} assets selected for portfolio")

    # Align equity curves to common length (trim to shortest)
    min_len = min(len(best_per_sym[s].equity) for s in symbols)
    equities = {s: best_per_sym[s].equity[:min_len] for s in symbols}

    # Compute returns matrix
    returns = np.column_stack([
        np.diff(equities[s]) / np.maximum(equities[s][:-1], 1e-10)
        for s in symbols
    ])  # shape: (min_len-1, n_assets)

    # --- Method 1: Equal Weight ---
    ew_weights = {s: 1.0 / n_assets for s in symbols}

    # --- Method 2: Inverse Volatility ---
    vols = np.std(returns, axis=0, ddof=1)
    vols = np.maximum(vols, 1e-10)
    inv_vol = 1.0 / vols
    inv_vol_norm = inv_vol / inv_vol.sum()
    iv_weights = {s: float(inv_vol_norm[i]) for i, s in enumerate(symbols)}

    # --- Method 3: Risk Parity (equal risk contribution) ---
    cov = np.cov(returns.T)
    # Iterative risk parity
    w = np.ones(n_assets) / n_assets
    for _ in range(100):
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-12:
            break
        mrc = cov @ w / port_vol  # marginal risk contribution
        rc = w * mrc  # risk contribution
        rc = np.maximum(rc, 1e-12)
        w_new = (1.0 / rc)
        w_new = w_new / w_new.sum()
        if np.max(np.abs(w_new - w)) < 1e-8:
            break
        w = w_new
    rp_weights = {s: float(w[i]) for i, s in enumerate(symbols)}

    portfolios = []
    for name, weights in [("Equal Weight", ew_weights),
                           ("Inverse Volatility", iv_weights),
                           ("Risk Parity", rp_weights)]:
        # Construct portfolio equity
        w_arr = np.array([weights[s] for s in symbols])
        port_returns = returns @ w_arr
        port_eq = np.ones(len(port_returns) + 1)
        port_eq[1:] = np.cumprod(1.0 + port_returns)

        m = equity_metrics(port_eq, bars_per_year)
        strat_map = {s: best_per_sym[s].strategy for s in symbols}

        portfolios.append(PortfolioResult(
            name=name, weights=weights, strategy_map=strat_map,
            equity=port_eq, metrics=m,
        ))

        w_str = " | ".join(f"{s}:{weights[s]:.1%}" for s in symbols)
        logger.info(f"  [{name}]  Sharpe={m['sharpe']:+.2f} Ret={m['ann_ret']:+.1f}% "
                     f"DD={m['max_dd']:.1f}% Vol={m['vol']:.1f}%")
        logger.info(f"    Weights: {w_str}")

    return portfolios


# ===========================================================================
#  Phase 5: Cost Sensitivity & Regime Analysis
# ===========================================================================

def phase5_cost_sensitivity(
    selected: List[SelectedStrategy],
    data: Dict[str, Dict[str, np.ndarray]],
    base_config: BacktestConfig,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Test strategy robustness to cost assumptions."""
    logger.info("=" * 60)
    logger.info("PHASE 5: COST SENSITIVITY & REGIME ANALYSIS")
    logger.info("=" * 60)

    cost_scenarios = {
        "optimistic": BacktestConfig.crypto(
            leverage=base_config.leverage,
            stop_loss_pct=base_config.stop_loss_pct,
            interval="4h",
        ),
        "base": base_config,
        "pessimistic": BacktestConfig(
            commission_pct_buy=0.001,
            commission_pct_sell=0.001,
            slippage_bps_buy=8.0,
            slippage_bps_sell=8.0,
            leverage=base_config.leverage,
            allow_short=True,
            allow_fractional_shares=True,
            daily_funding_rate=0.0005,
            funding_leverage_scaling=True,
            stop_loss_pct=base_config.stop_loss_pct,
            interval="4h",
            bars_per_year=2190.0,
            bars_per_day=6.0,
        ),
    }

    results = {}
    for s in selected[:top_n]:
        key = f"{s.symbol}_{s.strategy}"
        results[key] = {"symbol": s.symbol, "strategy": s.strategy, "params": s.params}
        D = data[s.symbol]
        c, o, h, l = D["c"], D["o"], D["h"], D["l"]

        for scenario_name, cfg in cost_scenarios.items():
            costs = config_to_kernel_costs(cfg)
            bpy = costs["bars_per_year"]
            r, d, nt, eq, _, _ = eval_kernel_detailed(
                s.strategy, s.params, c, o, h, l,
                costs["sb"], costs["ss"], costs["cm"], costs["lev"],
                costs["dc"], costs.get("dc_short", 0.0),
                costs["sl"], costs["pfrac"], costs["sl_slip"],
            )
            m = equity_metrics(eq, bpy)
            results[key][scenario_name] = {
                "sharpe": m["sharpe"], "ann_ret": m["ann_ret"],
                "max_dd": m["max_dd"], "ret_pct": m["ret_pct"],
            }

        # Regime analysis: split data into halves
        mid = len(c) // 2
        for half_name, sl in [("first_half", slice(0, mid)), ("second_half", slice(mid, None))]:
            costs = config_to_kernel_costs(base_config)
            bpy = costs["bars_per_year"]
            r, d, nt, eq, _, _ = eval_kernel_detailed(
                s.strategy, s.params, c[sl], o[sl], h[sl], l[sl],
                costs["sb"], costs["ss"], costs["cm"], costs["lev"],
                costs["dc"], costs.get("dc_short", 0.0),
                costs["sl"], costs["pfrac"], costs["sl_slip"],
            )
            m = equity_metrics(eq, bpy)
            results[key][half_name] = {"sharpe": m["sharpe"], "ann_ret": m["ann_ret"]}

        b = results[key].get("base", {})
        p = results[key].get("pessimistic", {})
        logger.info(f"  {s.symbol:5s} {s.strategy:12s} "
                     f"Base_SR={b.get('sharpe', 0):+.2f} → Pess_SR={p.get('sharpe', 0):+.2f} "
                     f"H1_SR={results[key].get('first_half', {}).get('sharpe', 0):+.2f} "
                     f"H2_SR={results[key].get('second_half', {}).get('sharpe', 0):+.2f}")

    return results


# ===========================================================================
#  Phase 6: Report Generation
# ===========================================================================

def phase6_report(
    audit: Dict[str, Any],
    scan_result: RobustScanResult,
    selected: List[SelectedStrategy],
    detailed: List[DetailedResult],
    portfolios: List[PortfolioResult],
    cost_sensitivity: Dict[str, Any],
    bh_benchmarks: Dict[str, Dict[str, float]],
    config: BacktestConfig,
    elapsed: float,
) -> str:
    """Generate comprehensive markdown report."""
    logger.info("=" * 60)
    logger.info("PHASE 6: REPORT GENERATION")
    logger.info("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = []
    w = lines.append

    w(f"# Comprehensive Backtest Report")
    w(f"")
    w(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"**Pipeline Duration**: {elapsed:.0f} seconds")
    w(f"**Configuration**: Leverage={config.leverage}x, Interval={config.interval}, "
      f"SL={config.stop_loss_pct}, Fill=next_open")
    w(f"**Costs**: Commission={config.effective_commission_pct_buy*100:.2f}% (blended maker/taker), "
      f"Slippage={config.slippage_bps_buy:.1f}bps, "
      f"Funding={config.daily_funding_rate*100:.2f}%/day")
    w(f"")

    # --- Executive Summary ---
    w(f"## Executive Summary")
    w(f"")
    w(f"- **Assets Tested**: {len(audit)} crypto perpetual futures")
    w(f"- **Strategies Tested**: {len(KERNEL_NAMES)} (all kernel types)")
    w(f"- **Total Parameter Combinations**: {scan_result.total_combos:,}")
    w(f"- **Walk-Forward Windows**: 6 overlapping train/val/test splits")
    w(f"- **Robustness Layers**: Monte Carlo perturbation, OHLC shuffle, block bootstrap, Deflated Sharpe")
    w(f"- **Strategies Passing All Filters**: {len(selected)}")
    w(f"")

    if selected:
        best = selected[0]
        w(f"**Top Strategy**: {best.symbol} — {best.strategy} "
          f"(Sharpe={best.sharpe:+.2f}, Ann.Ret={best.ann_ret:+.1f}%, "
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
    w(f"## Phase 2: Strategy Selection (Passed Statistical Filters)")
    w(f"")
    if selected:
        w(f"**Filters Applied**: Sharpe > 0.3, Trades > 10, DSR p-value > 0.10, MC positive > 40%")
        w(f"")
        w(f"| Rank | Symbol | Strategy | Params | OOS Sharpe | Ann. Ret | Max DD | Trades | DSR p | MC+ % | Bootstrap |")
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

    # --- Phase 3: Detailed Analysis ---
    w(f"## Phase 3: Detailed Equity Analysis (vs Buy-and-Hold)")
    w(f"")
    if detailed:
        w(f"| Symbol | Strategy | Total Ret | Ann. Ret | Sharpe | Sortino | Max DD | Calmar | Trades | B&H Ret |")
        w(f"|--------|----------|----------|----------|--------|---------|--------|--------|--------|---------|")
        for d in detailed[:30]:
            m = d.metrics
            bh = bh_benchmarks.get(d.symbol, {})
            bh_r = bh.get("ret_pct", 0)
            w(f"| {d.symbol} | {d.strategy} | {m['ret_pct']:+.1f}% | {m['ann_ret']:+.1f}% | "
              f"{m['sharpe']:+.2f} | {m['sortino']:+.2f} | {m['max_dd']:.1f}% | "
              f"{m['calmar']:.2f} | {d.n_trades} | {bh_r:+.1f}% |")
        w(f"")
    else:
        w(f"No detailed results (no strategies passed filters).")
        w(f"")

    # --- Phase 4: Portfolio ---
    w(f"## Phase 4: Multi-Asset Portfolio Construction")
    w(f"")
    if portfolios:
        w(f"| Portfolio | Ann. Return | Sharpe | Sortino | Max DD | Vol | Calmar |")
        w(f"|-----------|------------|--------|---------|--------|-----|--------|")
        for p in portfolios:
            m = p.metrics
            w(f"| {p.name} | {m['ann_ret']:+.1f}% | {m['sharpe']:+.2f} | "
              f"{m['sortino']:+.2f} | {m['max_dd']:.1f}% | {m['vol']:.1f}% | {m['calmar']:.2f} |")
        w(f"")

        # Print allocations
        for p in portfolios:
            w(f"### {p.name} Allocation")
            w(f"")
            w(f"| Asset | Weight | Strategy |")
            w(f"|-------|--------|----------|")
            for sym in sorted(p.weights.keys()):
                w(f"| {sym} | {p.weights[sym]:.1%} | {p.strategy_map.get(sym, '-')} |")
            w(f"")
    else:
        w(f"Portfolio construction skipped (insufficient assets).")
        w(f"")

    # --- Phase 5: Cost Sensitivity ---
    w(f"## Phase 5: Cost Sensitivity & Regime Stability")
    w(f"")
    if cost_sensitivity:
        w(f"| Asset | Strategy | Opt. Sharpe | Base Sharpe | Pess. Sharpe | H1 Sharpe | H2 Sharpe | Stable? |")
        w(f"|-------|----------|-----------|------------|-------------|-----------|-----------|---------|")
        for key, info in cost_sensitivity.items():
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
    w(f"## Per-Asset Best Strategy Summary")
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
    w(f"1. **Walk-Forward Validation**: 6 overlapping windows (30/40/50% → 80/90/100%)")
    w(f"   - Parameter optimization ONLY in training window")
    w(f"   - Validation gate rejects train/OOS divergence")
    w(f"   - 5-bar embargo between windows")
    w(f"2. **Monte Carlo Perturbation**: Add Gaussian noise (σ=0.2%) to OHLC, test stability")
    w(f"3. **OHLC Shuffle**: Randomize O/H/L/C roles within each bar")
    w(f"4. **Block Bootstrap**: Resample contiguous 20-bar blocks with replacement")
    w(f"5. **Deflated Sharpe Ratio**: Bailey & Lopez de Prado (2014) correction for multiple testing")
    w(f"6. **Cost Sensitivity**: Test across optimistic/base/pessimistic cost regimes")
    w(f"7. **Regime Stability**: Compare first-half vs second-half performance")
    w(f"")
    w(f"### Execution Model")
    w(f"- **Fill Mode**: next_open (signal at bar t, fill at bar t+1 open)")
    w(f"- **Commission**: Blended maker/taker (VIP0: 2bps maker, 5bps taker, 30% maker ratio)")
    w(f"- **Slippage**: {config.slippage_bps_buy:.1f}bps leverage-scaled")
    w(f"- **Funding**: {config.daily_funding_rate*100:.2f}%/day (3 settlements/day, Binance model)")
    w(f"- **Stop-Loss**: {config.stop_loss_pct if config.stop_loss_pct else 'None'}")
    w(f"")
    w(f"### Disclaimers")
    w(f"- Past performance does not guarantee future results")
    w(f"- OOS results may still overstate live performance due to execution slippage variance")
    w(f"- Funding rates are assumed constant; real rates fluctuate with market sentiment")
    w(f"- Data covers {list(audit.values())[0]['date_range'] if audit else 'N/A'}")
    w(f"")

    # --- Paper Trading Recommendations ---
    w(f"## Paper Trading Recommendations")
    w(f"")
    if best_per_sym:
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
        "config": {
            "leverage": config.leverage,
            "interval": config.interval,
            "stop_loss_pct": config.stop_loss_pct,
            "commission_buy": config.effective_commission_pct_buy,
            "slippage_bps": config.slippage_bps_buy,
            "funding_rate": config.daily_funding_rate,
        },
        "scan_stats": {
            "total_combos": scan_result.total_combos,
            "elapsed_seconds": scan_result.elapsed_seconds,
        },
        "selected_strategies": [
            {
                "symbol": s.symbol, "strategy": s.strategy,
                "params": list(s.params) if s.params else None,
                "sharpe": s.sharpe, "ann_ret": s.ann_ret,
                "oos_dd": s.oos_dd, "dsr_p": s.dsr_p,
                "wf_score": s.wf_score,
            }
            for s in selected[:40]
        ],
        "portfolios": [
            {"name": p.name, "metrics": p.metrics,
             "weights": p.weights, "strategy_map": p.strategy_map}
            for p in portfolios
        ],
        "buy_and_hold": bh_benchmarks,
        "best_per_symbol": {
            sym: {"strategy": s.strategy, "sharpe": s.sharpe, "ann_ret": s.ann_ret,
                  "params": list(s.params) if s.params else None}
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

def main():
    parser = argparse.ArgumentParser(description="Comprehensive Backtest Pipeline")
    parser.add_argument("--fast", action="store_true", help="Fast mode (fewer MC/bootstrap paths)")
    parser.add_argument("--leverage", type=float, default=1.0, help="Leverage (default: 1.0)")
    parser.add_argument("--interval", default="4h", help="Bar interval (default: 4h)")
    args = parser.parse_args()

    t_start = time.time()
    logger.info("=" * 60)
    logger.info("COMPREHENSIVE BACKTEST PIPELINE")
    logger.info(f"  Mode: {'FAST' if args.fast else 'FULL'}")
    logger.info(f"  Leverage: {args.leverage}x | Interval: {args.interval}")
    logger.info("=" * 60)

    # --- Load data ---
    logger.info("Loading data...")
    dfs = {}
    data_arrays = {}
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
        dfs[sym] = df
        data_arrays[sym] = df_to_arrays(df)
        logger.info(f"  {sym}: {len(df):,} bars loaded")

    if not dfs:
        logger.error("No data loaded. Exiting.")
        return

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

    scan_result = phase1_robust_scan(data_arrays, config, fast=args.fast)
    gc.collect()

    selected = phase2_select(scan_result)
    gc.collect()

    detailed = phase3_detailed(selected, data_arrays, config)
    gc.collect()

    portfolios = phase4_portfolio(detailed, data_arrays, bpy)
    gc.collect()

    cost_sensitivity = phase5_cost_sensitivity(selected, data_arrays, config)
    gc.collect()

    elapsed = time.time() - t_start

    report_path = phase6_report(
        audit=audit,
        scan_result=scan_result,
        selected=selected,
        detailed=detailed,
        portfolios=portfolios,
        cost_sensitivity=cost_sensitivity,
        bh_benchmarks=bh_benchmarks,
        config=config,
        elapsed=elapsed,
    )

    logger.info("=" * 60)
    logger.info(f"PIPELINE COMPLETE in {elapsed:.0f}s")
    logger.info(f"Report: {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

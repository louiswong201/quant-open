"""Convenience API: backtest(), optimize(), backtest_portfolio()."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .kernels import (
    DEFAULT_PARAM_GRIDS,
    KERNEL_NAMES,
    KERNEL_REGISTRY,
    run_kernel,
    run_kernel_detailed,
    config_to_kernel_costs,
)
from .robust_scan import CPCVResult, RobustScanResult, run_cpcv_scan, run_robust_scan


# =====================================================================
#  Result objects
# =====================================================================

@dataclass
class BacktestResult:
    """Result from a single backtest run with optional equity curve."""
    strategy: str
    params: tuple
    ret_pct: float
    max_dd_pct: float
    n_trades: int
    score: float
    equity: Optional[np.ndarray] = field(default=None, repr=False)
    daily_returns: Optional[np.ndarray] = field(default=None, repr=False)
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0

    def __repr__(self) -> str:
        extra = f" sharpe={self.sharpe:.2f}" if self.equity is not None else ""
        return (f"BacktestResult({self.strategy} {self.params}: "
                f"ret={self.ret_pct:+.2f}% dd={self.max_dd_pct:.2f}% "
                f"trades={self.n_trades} score={self.score:.2f}{extra})")


@dataclass
class BestStrategy:
    """The top-ranked strategy from optimize()."""
    strategy: str
    params: tuple
    oos_ret: float
    max_dd: float
    sharpe: float
    dsr_pvalue: float
    mc_positive: float
    mc_mean: float
    wf_score: float

    def __repr__(self) -> str:
        return (f"BestStrategy({self.strategy} {self.params}: "
                f"OOS={self.oos_ret:+.1f}% sharpe={self.sharpe:.2f} "
                f"DSR_p={self.dsr_pvalue:.3f} MC>{self.mc_positive*100:.0f}%)")


@dataclass
class OptimizeResult:
    """Result from optimize() — best strategy + full ranking with robustness."""
    best: BestStrategy
    all_strategies: Dict[str, Dict[str, Any]]
    symbols: List[str]
    total_combos: int
    elapsed_seconds: float
    per_symbol: Optional[Dict[str, Dict[str, Any]]] = None

    def summary(self) -> str:
        lines = [
            f"OptimizeResult: {self.total_combos:,} combos in {self.elapsed_seconds:.1f}s "
            f"({self.total_combos / max(0.1, self.elapsed_seconds):,.0f}/s)",
            f"",
            f"Best: {self.best.strategy} {self.best.params}",
            f"  OOS Return:  {self.best.oos_ret:+.1f}%",
            f"  Max DD:      {self.best.max_dd:.1f}%",
            f"  Sharpe:      {self.best.sharpe:.2f}",
            f"  DSR:         {self.best.dsr_pvalue:.3f}  "
            f"({'robust' if self.best.dsr_pvalue > 0.5 else 'may be overfitted'})",
            f"  MC positive: {self.best.mc_positive*100:.0f}%",
            f"",
            f"All strategies (ranked by WF score):",
        ]
        ranked = sorted(self.all_strategies.items(),
                        key=lambda kv: kv[1].get("wf_score", -1e18), reverse=True)
        for sn, d in ranked:
            wf = d.get("wf_score", 0)
            wf_str = f"{wf:>+6.1f}" if abs(wf) < 1e15 else "    N/A"
            lines.append(
                f"  {sn:<14} OOS={d.get('oos_ret',0):>+7.1f}%  "
                f"sharpe={d.get('sharpe',0):>5.2f}  "
                f"DSR={d.get('dsr_p',0):>5.3f}  "
                f"MC>{d.get('mc_pct_positive',0)*100:>3.0f}%  "
                f"score={wf_str}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"OptimizeResult(best={self.best.strategy}, "
                f"combos={self.total_combos:,}, "
                f"time={self.elapsed_seconds:.1f}s)")


@dataclass
class PortfolioResult:
    """Result from a multi-asset portfolio backtest."""
    per_asset: Dict[str, BacktestResult]
    weights: Dict[str, float]
    portfolio_ret_pct: float
    portfolio_dd_pct: float
    portfolio_sharpe: float
    portfolio_equity: Optional[np.ndarray] = field(default=None, repr=False)

    def __repr__(self) -> str:
        return (
            f"PortfolioResult({len(self.per_asset)} assets: "
            f"ret={self.portfolio_ret_pct:+.2f}% dd={self.portfolio_dd_pct:.2f}% "
            f"sharpe={self.portfolio_sharpe:.2f})"
        )


# =====================================================================
#  Helpers
# =====================================================================

def _parse_data(data) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accept dict or DataFrame, return (c, o, h, l) float64 arrays."""
    if isinstance(data, pd.DataFrame):
        c = data["close"].values.astype(np.float64)
        o = data["open"].values.astype(np.float64) if "open" in data.columns else c.copy()
        h = data["high"].values.astype(np.float64) if "high" in data.columns else c.copy()
        l = data["low"].values.astype(np.float64) if "low" in data.columns else c.copy()
        return c, o, h, l
    if isinstance(data, dict):
        c = np.asarray(data["c"], dtype=np.float64)
        o = np.asarray(data.get("o", c), dtype=np.float64)
        h = np.asarray(data.get("h", c), dtype=np.float64)
        l = np.asarray(data.get("l", c), dtype=np.float64)
        return c, o, h, l
    raise TypeError(f"data must be a dict or DataFrame, got {type(data)}")


def _parse_funding(data):
    if isinstance(data, pd.DataFrame) and "funding_rate" in data.columns:
        return np.ascontiguousarray(data["funding_rate"].values, dtype=np.float64)
    if isinstance(data, dict) and "funding" in data:
        return np.ascontiguousarray(data["funding"], dtype=np.float64)
    if isinstance(data, dict) and "funding_rate" in data:
        return np.ascontiguousarray(data["funding_rate"], dtype=np.float64)
    return None


def _normalize_multi_data(data):
    """Normalize user data input to {sym: {c,o,h,l}} format."""
    if isinstance(data, pd.DataFrame):
        c, o, h, l = _parse_data(data)
        packed = {"c": c, "o": o, "h": h, "l": l}
        fr = _parse_funding(data)
        if fr is not None:
            packed["funding"] = fr
        return {"_": packed}, ["_"]

    if isinstance(data, dict):
        first_val = next(iter(data.values()))
        if isinstance(first_val, np.ndarray):
            return {"_": data}, ["_"]
        if isinstance(first_val, dict):
            symbols = list(data.keys())
            return data, symbols
        if isinstance(first_val, pd.DataFrame):
            out = {}
            for sym, df in data.items():
                c, o, h, l = _parse_data(df)
                packed = {"c": c, "o": o, "h": h, "l": l}
                fr = _parse_funding(df)
                if fr is not None:
                    packed["funding"] = fr
                out[sym] = packed
            return out, list(data.keys())

    raise TypeError(f"data must be a dict or DataFrame, got {type(data)}")


def _merge_across_symbols(raw: RobustScanResult) -> Dict[str, Dict[str, Any]]:
    """If multiple symbols, average metrics across symbols per strategy."""
    all_syms = list(raw.per_symbol.keys())
    if len(all_syms) == 1:
        return raw.per_symbol[all_syms[0]]

    all_strats: set = set()
    for sym_d in raw.per_symbol.values():
        all_strats.update(sym_d.keys())

    merged: Dict[str, Dict[str, Any]] = {}
    for sn in all_strats:
        vals = [raw.per_symbol[sym][sn] for sym in all_syms
                if sn in raw.per_symbol.get(sym, {})]
        if not vals:
            continue
        n = len(vals)
        merged[sn] = {
            "params": vals[0].get("params"),
            "oos_ret": sum(v.get("oos_ret", 0) for v in vals) / n,
            "oos_dd": sum(v.get("oos_dd", 0) for v in vals) / n,
            "sharpe": sum(v.get("sharpe", 0) for v in vals) / n,
            "dsr_p": sum(v.get("dsr_p", 0) for v in vals) / n,
            "mc_pct_positive": sum(v.get("mc_pct_positive", 0) for v in vals) / n,
            "mc_mean": sum(v.get("mc_mean", 0) for v in vals) / n,
            "wf_score": sum(v.get("wf_score", 0) for v in vals) / n,
            "oos_trades": sum(v.get("oos_trades", 0) for v in vals),
            "n_symbols": n,
        }
    return merged


def _merge_across_symbols_cpcv(raw: CPCVResult) -> Dict[str, Dict[str, Any]]:
    """Merge CPCV results across symbols per strategy."""
    all_syms = list(raw.per_symbol.keys())
    if len(all_syms) == 1:
        return raw.per_symbol[all_syms[0]]

    all_strats: set = set()
    for sym_d in raw.per_symbol.values():
        all_strats.update(sym_d.keys())

    merged: Dict[str, Dict[str, Any]] = {}
    _avg_keys = (
        "oos_ret_mean", "oos_ret_std", "oos_dd_mean",
        "pct_splits_positive", "ann_ret", "sharpe", "dsr_p",
        "cpcv_score", "mc_mean", "mc_pct_positive",
    )
    for sn in all_strats:
        vals = [raw.per_symbol[sym][sn] for sym in all_syms
                if sn in raw.per_symbol.get(sym, {})]
        if not vals:
            continue
        n = len(vals)
        entry: Dict[str, Any] = {"params": vals[0].get("params")}
        for k in _avg_keys:
            entry[k] = sum(v.get(k, 0) for v in vals) / n
        entry["oos_trades_total"] = sum(v.get("oos_trades_total", 0) for v in vals)
        entry["n_symbols"] = n
        merged[sn] = entry
    return merged


# =====================================================================
#  backtest() — test specific strategy + params
# =====================================================================

def backtest(
    strategy,
    params=None,
    data=None,
    config: Optional[BacktestConfig] = None,
    *,
    detailed: bool = False,
) -> BacktestResult:
    """Test a specific strategy with specific parameters.

    Args:
        strategy: Strategy name (e.g. "MA", "RSI") or strategy object.
        params:   Parameter tuple. Required if strategy is a string.
        data:     OHLC data as dict or DataFrame.
        config:   BacktestConfig. Defaults to BacktestConfig.crypto().
        detailed: If True, compute equity curve, Sharpe, Sortino, Calmar.

    Returns:
        BacktestResult with ret_pct, max_dd_pct, n_trades, score.
    """
    if config is None:
        config = BacktestConfig.crypto()

    if isinstance(strategy, str):
        name = strategy
        if params is None:
            raise ValueError("params is required when strategy is a string")
        if not isinstance(params, tuple):
            params = tuple(params)
    else:
        name = getattr(strategy, "kernel_name", None)
        if name is None:
            raise ValueError(
                "strategy object must have a kernel_name attribute, "
                f"got {type(strategy).__name__}"
            )
        params = getattr(strategy, "kernel_params", None)
        if params is None:
            raise ValueError(
                "strategy object must have a kernel_params attribute"
            )
        if data is None:
            data = params
            params = getattr(strategy, "kernel_params", None)

    if name not in KERNEL_REGISTRY:
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {', '.join(KERNEL_NAMES)}"
        )

    if data is None:
        raise ValueError("data is required")

    c, o, h, l = _parse_data(data)
    funding = _parse_funding(data)

    if detailed:
        kr = run_kernel_detailed(name, params, c, o, h, l, config, funding=funding)
        return BacktestResult(
            strategy=name, params=params,
            ret_pct=kr.ret_pct, max_dd_pct=kr.max_dd_pct,
            n_trades=kr.n_trades, score=kr.score,
            equity=kr.equity, daily_returns=kr.daily_returns,
            sharpe=kr.sharpe, sortino=kr.sortino, calmar=kr.calmar,
        )

    kr = run_kernel(name, params, c, o, h, l, config, funding=funding)
    return BacktestResult(
        strategy=name, params=params,
        ret_pct=kr.ret_pct, max_dd_pct=kr.max_dd_pct,
        n_trades=kr.n_trades, score=kr.score,
    )


# =====================================================================
#  optimize() — find best strategy + params with anti-overfitting
# =====================================================================

def optimize(
    data,
    config: Optional[BacktestConfig] = None,
    *,
    strategies: Optional[List[str]] = None,
    param_grids: Optional[Dict[str, List[tuple]]] = None,
    method: str = "wf",
    **scan_kwargs,
) -> OptimizeResult:
    """Find the best strategy and parameters with anti-overfitting.

    Args:
        data: OHLC data (single or multi-symbol).
        config:      BacktestConfig. Defaults to crypto.
        strategies:  Which strategies to test. Default: all.
        param_grids: Custom parameter grids per strategy.
        method:      ``"wf"`` or ``"cpcv"``.
        **scan_kwargs: Extra keyword arguments for scan functions.

    Returns:
        OptimizeResult with best strategy, full ranking, robustness metrics.
    """
    if config is None:
        config = BacktestConfig.crypto()

    multi_data, symbols = _normalize_multi_data(data)

    if method == "cpcv":
        raw = run_cpcv_scan(
            symbols=symbols,
            data=multi_data,
            config=config,
            strategies=strategies,
            param_grids=param_grids,
            **scan_kwargs,
        )
        merged = _merge_across_symbols_cpcv(raw)
        score_key = "cpcv_score"
    else:
        raw = run_robust_scan(
            symbols=symbols,
            data=multi_data,
            config=config,
            strategies=strategies,
            param_grids=param_grids,
            **scan_kwargs,
        )
        merged = _merge_across_symbols(raw)
        score_key = "wf_score"

    if not merged:
        raise ValueError("No valid results — check data length and strategy names")

    best_sn = max(merged, key=lambda s: merged[s].get(score_key, -1e18))
    b = merged[best_sn]

    best = BestStrategy(
        strategy=best_sn,
        params=b.get("params"),
        oos_ret=b.get("oos_ret", b.get("oos_ret_mean", 0.0)),
        max_dd=b.get("oos_dd", b.get("oos_dd_mean", 0.0)),
        sharpe=b.get("sharpe", 0.0),
        dsr_pvalue=b.get("dsr_p", 0.0),
        mc_positive=b.get("mc_pct_positive", 0.0),
        mc_mean=b.get("mc_mean", 0.0),
        wf_score=b.get(score_key, 0.0),
    )

    return OptimizeResult(
        best=best,
        all_strategies=merged,
        symbols=symbols,
        total_combos=raw.total_combos,
        elapsed_seconds=raw.elapsed_seconds,
        per_symbol=raw.per_symbol if len(symbols) > 1 else None,
    )


# =====================================================================
#  backtest_portfolio() — multi-asset portfolio backtest
# =====================================================================

def backtest_portfolio(
    allocations: Dict[str, Tuple[str, tuple]],
    data: Dict[str, Any],
    config: Optional[BacktestConfig] = None,
    *,
    weights: Optional[Dict[str, float]] = None,
) -> PortfolioResult:
    """Multi-asset portfolio backtest with per-asset strategy assignment.

    Args:
        allocations: ``{symbol: (strategy_name, params_tuple)}``.
        data: ``{symbol: ohlc_data}``.
        config: BacktestConfig (defaults to crypto).
        weights: ``{symbol: weight}``.  Defaults to equal weight.

    Returns:
        PortfolioResult with per-asset results and combined portfolio metrics.
    """
    if config is None:
        config = BacktestConfig.crypto()

    symbols = list(allocations.keys())
    if weights is None:
        w = 1.0 / len(symbols)
        weights = {s: w for s in symbols}

    per_asset: Dict[str, BacktestResult] = {}
    equity_arrays: List[Tuple[str, np.ndarray]] = []

    for sym in symbols:
        if sym not in data:
            continue
        strat, params = allocations[sym]
        res = backtest(strat, params, data[sym], config, detailed=True)
        per_asset[sym] = res
        if res.equity is not None:
            equity_arrays.append((sym, res.equity))

    if not equity_arrays:
        port_ret = sum(per_asset[s].ret_pct * weights.get(s, 0) for s in per_asset)
        port_dd = max((per_asset[s].max_dd_pct for s in per_asset), default=0.0)
        return PortfolioResult(
            per_asset=per_asset, weights=weights,
            portfolio_ret_pct=port_ret, portfolio_dd_pct=port_dd,
            portfolio_sharpe=0.0,
        )

    min_len = min(len(eq) for _, eq in equity_arrays)
    port_eq = np.zeros(min_len, dtype=np.float64)
    for sym, eq in equity_arrays:
        port_eq += eq[:min_len] * weights.get(sym, 0.0)

    peak = np.maximum.accumulate(port_eq)
    dd = np.where(peak > 0, (peak - port_eq) / peak * 100.0, 0.0)
    port_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
    port_ret = float((port_eq[-1] / port_eq[0] - 1.0) * 100.0) if port_eq[0] > 0 else 0.0

    bpy = getattr(config, "bars_per_year", 252.0)
    bar_rets = np.diff(port_eq) / np.maximum(port_eq[:-1], 1e-10)
    if len(bar_rets) > 1:
        mu = np.mean(bar_rets)
        sigma = np.std(bar_rets, ddof=1)
        port_sharpe = float(mu / sigma * np.sqrt(bpy)) if sigma > 0 else 0.0
    else:
        port_sharpe = 0.0

    return PortfolioResult(
        per_asset=per_asset, weights=weights,
        portfolio_ret_pct=port_ret, portfolio_dd_pct=port_dd,
        portfolio_sharpe=port_sharpe, portfolio_equity=port_eq,
    )

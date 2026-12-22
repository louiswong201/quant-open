"""
11-Layer Anti-Overfitting Robust Scan — unified framework module.

This is the ONLY correct way to search for optimal parameters.
All parameter exploration happens strictly inside walk-forward training
windows — the optimizer never sees validation/test data.

Layers:
  1. Purged Walk-Forward with Train/Val/Test (6 windows, embargo gap)
  2. Multi-Metric Scoring (return / drawdown * trade_count_factor)
  3. Minimum Trade Filter (>= 20 trades)
  4. Validation Gate (val must not catastrophically diverge from train)
  5. Cross-Window Consistency (params must work across multiple time periods)
  6. Monte Carlo Price Perturbation (on OOS data only)
  7. OHLC Shuffle Perturbation (on OOS data only)
  8. Block Bootstrap Resampling (on OOS data only)
  9. Deflated Sharpe Ratio (corrects for multiple hypothesis testing)
  10. Composite Ranking
  11. Combinatorial Purged Cross-Validation (CPCV) — full data utilisation

Data flow per walk-forward window:
  ┌─────────────────┬──────────┬──────────┐
  │  Train (scan)   │ Val      │  Test    │
  │  param search   │ gate     │  OOS     │
  │  scan_all here  │ check    │  report  │
  └─────────────────┴──────────┴──────────┘
         ↑ NEVER sees val/test data

Public API:
    split_selection_eval_windows(...)           -> SelectionEvalSplit
    run_robust_scan(symbols, data, config, ...) -> RobustScanResult
    run_cpcv_scan(symbols, data, config, ...)   -> CPCVResult
    truncate_data_to_frac(data, end_frac)       -> truncated OHLC dict
"""

from __future__ import annotations

import logging
import math
import os
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

from ..analysis.performance import deflated_sharpe_probability
from .config import BacktestConfig
from .kernels import (
    DEFAULT_PARAM_GRIDS,
    INDICATOR_DEPS,
    KERNEL_NAMES,
    _atr,
    _cached_max_period,
    _clear_caches,
    _extract_needed_windows,
    _score,
    config_to_kernel_costs,
    eval_kernel_detailed,
    precompute_sparse_ema,
    precompute_sparse_ma,
    precompute_sparse_rolling_max,
    precompute_sparse_rolling_min,
    precompute_sparse_rolling_std,
    precompute_sparse_rolling_vol,
    precompute_sparse_rsi,
    precompute_up_prefix,
    scan_all_kernels,
    validate_ohlc,
)
from ..platform_config import optimal_thread_config

logger = logging.getLogger(__name__)

# =====================================================================
#  Default walk-forward configuration
# =====================================================================

DEFAULT_WF_WINDOWS = [
    (0.30, 0.40, 0.50),
    (0.40, 0.50, 0.60),
    (0.50, 0.60, 0.70),
    (0.60, 0.70, 0.80),
    (0.70, 0.80, 0.90),
    (0.80, 0.90, 1.00),
]
COMPACT_WF_WINDOWS = [
    (0.30, 0.45, 0.60),
    (0.50, 0.65, 0.80),
    (0.70, 0.85, 1.00),
]
DEFAULT_EMBARGO = 5
# Fraction of the bar index where selection OOS ends and the nested final-eval
# holdout begins.  With DEFAULT_WF_WINDOWS this keeps the first three windows
# for selection (test ends ≤ 0.70) and the last two for scoring (train starts
# ≥ 0.70), leaving [0.70, 0.80) as a purge / validation buffer.
DEFAULT_EVAL_START_FRAC = 0.70


@dataclass(frozen=True)
class SelectionEvalSplit:
    """Partition of walk-forward windows into selection vs final-eval spans.

    * Selection windows have ``te_pct <= eval_start_frac`` (test ends on or
      before the cut).  Phase-2 gates (Sharpe / DSR / MC) may only use these.
    * Evaluation windows have ``tr_pct >= eval_start_frac`` (training starts
      on or after the cut).  Phase 3–5 final scores may only use these.
    * Their test intervals therefore do not overlap; with the default cut the
      band ``[eval_start_frac, first_eval_test_start)`` is a nested holdout
      buffer (validation / purge), not a scored test span.
    """
    selection_windows: Tuple[Tuple[float, float, float], ...]
    evaluation_windows: Tuple[Tuple[float, float, float], ...]
    eval_start_frac: float
    embargo: int

    @property
    def selection_end_frac(self) -> float:
        return max(w[2] for w in self.selection_windows)

    @property
    def evaluation_test_start_frac(self) -> float:
        # Middle component of (tr, va, te) is the test-start / val-end fraction.
        return min(w[1] for w in self.evaluation_windows)

    def bar_cut(self, n_bars: int) -> int:
        """First bar index of the evaluation span (selection ends just before)."""
        return int(n_bars * self.eval_start_frac)


def split_selection_eval_windows(
    windows: Optional[List[Tuple[float, float, float]]] = None,
    eval_start_frac: float = DEFAULT_EVAL_START_FRAC,
    *,
    embargo: int = DEFAULT_EMBARGO,
    fail_closed: bool = True,
) -> SelectionEvalSplit:
    """Split walk-forward windows into selection vs untouched evaluation sets.

    Fail-closed by default: raises ``ValueError`` when either side is empty or
    when any selection test interval overlaps an evaluation test interval.
    """
    if not 0.0 < eval_start_frac < 1.0:
        raise ValueError(f"eval_start_frac must be in (0, 1), got {eval_start_frac}")
    src = list(windows) if windows is not None else list(DEFAULT_WF_WINDOWS)
    if not src:
        raise ValueError("windows must be non-empty")

    selection = tuple(w for w in src if w[2] <= eval_start_frac + 1e-12)
    evaluation = tuple(w for w in src if w[0] >= eval_start_frac - 1e-12)

    if fail_closed and not selection:
        raise ValueError(
            f"No selection windows with te_pct <= {eval_start_frac}; "
            f"refusing to select strategies on an empty holdout."
        )
    if fail_closed and not evaluation:
        raise ValueError(
            f"No evaluation windows with tr_pct >= {eval_start_frac}; "
            f"refusing to score on an empty untouched holdout."
        )

    # Test interval for (tr, va, te) is [va, te) in fraction space.
    for sw in selection:
        for ew in evaluation:
            s0, s1 = sw[1], sw[2]
            e0, e1 = ew[1], ew[2]
            if s0 < e1 - 1e-12 and e0 < s1 - 1e-12:
                raise ValueError(
                    f"selection test [{s0}, {s1}) overlaps evaluation test "
                    f"[{e0}, {e1}) at eval_start_frac={eval_start_frac}"
                )

    return SelectionEvalSplit(
        selection_windows=selection,
        evaluation_windows=evaluation,
        eval_start_frac=float(eval_start_frac),
        embargo=int(embargo),
    )


def truncate_data_to_frac(
    data: Dict[str, Dict[str, np.ndarray]],
    end_frac: float,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Slice every symbol's OHLC arrays to ``[:int(n * end_frac)]``.

    Used so CPCV / nested scans that select strategies never observe the
    final evaluation holdout.  Fail-closed on empty or too-short slices.
    """
    if not 0.0 < end_frac <= 1.0:
        raise ValueError(f"end_frac must be in (0, 1], got {end_frac}")
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for sym, D in data.items():
        n = len(D["c"])
        end = int(n * end_frac)
        if end < 50:
            raise ValueError(
                f"{sym}: selection span has only {end} bars "
                f"(n={n}, end_frac={end_frac}); need >= 50"
            )
        sliced = {}
        for k, v in D.items():
            sliced[k] = np.ascontiguousarray(v[:end])
        out[sym] = sliced
    return out

# =====================================================================
#  Monte Carlo / perturbation helpers
#
#  ``seed`` may be an int or a ``numpy.random.Generator``. The helpers never
#  touch NumPy's global RNG, which concurrent robustness threads would
#  otherwise reseed under each other.
# =====================================================================

def perturb_ohlc(close, open_, high, low, noise_std, seed):
    """Generate perturbed OHLC maintaining validity."""
    rng = np.random.default_rng(seed)
    close, open_, high, low = (np.asarray(a, dtype=np.float64) for a in (close, open_, high, low))
    z = rng.standard_normal((4, len(close)))
    c_p = close * (1.0 + z[0] * noise_std)
    o_p = open_ * (1.0 + z[1] * noise_std)
    body_hi = np.maximum(c_p, o_p)
    body_lo = np.minimum(c_p, o_p)
    uw = np.maximum(0.0, high - np.maximum(close, open_))
    lw = np.maximum(0.0, np.minimum(close, open_) - low)
    h_p = np.maximum(body_hi + uw * (1.0 + z[2] * noise_std * 0.5), body_hi)
    l_p = np.minimum(body_lo - lw * (1.0 + z[3] * noise_std * 0.5), body_lo)
    return c_p, o_p, h_p, l_p


def shuffle_ohlc(close, open_, high, low, seed):
    """Randomly reassign OHLC roles within each bar.

    High and low must remain the bar's extremes, so the only freedom is the
    order of the two inner prices: each bar's open and close are swapped with
    probability 1/2 and high/low are kept. A swapped bar closes where it
    opened, i.e. its move is delayed to the next bar.
    """
    rng = np.random.default_rng(seed)
    close, open_, high, low = (np.asarray(a, dtype=np.float64) for a in (close, open_, high, low))
    swap = rng.random(len(close)) < 0.5
    c_p = np.where(swap, open_, close)
    o_p = np.where(swap, close, open_)
    h_p = np.maximum(np.maximum(open_, close), np.maximum(high, low))
    l_p = np.minimum(np.minimum(open_, close), np.minimum(high, low))
    return c_p, o_p, h_p, l_p


def block_bootstrap_ohlc(close, open_, high, low, block_size, seed):
    """Block bootstrap: resample contiguous blocks of bars with replacement.

    Every block is rescaled to continue from the previous block's last close
    with its own first bar-to-bar return (the bar's open stands in for the
    previous close of bar 0), so block joins add no artificial price jumps.
    The series starts from ``open_[0]``.
    """
    rng = np.random.default_rng(seed)
    close, open_, high, low = (np.asarray(a, dtype=np.float64) for a in (close, open_, high, low))
    n = len(close)
    block_size = max(1, int(block_size))
    n_blocks = (n + block_size - 1) // block_size
    max_start = max(n - block_size, 0)
    c_p = np.empty(n, np.float64)
    o_p = np.empty(n, np.float64)
    h_p = np.empty(n, np.float64)
    l_p = np.empty(n, np.float64)
    idx = 0
    last_c = open_[0] if n else 1.0
    for start in rng.integers(0, max_start + 1, size=n_blocks):
        k = min(block_size, n - idx)
        src = np.minimum(np.arange(start, start + k), n - 1)
        prev = close[start - 1] if start > 0 else open_[start]
        scale = last_c / prev if prev > 0 else 1.0
        c_p[idx:idx + k] = close[src] * scale
        o_p[idx:idx + k] = open_[src] * scale
        h_p[idx:idx + k] = high[src] * scale
        l_p[idx:idx + k] = low[src] * scale
        last_c = c_p[idx + k - 1]
        idx += k
    return c_p, o_p, h_p, l_p


# =====================================================================
#  Deflated Sharpe & scoring
# =====================================================================

def deflated_sharpe(sharpe_obs: float, n_trials: int, n_bars: int,
                    skew: float = 0.0, kurtosis: float = 3.0, *,
                    bars_per_year: float = 252.0,
                    sr_variance: Optional[float] = None) -> float:
    """Deflated Sharpe Ratio of an annualised Sharpe — a probability, higher is better.

    ``sharpe_obs`` is annualised with ``bars_per_year`` and estimated from
    ``n_bars`` returns with the given skewness and raw kurtosis.
    ``sr_variance`` is the variance of the annualised Sharpes of the
    ``n_trials`` candidates the strategy was selected from; see
    :func:`quant_framework.analysis.performance.deflated_sharpe_probability`.
    """
    return deflated_sharpe_probability(
        sharpe_obs, n_bars, n_trials, sr_variance, skew, kurtosis, bars_per_year,
    )


def _bar_returns(equity: np.ndarray) -> np.ndarray:
    eq = np.asarray(equity, dtype=np.float64)
    return np.diff(eq) / np.maximum(eq[:-1], 1e-10)


def planned_grid_trials(
    strategies: List[str],
    param_grids: Optional[Dict[str, List[tuple]]],
    n_windows: int,
    n_symbols: int,
) -> int:
    """Parameter-grid evaluations implied by strategies × windows × symbols."""
    grids = param_grids if param_grids is not None else DEFAULT_PARAM_GRIDS
    per_window = sum(len(grids.get(sn, ())) for sn in strategies)
    return max(1, per_window * max(int(n_windows), 1) * max(int(n_symbols), 1))


def _wf_score_from_dsr(sharpe: float, n_trades: int, dsr_p: float) -> float:
    trade_factor = min(1.0, math.sqrt(max(n_trades, 0) / 30.0))
    dsr_bonus = 1.0 + max(0.0, dsr_p - 0.5) * 2.0
    return float(sharpe) * trade_factor * dsr_bonus


def recompute_grid_dsr(
    per_symbol: Dict[str, Dict[str, Any]],
    n_trials: int,
    bars_per_year: float,
    *,
    trades_key: str = "oos_trades",
    score_key: str = "wf_score",
) -> None:
    """Deflate every scanned Sharpe by the real grid-search trial count.

    ``n_trials`` is the number of parameter combinations actually evaluated
    (windows × symbols × grid).  Cross-trial Sharpe variance is pooled over
    every strategy-asset curve so Phase-2 selection across symbols cannot
    pretend the search was only the ~18 names on one coin.

    Fail-closed: missing moments or too few trades leave ``dsr_p = 0``.
    """
    n_trials = max(int(n_trials), 1)
    items: List[Dict[str, Any]] = []
    for strats in per_symbol.values():
        items.extend(strats.values())
    sharpes = [
        float(info["sharpe"])
        for info in items
        if int(info.get("_dsr_n_obs", 0) or 0) >= 2
    ]
    sr_variance = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else None
    for info in items:
        n_obs = int(info.pop("_dsr_n_obs", 0) or 0)
        skew = float(info.pop("_dsr_skew", 0.0) or 0.0)
        kurt = float(info.pop("_dsr_kurt", 3.0) or 3.0)
        n_trades = int(info.get(trades_key, 0) or 0)
        info["n_trials"] = n_trials
        if n_trades < 3 or n_obs < 30:
            info["dsr_p"] = 0.0
            if score_key in info:
                info[score_key] = -1e18
            continue
        dsr_p = deflated_sharpe(
            float(info.get("sharpe", 0.0)), n_trials, n_obs, skew, kurt,
            bars_per_year=bars_per_year, sr_variance=sr_variance,
        )
        info["dsr_p"] = dsr_p
        if score_key == "wf_score":
            info[score_key] = _wf_score_from_dsr(float(info.get("sharpe", 0.0)), n_trades, dsr_p)
        elif score_key == "cpcv_score":
            pct_pos = float(info.get("pct_splits_positive", 0.0) or 0.0)
            info[score_key] = float(info.get("sharpe", 0.0)) * pct_pos * (1.0 + max(0.0, dsr_p - 0.5))


def _sharpe_moments(bar_ret: np.ndarray, bars_per_year: float) -> Tuple[float, float, float]:
    """``(annualised Sharpe, skewness, raw kurtosis)`` of per-bar returns."""
    if len(bar_ret) < 3:
        return 0.0, 0.0, 3.0
    sigma = float(np.std(bar_ret, ddof=1))
    if sigma <= 1e-10:
        return 0.0, 0.0, 3.0
    sharpe = float(np.mean(bar_ret)) / sigma * math.sqrt(bars_per_year)
    return (sharpe, float(sp_stats.skew(bar_ret)),
            float(sp_stats.kurtosis(bar_ret, fisher=False)))


def robust_score(ret_pct: float, dd_pct: float, n_trades: int,
                 n_bars: int, n_trials: int = 1,
                 bars_per_year: float = 252.0,
                 equity: Optional[np.ndarray] = None,
                 *,
                 sr_variance: Optional[float] = None,
                 ) -> Tuple[float, float, float, float]:
    """Returns (score, ann_ret, sharpe, dsr_p).

    When *equity* is provided, computes a TRUE equity-curve-based Sharpe
    ratio: mean(bar_returns) / std(bar_returns, ddof=1) * sqrt(bars_per_year).
    Otherwise falls back to a conservative proxy.

    ann_ret is always CAGR (compound annual growth rate), not simple division.

    ``dsr_p`` is the Deflated Sharpe Ratio as a probability (higher is
    better): the chance that the true Sharpe beats the best of ``n_trials``
    unskilled candidates whose annualised Sharpes vary by ``sr_variance``
    (see :func:`deflated_sharpe`). It is 0.0 when the score is rejected for
    too few trades or bars.
    """
    if n_trades < 3 or n_bars < 30:
        return -1e18, 0.0, 0.0, 0.0
    years = max(0.1, n_bars / bars_per_year)

    # --- CAGR instead of simple division ---
    growth = 1.0 + ret_pct / 100.0
    if growth > 0:
        ann_ret = (growth ** (1.0 / years) - 1.0) * 100.0
    else:
        ann_ret = -100.0  # total wipeout

    # --- Real Sharpe from equity curve when available ---
    skew, kurt, n_obs = 0.0, 3.0, n_bars
    if equity is not None and len(equity) > 30:
        bar_ret = _bar_returns(equity)
        sharpe, skew, kurt = _sharpe_moments(bar_ret, bars_per_year)
        n_obs = len(bar_ret)
    else:
        # Conservative proxy fallback (CPCV path where equity is not available).
        # Cap Sharpe at 10.0 — anything higher is almost certainly an artefact.
        est_vol = max(5.0, dd_pct) / 2.0 / math.sqrt(years)
        sharpe = ann_ret / max(1.0, est_vol)
        sharpe = min(sharpe, 10.0)  # hard cap: no fund in history exceeds ~7

    dsr_p = deflated_sharpe(sharpe, n_trials, n_obs, skew, kurt,
                            bars_per_year=bars_per_year, sr_variance=sr_variance)
    trade_factor = min(1.0, math.sqrt(n_trades / 30.0))
    dsr_bonus = 1.0 + max(0.0, dsr_p - 0.5) * 2.0
    score = sharpe * trade_factor * dsr_bonus
    return score, ann_ret, sharpe, dsr_p


def _max_drawdown_pct(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) < 2:
        return 0.0
    return float(np.max(1.0 - eq / np.maximum.accumulate(eq))) * 100.0


def stitched_oos_metrics(window_rets, window_dds, window_trades, equity_segments=None):
    """Aggregate per-window OOS metrics via multiplicative compounding.

    With ``equity_segments`` (one curve per window, as accepted by
    :func:`stitch_equity_curves`) return and drawdown are measured on the
    stitched curve. From per-window summaries alone the drawdown is only
    approximate: a window's intra-window peak above its final equity is
    unknown, so a drawdown that starts inside one window and continues into
    the next can be understated.
    """
    if equity_segments is not None:
        stitched = stitch_equity_curves(equity_segments)
        if stitched is not None:
            nt = int(sum(int(t) for t in window_trades))
            return ((stitched[-1] / stitched[0] - 1.0) * 100.0,
                    min(_max_drawdown_pct(stitched), 100.0), nt)
    eq = 1.0; pk = 1.0; mdd = 0.0; nt = 0
    n = min(len(window_rets), len(window_dds), len(window_trades))
    for i in range(n):
        r = float(window_rets[i])
        d = float(window_dds[i])
        t = int(window_trades[i])
        if d < 0.0:
            d = 0.0
        if d > 100.0:
            d = 100.0
        seg_start = eq
        eq = seg_start * (1.0 + r / 100.0)
        if eq < 0.001:
            eq = 0.001
        seg_valley = seg_start * max(0.0, 1.0 - d / 100.0)
        if seg_valley < seg_start and pk > 0:
            dd_intra = (pk - seg_valley) / pk * 100.0
            if dd_intra > mdd:
                mdd = dd_intra
        if eq > pk:
            pk = eq
        if pk > 0:
            dd_end = (pk - eq) / pk * 100.0
            if dd_end > mdd:
                mdd = dd_end
        nt += t
    return (eq - 1.0) * 100.0, min(mdd, 100.0), nt


def stitch_equity_curves(eq_segments: List[np.ndarray]) -> Optional[np.ndarray]:
    """Stitch per-window equity segments into a single continuous curve.

    Each segment's first point is its base equity (1.0 before any trading).
    We chain them so that each segment's returns are applied to the ending
    equity of the previous segment; later segments drop their base point, so
    the junctions add no artificial zero returns.
    Returns the concatenated equity array suitable for real Sharpe calculation.
    """
    if not eq_segments:
        return None
    parts = []
    scale = 1.0
    for seg in eq_segments:
        if seg is None or len(seg) < 2:
            continue
        # Normalise: segment starts at scale, apply segment's relative returns
        normed = seg / max(seg[0], 1e-10) * scale
        parts.append(normed[1:] if parts else normed)
        scale = normed[-1]  # next segment starts where this one ended
    if not parts:
        return None
    return np.concatenate(parts)


# =====================================================================
#  Result container
# =====================================================================

@dataclass
class RobustScanResult:
    """Full results from a robust scan across symbols/strategies."""
    per_symbol: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_combos: int = 0
    elapsed_seconds: float = 0.0
    # Which walk-forward windows produced these metrics.  ``role="selection"``
    # means the numbers must not be treated as final untouched OOS scores.
    wf_windows: Tuple[Tuple[float, float, float], ...] = ()
    role: str = "full"  # "selection" | "evaluation" | "full"
    eval_start_frac: Optional[float] = None
    # Bailey DSR trial count: actual parameter-grid evaluations across
    # windows and symbols.  ``0`` means DSR has not been deflated yet.
    n_trials: int = 0

    def best_per_symbol(self) -> Dict[str, dict]:
        out = {}
        for sym, strats in self.per_symbol.items():
            best_sn = max(strats, key=lambda sn: strats[sn].get("wf_score", -1e18))
            out[sym] = {"strategy": best_sn, **strats[best_sn]}
        return out


# =====================================================================
#  Main entry point
# =====================================================================

# A strategy whose equity fell below this before a window is evaluated on the
# window from a cold start: the kernel's 1 % equity floor would otherwise cap
# the losses it can show inside the window.
_WARM_BASE_FLOOR = 0.1


def _kernel_kwargs(costs: Dict[str, Any], funding=None) -> Dict[str, Any]:
    keys = ("sb", "ss", "cm", "lev", "dc", "dc_short", "sl", "pfrac", "sl_slip")
    kw: Dict[str, Any] = {k: costs.get(k, 0.0) for k in keys}
    if costs.get("funding_mode", "constant_unsigned") == "historical" and funding is None:
        raise ValueError(
            "funding_mode='historical' requires a per-bar funding array. "
            "crypto() does not charge a constant rate."
        )
    if funding is not None:
        arr = np.ascontiguousarray(funding, dtype=np.float64)
        scale = float(costs.get("funding_scale", 1.0))
        if scale != 1.0:
            arr = np.ascontiguousarray(arr * scale, dtype=np.float64)
        kw["funding"] = arr
    return kw


def _slice_kw(kernel_kw: Dict[str, Any], sl) -> Dict[str, Any]:
    if "funding" not in kernel_kw:
        return kernel_kw
    out = dict(kernel_kw)
    out["funding"] = kernel_kw["funding"][sl]
    return out


def _fresh_account_equity(eq, pos, c, o, start, kernel_kw):
    """Re-express a running strategy's equity from bar ``start`` as a fresh 1.0 account.

    Kernels size positions as ``pfrac * min(realised equity, 1)`` of the
    initial capital (``deploy`` in rust/src/kernels/helpers.rs), so P&L
    accumulated before the window would otherwise scale the window's
    returns. Every position episode's equity increments are rescaled to the
    size a fresh account would have used; a position carried into the window
    is valued as if opened at the previous close (long P&L is linear in the
    price and short P&L in its inverse, hence the two scale factors). Returns
    the curve for bars ``start - 1 .. len(eq) - 1``, starting at 1.0.
    """
    p = pos[start - 1:]
    inc = np.diff(eq[start - 1:])
    seg = np.ones(len(p))
    scale = 1.0
    if p[0] != 0:
        a = start - 1
        while a > 1 and pos[a - 1] == p[0]:
            a -= 1
        cm, prev_close = kernel_kw["cm"], c[start - 1]
        if p[0] > 0:
            ep = o[a] * kernel_kw["sb"]
            pnl = (prev_close * kernel_kw["ss"] * (1 - cm) / (ep * (1 + cm)) - 1) * kernel_kw["lev"]
        else:
            ep = o[a] * kernel_kw["ss"]
            pnl = (ep * (1 - cm) / (prev_close * kernel_kw["sb"] * (1 + cm)) - 1) * kernel_kw["lev"]
        # Invert eq = realised + pfrac * min(realised, 1) * pnl: funding paid
        # while the position was open has shrunk its size since entry.
        unit_pnl = kernel_kw["pfrac"] * max(pnl, -kernel_kw["sl"])
        realised = eq[start - 1] / (1.0 + unit_pnl)
        if realised > 1.0:
            realised = eq[start - 1] - unit_pnl
        size = max(min(realised, 1.0), 1e-12)
        scale = ep / (size * prev_close) if p[0] > 0 else prev_close / (size * ep)
    entries = np.flatnonzero((p[1:] != 0) & (p[1:] != p[:-1])) + 1
    edges = [1, *entries.tolist(), len(p)]
    for j in range(len(edges) - 1):
        lo, hi = edges[j], edges[j + 1]
        if j > 0:
            scale = min(seg[lo - 1], 1.0) / max(min(eq[start - 2 + lo], 1.0), 1e-12)
        seg[lo:hi] = seg[lo - 1] + scale * np.cumsum(inc[lo - 1:hi - 1])
    return np.maximum(seg, 0.01)


def _window_segment(sn, params, c, o, h, l, start, end, kernel_kw):
    """Evaluate bars ``[start, end)`` of a strategy that has run since bar 0.

    Indicators and any open position are carried in from all preceding bars
    (no look-ahead: only bars before ``end`` are passed to the kernel), but
    only the window's own bars count: returns ``(ret_pct, dd_pct, n_trades,
    equity)`` where ``equity`` is the window's curve as a fresh 1.0 account
    (see :func:`_fresh_account_equity`), starting on the bar before the
    window. A position still open at ``end`` is closed there and counted as
    a trade.
    """
    if end - start < 2:
        return 0.0, 0.0, 0, np.ones(2)
    _, _, _, eq, _, pos = eval_kernel_detailed(
        sn, params, c[:end], o[:end], h[:end], l[:end], **_slice_kw(kernel_kw, slice(0, end)))
    if start > 0 and eq[start - 1] >= _WARM_BASE_FLOOR:
        seg = _fresh_account_equity(eq, pos, c, o, start, kernel_kw)
        pos = pos[start - 1:]
    else:
        if start > 0:
            _, _, _, eq, _, pos = eval_kernel_detailed(
                sn, params, c[start:end], o[start:end], h[start:end], l[start:end],
                **_slice_kw(kernel_kw, slice(start, end)))
        seg = np.asarray(eq, dtype=np.float64)
    closes = int(np.count_nonzero((pos[:-1] != 0) & (pos[1:] != pos[:-1])))
    n_trades = closes + int(pos[-1] != 0)
    return (float(seg[-1]) - 1.0) * 100.0, _max_drawdown_pct(seg), n_trades, seg


def _robustness_one_path(kind, seed, sn, bp, c, o, h, l, blocks, kernel_kw,
                         mc_noise_std, bootstrap_block):
    """Return (%) of ``bp`` over ``blocks`` after perturbing the bars inside them.

    ``blocks`` are half-open bar ranges evaluated with :func:`_window_segment`;
    the bars before each block stay intact and only warm up the strategy.
    Block returns are compounded.
    """
    rng = np.random.default_rng(seed)
    growth = 1.0
    for s, e in blocks:
        if kind == "mc":
            pert = perturb_ohlc(c[s:e], o[s:e], h[s:e], l[s:e], mc_noise_std, rng)
        elif kind == "shuffle":
            pert = shuffle_ohlc(c[s:e], o[s:e], h[s:e], l[s:e], rng)
        else:
            pert = block_bootstrap_ohlc(c[s:e], o[s:e], h[s:e], l[s:e], bootstrap_block, rng)
        cw, ow, hw, lw = (np.concatenate((x[:s], p)) for x, p in zip((c, o, h, l), pert))
        kw = kernel_kw
        if "funding" in kernel_kw:
            # Funding is a cash flow, not a price: keep the original rates on
            # the unperturbed prefix and the block's own settlements.
            fr = kernel_kw["funding"]
            kw = dict(kernel_kw)
            kw["funding"] = np.concatenate((fr[:s], fr[s:e]))
        r, _, _, _ = _window_segment(sn, bp, cw, ow, hw, lw, s, len(cw), kw)
        growth *= 1.0 + r / 100.0
    return (growth - 1.0) * 100.0


def _batch_robustness(sn, bp, c, o, h, l, blocks, kernel_kw,
                      n_mc, n_shuffle, n_bootstrap,
                      mc_noise_std, bootstrap_block):
    """Run ALL robustness paths for one strategy in a single thread.

    Reduces ThreadPoolExecutor scheduling overhead from ~70 granular tasks
    per strategy to 1 batched task.  Returns (mc_rets, shuf_rets, boot_rets).
    """
    def run(kind, seed0, n_paths):
        return [_robustness_one_path(kind, seed0 + i, sn, bp, c, o, h, l, blocks, kernel_kw,
                                     mc_noise_std, bootstrap_block)
                for i in range(n_paths)]
    return (run("mc", 42000, n_mc), run("shuffle", 50000, n_shuffle),
            run("bootstrap", 60000, n_bootstrap))


def _process_one_symbol(
    sym: str,
    D: Dict[str, np.ndarray],
    config: BacktestConfig,
    strat_names: List[str],
    windows: List[Tuple[float, float, float]],
    costs: Dict[str, Any],
    scan_kwargs: Dict[str, Any],
    param_grids: Optional[Dict[str, List[tuple]]],
    embargo: int,
    n_mc_paths: int,
    mc_noise_std: float,
    n_shuffle_paths: int,
    n_bootstrap_paths: int,
    bootstrap_block: int,
    rob_workers: int,
    numba_threads: int = 0,
) -> Tuple[Dict[str, Any], int]:
    """Process a single symbol through the full WF + robustness pipeline.

    Returns ``(sym_results, total_combos)``."""
    c, o, h, l = D["c"], D["o"], D["h"], D["l"]
    n = len(c)
    kernel_kw = _kernel_kwargs(costs, D.get("funding"))

    grids = param_grids if param_grids is not None else DEFAULT_PARAM_GRIDS

    _needed: set = set()
    for _sn in strat_names:
        _needed |= INDICATOR_DEPS.get(_sn, frozenset())

    _nw = _extract_needed_windows(grids, strat_names)
    full_mas = precompute_sparse_ma(c, _nw["ma"]) if "mas" in _needed and len(_nw["ma"]) else None
    full_emas = precompute_sparse_ema(c, _nw["ema"]) if "emas" in _needed and len(_nw["ema"]) else None
    full_rsis = precompute_sparse_rsi(c, _nw["rsi"]) if "rsis" in _needed and len(_nw["rsi"]) else None
    full_atr10 = _atr(h, l, c, 10) if "atr" in _needed else None
    full_atr14 = _atr(h, l, c, 14) if "atr" in _needed else None
    full_atr20 = _atr(h, l, c, 20) if "atr" in _needed else None
    full_rmax_h = precompute_sparse_rolling_max(h, _nw["rmax"]) if "rmax_h" in _needed and len(_nw["rmax"]) else None
    full_rmin_l = precompute_sparse_rolling_min(l, _nw["rmin"]) if "rmin_l" in _needed and len(_nw["rmin"]) else None
    full_stds = precompute_sparse_rolling_std(c, _nw["std"]) if "stds" in _needed and len(_nw["std"]) else None
    full_vols = precompute_sparse_rolling_vol(c, _nw["vol"]) if "vols" in _needed and len(_nw["vol"]) else None
    full_up = precompute_up_prefix(c) if "up_prefix" in _needed else None

    best_params_last: Dict[str, Any] = {sn: None for sn in strat_names}
    wfe_vals: Dict[str, list] = {sn: [] for sn in strat_names}
    gap_vals: Dict[str, list] = {sn: [] for sn in strat_names}
    oos_ret_vals: Dict[str, list] = {sn: [] for sn in strat_names}
    oos_dd_vals: Dict[str, list] = {sn: [] for sn in strat_names}
    oos_nt_vals: Dict[str, list] = {sn: [] for sn in strat_names}
    oos_eq_segments: Dict[str, list] = {sn: [] for sn in strat_names}  # equity curve segments

    total_combos = 0
    oos_total_bars = 0
    last_test = (0, 0)
    n_windows = len(windows)
    for wi, (tr_pct, va_pct, te_pct) in enumerate(windows):
        tr_end = int(n * tr_pct)
        va_start = min(tr_end + embargo, int(n * va_pct))
        va_end = int(n * va_pct)
        te_end = min(int(n * te_pct), n)
        if va_end > te_end:
            va_end = te_end
        if va_start >= va_end:
            va_start = va_end
        oos_total_bars += te_end - va_end
        last_test = (va_end, te_end)

        c_tr, o_tr = c[:tr_end], o[:tr_end]
        h_tr, l_tr = h[:tr_end], l[:tr_end]

        train_results = scan_all_kernels(
            c_tr, o_tr, h_tr, l_tr, config,
            funding=None if D.get("funding") is None else D["funding"][:tr_end],
            mas=full_mas[:, :tr_end] if full_mas is not None else None,
            emas=full_emas[:, :tr_end] if full_emas is not None else None,
            rsis=full_rsis[:, :tr_end] if full_rsis is not None else None,
            atr10=full_atr10[:tr_end] if full_atr10 is not None else None,
            atr14=full_atr14[:tr_end] if full_atr14 is not None else None,
            atr20=full_atr20[:tr_end] if full_atr20 is not None else None,
            rmax_h=full_rmax_h[:, :tr_end] if full_rmax_h is not None else None,
            rmin_l=full_rmin_l[:, :tr_end] if full_rmin_l is not None else None,
            stds=full_stds[:, :tr_end] if full_stds is not None else None,
            vols=full_vols[:, :tr_end] if full_vols is not None else None,
            up_prefix=full_up[:tr_end] if full_up is not None else None,
            **scan_kwargs,
        )

        for sn in strat_names:
            if sn not in train_results:
                continue
            res = train_results[sn]
            total_combos += res["cnt"]

            # Validation and test windows see the strategy as if it had run
            # since the first bar (warm indicators, open positions carried
            # in); only in-window bars count towards their metrics.
            va_r, _, _, _ = _window_segment(
                sn, res["params"], c, o, h, l, va_start, va_end, kernel_kw)
            te_r, te_d, te_nt, te_eq = _window_segment(
                sn, res["params"], c, o, h, l, va_end, te_end, kernel_kw)

            tr_r = res["ret"]
            if tr_r > 20.0 and va_r < -tr_r * 0.5:
                te_r = 0.0; te_d = 0.0; te_nt = 0
                te_eq = np.ones_like(te_eq)  # flat equity for zeroed-out windows

            wfe_vals[sn].append(te_r)
            gap_vals[sn].append(abs(va_r - te_r))
            oos_ret_vals[sn].append(te_r)
            oos_dd_vals[sn].append(te_d)
            oos_nt_vals[sn].append(te_nt)
            oos_eq_segments[sn].append(te_eq)
            if wi == n_windows - 1:
                best_params_last[sn] = res["params"]

    # --- Assemble per-strategy metrics ---
    sym_results: Dict[str, Any] = {}

    bpy = costs.get("bars_per_year", 252.0)
    evaluated = [sn for sn in strat_names if oos_ret_vals[sn]]
    stitched_eqs = {sn: stitch_equity_curves(oos_eq_segments[sn]) for sn in evaluated}
    # Provisional DSR uses this symbol's strategy Sharpes; ``run_robust_scan``
    # recomputes with the full grid trial count after every symbol finishes.
    trial_sharpes = [_sharpe_moments(_bar_returns(eq), bpy)[0]
                     for eq in stitched_eqs.values() if eq is not None and len(eq) > 30]
    sr_variance = float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else None

    wf_scores: Dict[str, float] = {}
    for sn in evaluated:
        r, d, nt = stitched_oos_metrics(oos_ret_vals[sn], oos_dd_vals[sn], oos_nt_vals[sn],
                                        equity_segments=oos_eq_segments[sn])
        sc, ann_r, shrp, dsr_p = robust_score(
            r, d, nt, oos_total_bars, n_trials=max(total_combos, 1), bars_per_year=bpy,
            equity=stitched_eqs[sn], sr_variance=sr_variance)
        n_obs, skew, kurt = oos_total_bars, 0.0, 3.0
        eq = stitched_eqs[sn]
        if eq is not None and len(eq) > 30:
            _sh, skew, kurt = _sharpe_moments(_bar_returns(eq), bpy)
            n_obs = len(eq) - 1
        wf_scores[sn] = sc
        sym_results[sn] = {
            "params": best_params_last[sn],
            "wfe_mean": float(np.mean(wfe_vals[sn])) if wfe_vals[sn] else 0.0,
            "gen_gap_mean": float(np.mean(gap_vals[sn])) if gap_vals[sn] else 0.0,
            "oos_ret": r, "oos_dd": d, "oos_trades": nt,
            "ann_ret": ann_r, "sharpe": shrp, "dsr_p": dsr_p, "wf_score": sc,
            "n_trials": max(total_combos, 1),
            "mc_mean": 0.0, "mc_std": 0.0, "mc_pct_positive": 0.0,
            "shuffle_mean": 0.0, "bootstrap_mean": 0.0,
            "_dsr_n_obs": int(n_obs), "_dsr_skew": float(skew), "_dsr_kurt": float(kurt),
        }

    if wf_scores:
        score_threshold = np.median(list(wf_scores.values()))
    else:
        score_threshold = -1e18

    rob_strats = []
    for sn in strat_names:
        bp = best_params_last.get(sn)
        if bp is None or last_test[1] - last_test[0] <= 30:
            continue
        if wf_scores.get(sn, -1e18) < score_threshold:
            continue
        rob_strats.append((sn, bp))

    if rob_strats:
        mc_all: Dict[str, list] = {}
        shuf_all: Dict[str, list] = {}
        boot_all: Dict[str, list] = {}

        with ThreadPoolExecutor(max_workers=rob_workers) as pool:
            futures = {}
            for sn, bp in rob_strats:
                fut = pool.submit(
                    _batch_robustness, sn, bp, c, o, h, l, [last_test], kernel_kw,
                    n_mc_paths, n_shuffle_paths, n_bootstrap_paths,
                    mc_noise_std, bootstrap_block,
                )
                futures[fut] = sn
            for fut in as_completed(futures):
                sn = futures[fut]
                mc_rets, shuf_rets, boot_rets = fut.result()
                mc_all[sn] = mc_rets
                shuf_all[sn] = shuf_rets
                boot_all[sn] = boot_rets

        for sn, _bp in rob_strats:
            if sn not in sym_results:
                continue
            mc = mc_all.get(sn, [])
            shuf = shuf_all.get(sn, [])
            boot = boot_all.get(sn, [])
            sym_results[sn]["mc_mean"] = float(np.mean(mc)) if mc else 0.0
            sym_results[sn]["mc_std"] = float(np.std(mc, ddof=1)) if len(mc) > 1 else 0.0
            sym_results[sn]["mc_pct_positive"] = sum(1 for x in mc if x > 0) / max(1, len(mc))
            sym_results[sn]["shuffle_mean"] = float(np.mean(shuf)) if shuf else 0.0
            sym_results[sn]["bootstrap_mean"] = float(np.mean(boot)) if boot else 0.0

    return sym_results, total_combos


def _process_one_symbol_mp(args):
    """Top-level wrapper for ProcessPoolExecutor (must be picklable).

    Clears forked-parent caches to prevent id() key collisions."""
    _clear_caches()
    return _process_one_symbol(*args)


def run_robust_scan(
    symbols: List[str],
    data: Dict[str, Dict[str, np.ndarray]],
    config: BacktestConfig,
    *,
    param_grids: Optional[Dict[str, List[tuple]]] = None,
    strategies: Optional[List[str]] = None,
    wf_windows: Optional[List[Tuple[float, float, float]]] = None,
    embargo: int = DEFAULT_EMBARGO,
    n_mc_paths: int = 30,
    mc_noise_std: float = 0.002,
    n_shuffle_paths: int = 20,
    n_bootstrap_paths: int = 20,
    bootstrap_block: int = 20,
    n_robustness_threads: Optional[int] = None,
    parallel_symbols: Optional[str] = None,
    role: str = "full",
    eval_start_frac: Optional[float] = None,
) -> RobustScanResult:
    """
    The correct way to search for optimal parameters with anti-overfitting.

    Parameter search happens ONLY inside walk-forward training windows.
    All robustness checks (MC/Shuffle/Bootstrap) run on OOS data only.

    Args:
        symbols: list of symbol keys present in *data*.
        data: {sym: {"c": np.ndarray, "o": ..., "h": ..., "l": ...}}.
        config: BacktestConfig with costs, leverage, stop-loss.
        param_grids: Custom parameter grids per strategy.
        strategies: subset of KERNEL_NAMES (default: all 18).
        wf_windows: walk-forward train/val/test fraction triples.
            Pass ``SelectionEvalSplit.selection_windows`` when this scan
            feeds Phase-2 selection so metrics never cover the final
            evaluation holdout (see :func:`split_selection_eval_windows`).
        embargo: purge gap in bars between train/val/test.
        n_mc_paths: Monte Carlo perturbation paths (on OOS only).
        mc_noise_std: noise standard deviation for MC perturbation.
        n_shuffle_paths: OHLC shuffle paths (on OOS only).
        n_bootstrap_paths: block bootstrap paths (on OOS only).
        bootstrap_block: block size for bootstrap.
        n_robustness_threads: threads for parallel robustness checks.
                              Default: min(8, cpu_count).
        parallel_symbols: ``"auto"`` (default), ``"serial"``, or
                          ``"process"``.  When ``"auto"``, process-level
                          symbol parallelism is enabled when symbols >=
                          CPU cores.
        role: ``"selection"`` / ``"evaluation"`` / ``"full"`` — recorded on
            the result so callers cannot confuse selection metrics with
            final scores.
        eval_start_frac: optional cut recorded alongside ``role``.

    Returns:
        RobustScanResult with per-symbol, per-strategy results.
    """
    import time
    from concurrent.futures import ProcessPoolExecutor as _PPE

    if role not in ("full", "selection", "evaluation"):
        raise ValueError(f"role must be full|selection|evaluation, got {role!r}")

    strat_names = strategies or KERNEL_NAMES
    windows = list(wf_windows) if wf_windows is not None else list(DEFAULT_WF_WINDOWS)
    if not windows:
        raise ValueError("wf_windows must be non-empty (fail-closed)")
    costs = config_to_kernel_costs(config)

    _tc = optimal_thread_config()
    rob_workers = n_robustness_threads or _tc["robustness_workers"]

    scan_kwargs: Dict[str, Any] = {}
    if param_grids is not None:
        scan_kwargs["param_grids"] = param_grids
    if strategies is not None:
        scan_kwargs["strategies"] = strategies

    valid_syms = [s for s in symbols if s in data and len(data[s].get("c", [])) >= 100]
    for sym in valid_syms:
        validate_ohlc(data[sym]["c"], data[sym]["o"], data[sym]["h"], data[sym]["l"])

    n_symbols = len(valid_syms)
    n_cores = os.cpu_count() or 4

    if parallel_symbols is None or parallel_symbols == "auto":
        use_process = n_symbols >= max(2 * n_cores, 8)
    elif parallel_symbols == "process":
        use_process = n_symbols >= 2
    else:
        use_process = False

    result = RobustScanResult()
    total_combos = 0
    t0 = time.time()

    if use_process:
        n_workers = max(2, n_cores // 2)
        threads_per = max(1, n_cores // n_workers)
        logger.info("[WF] Parallel mode: %d workers × %d prange threads (%d symbols)",
                    n_workers, threads_per, n_symbols)

        worker_args = []
        for sym in valid_syms:
            worker_args.append((
                sym, data[sym], config, strat_names, windows, costs,
                scan_kwargs, param_grids, embargo,
                n_mc_paths, mc_noise_std, n_shuffle_paths,
                n_bootstrap_paths, bootstrap_block,
                1,              # robustness serial inside each worker
                threads_per,    # threads per worker
            ))

        completed = 0
        failed: List[str] = []
        with _PPE(max_workers=n_workers) as pool:
            future_to_sym = {}
            for args in worker_args:
                fut = pool.submit(_process_one_symbol_mp, args)
                future_to_sym[fut] = args[0]

            for fut in as_completed(future_to_sym):
                sym = future_to_sym[fut]
                completed += 1
                try:
                    sym_results, sym_combos = fut.result()
                    result.per_symbol[sym] = sym_results
                    total_combos += sym_combos
                except Exception as exc:
                    logger.error("[WF] Symbol %s failed: %s", sym, exc)
                    failed.append(sym)

                if completed % max(1, n_symbols // 20) == 0 or completed == n_symbols:
                    elapsed = time.time() - t0
                    eta = elapsed / completed * (n_symbols - completed) if completed else 0
                    logger.info("[WF] Progress: %d/%d (%.0f%%) — %.1fs elapsed, ETA %.0fs",
                                completed, n_symbols, completed / n_symbols * 100, elapsed, eta)

        if failed:
            logger.warning("[WF] %d symbols failed: %s", len(failed), ", ".join(failed))
    else:
        import gc as _gc
        logger.info("[WF] Serial mode: %d symbols", n_symbols)
        for sym_idx, sym in enumerate(valid_syms):
            logger.info("[WF] Symbol %d/%d: %s (%d bars)",
                        sym_idx + 1, n_symbols, sym, len(data[sym]["c"]))
            try:
                sym_results, sym_combos = _process_one_symbol(
                    sym, data[sym], config, strat_names, windows, costs,
                    scan_kwargs, param_grids, embargo,
                    n_mc_paths, mc_noise_std, n_shuffle_paths,
                    n_bootstrap_paths, bootstrap_block, rob_workers,
                )
                result.per_symbol[sym] = sym_results
                total_combos += sym_combos
            except Exception as exc:
                logger.error("[WF] Symbol %s failed: %s", sym, exc)
            if sym_idx % 5 == 4:
                _gc.collect()

    result.total_combos = total_combos
    result.elapsed_seconds = time.time() - t0
    result.wf_windows = tuple(windows)
    result.role = role
    result.eval_start_frac = eval_start_frac
    planned = planned_grid_trials(strat_names, param_grids, len(windows), n_symbols)
    result.n_trials = max(int(total_combos), planned, 1)
    recompute_grid_dsr(result.per_symbol, result.n_trials, costs.get("bars_per_year", 252.0))
    logger.info("[WF] DSR n_trials=%d (grid evaluations across %d windows × %d symbols)",
                result.n_trials, len(windows), n_symbols)
    return result


# =====================================================================
#  CPCV — Combinatorial Purged Cross-Validation (de Prado)
# =====================================================================

def cpcv_splits(
    n_bars: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo: int = 5,
) -> List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """Generate purged CPCV splits.

    Divides ``n_bars`` into ``n_groups`` contiguous blocks, then forms
    C(n_groups, n_test_groups) train/test splits.  Training observations
    adjacent to test boundaries are purged by ``embargo`` bars.

    Returns list of ``(train_ranges, test_ranges)`` where each range is
    ``(start, end)`` as a half-open interval.
    """
    group_size = n_bars // n_groups
    groups: List[Tuple[int, int]] = []
    for i in range(n_groups):
        start = i * group_size
        end = (i + 1) * group_size if i < n_groups - 1 else n_bars
        groups.append((start, end))

    splits: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = []
    for test_combo in combinations(range(n_groups), n_test_groups):
        test_set = set(test_combo)
        train_ranges: List[Tuple[int, int]] = []
        test_ranges: List[Tuple[int, int]] = []

        for gi in range(n_groups):
            if gi in test_set:
                test_ranges.append(groups[gi])
            else:
                train_ranges.append(groups[gi])

        purged_train: List[Tuple[int, int]] = []
        for tr_s, tr_e in train_ranges:
            for te_s, te_e in test_ranges:
                if tr_e > te_s - embargo and tr_e <= te_s:
                    tr_e = max(tr_s, te_s - embargo)
                if tr_s >= te_e and tr_s < te_e + embargo:
                    tr_s = min(tr_e, te_e + embargo)
            if tr_s < tr_e:
                purged_train.append((tr_s, tr_e))

        splits.append((purged_train, test_ranges))
    return splits


@dataclass
class CPCVResult:
    """Results from Combinatorial Purged Cross-Validation."""
    per_symbol: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_combos: int = 0
    n_splits: int = 0
    elapsed_seconds: float = 0.0
    n_trials: int = 0

    def best_per_symbol(self) -> Dict[str, dict]:
        out = {}
        for sym, strats in self.per_symbol.items():
            best_sn = max(strats, key=lambda sn: strats[sn].get("cpcv_score", -1e18))
            out[sym] = {"strategy": best_sn, **strats[best_sn]}
        return out


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge adjacent half-open ranges into contiguous blocks."""
    merged: List[Tuple[int, int]] = []
    for s, e in sorted(ranges):
        if merged and merged[-1][1] == s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def _concat_ohlc_continuous(c, o, h, l, ranges: List[Tuple[int, int]]):
    """Concatenate OHLC ranges without price jumps at the junctions.

    Each later range is rescaled so that its first bar moves from the
    previous range's last close by its own one-bar return (``c[s] / c[s-1]``)
    instead of by the cumulative return of the bars removed in between,
    which would hand the held-out period's move to the optimiser.
    """
    ranges = _merge_ranges(ranges)
    parts: List[Tuple[np.ndarray, ...]] = []
    last_close = None
    for s, e in ranges:
        scale = 1.0 if last_close is None or s == 0 else last_close / c[s - 1]
        parts.append(tuple(x[s:e] * scale for x in (c, o, h, l)))
        last_close = parts[-1][0][-1]
    if not parts:
        return tuple(np.empty(0, dtype=np.float64) for _ in range(4))
    return tuple(np.ascontiguousarray(np.concatenate(cols)) for cols in zip(*parts))


def run_cpcv_scan(
    symbols: List[str],
    data: Dict[str, Dict[str, np.ndarray]],
    config: BacktestConfig,
    *,
    param_grids: Optional[Dict[str, List[tuple]]] = None,
    strategies: Optional[List[str]] = None,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo: int = DEFAULT_EMBARGO,
    n_mc_paths: int = 10,
    mc_noise_std: float = 0.002,
    n_robustness_threads: Optional[int] = None,
    end_frac: Optional[float] = None,
) -> CPCVResult:
    """Combinatorial Purged Cross-Validation scan.

    Uses *all* (optionally truncated) data in both train and test roles
    across C(n_groups, n_test_groups) splits.  Per-strategy OOS returns are
    averaged over all splits, giving a far more reliable performance
    estimate.

    Training ranges are joined without price jumps at the junctions (see
    :func:`_concat_ohlc_continuous`). Each contiguous test block is
    evaluated separately as a window of the strategy running on all bars
    before it (:func:`_window_segment`), and a split's blocks are
    compounded. Per strategy:

    * ``oos_ret_mean`` / ``oos_ret_std`` / ``oos_dd_mean``: mean and std of
      the split OOS returns (%) and mean split drawdown (%), measured on the
      split's test bars only.
    * ``ann_ret``: ``oos_ret_mean`` annualised over the mean split test
      length (not the full history).
    * ``sharpe``: annualised Sharpe of the pooled per-bar test returns of
      all splits; ``dsr_p`` deflates it over the strategies scanned, with
      the number of distinct test bars as the sample length.
    * ``oos_trades_total``: trades summed over splits (each bar is a test
      bar in ``C(n_groups - 1, n_test_groups - 1)`` splits).

    Args:
        symbols:        Symbol keys present in *data*.
        data:           ``{sym: {"c": np.ndarray, "o": ..., "h": ..., "l": ...}}``.
        config:         BacktestConfig.
        param_grids:    Custom grids per strategy (or None for defaults).
        strategies:     Subset of KERNEL_NAMES (default: all 18).
        n_groups:       Number of contiguous blocks to split data into.
        n_test_groups:  How many blocks to hold out per split.
        embargo:        Purge gap between train/test boundaries.
        n_mc_paths:     MC paths on OOS per split (lightweight sanity check).
        mc_noise_std:   Noise std for MC perturbation.
        n_robustness_threads: threads for parallel MC checks.
        end_frac:       If set, truncate every series to ``[:int(n*end_frac)]``
            before forming groups so CPCV selection never observes a later
            evaluation holdout (pair with
            :func:`split_selection_eval_windows`).

    Returns:
        CPCVResult with per-strategy averaged OOS metrics.
    """
    import time

    if end_frac is not None:
        data = truncate_data_to_frac(data, end_frac)

    strat_names = strategies or KERNEL_NAMES
    costs = config_to_kernel_costs(config)
    bpy = costs.get("bars_per_year", 252.0)

    _tc = optimal_thread_config()
    rob_workers = n_robustness_threads or _tc["robustness_workers"]

    scan_kwargs: Dict[str, Any] = {}
    if param_grids is not None:
        scan_kwargs["param_grids"] = param_grids
    if strategies is not None:
        scan_kwargs["strategies"] = strategies

    result = CPCVResult()
    total_combos = 0
    t0 = time.time()

    n_symbols = sum(1 for s in symbols if s in data)
    for sym_idx, sym in enumerate(symbols):
        if sym not in data:
            continue
        D = data[sym]
        c, o, h, l = D["c"], D["o"], D["h"], D["l"]
        n = len(c)
        if n < 100:
            continue
        validate_ohlc(c, o, h, l)
        kernel_kw = _kernel_kwargs(costs, D.get("funding"))

        splits = cpcv_splits(n, n_groups, n_test_groups, embargo)
        result.n_splits = len(splits)

        logger.info("[CPCV] Symbol %d/%d: %s (%d bars, %d splits)",
                    sym_idx + 1, n_symbols, sym, n, len(splits))

        oos_rets: Dict[str, List[float]] = {sn: [] for sn in strat_names}
        oos_dds: Dict[str, List[float]] = {sn: [] for sn in strat_names}
        oos_nts: Dict[str, List[int]] = {sn: [] for sn in strat_names}
        oos_bar_rets: Dict[str, List[np.ndarray]] = {sn: [] for sn in strat_names}
        best_params_all: Dict[str, Any] = {sn: None for sn in strat_names}
        mc_tasks_deferred: List[Tuple[str, Any, List[Tuple[int, int]], int]] = []
        test_bar_mask = np.zeros(n, dtype=bool)
        split_test_bars: List[int] = []

        for si, (train_ranges, test_ranges) in enumerate(splits):
            logger.info("  [%s] CPCV split %d/%d", sym, si + 1, len(splits))
            c_tr, o_tr, h_tr, l_tr = _concat_ohlc_continuous(c, o, h, l, train_ranges)

            if len(c_tr) < 60:
                continue

            funding_tr = None
            if D.get("funding") is not None:
                funding_tr = np.concatenate([D["funding"][s:e] for s, e in _merge_ranges(train_ranges)])
            train_results = scan_all_kernels(
                c_tr, o_tr, h_tr, l_tr, config, funding=funding_tr, **scan_kwargs,
            )

            blocks = _merge_ranges(test_ranges)
            n_test = sum(e - s for s, e in blocks)
            if n_test < 30:
                continue
            split_test_bars.append(n_test)
            for s, e in blocks:
                test_bar_mask[s:e] = True

            for sn in strat_names:
                if sn not in train_results:
                    continue
                res = train_results[sn]
                total_combos += res["cnt"]
                bp = res["params"]
                if bp is None:
                    continue
                best_params_all[sn] = bp

                segs, te_nt = [], 0
                for s, e in blocks:
                    _, _, nt, seg = _window_segment(sn, bp, c, o, h, l, s, e, kernel_kw)
                    segs.append(seg)
                    te_nt += nt
                split_eq = stitch_equity_curves(segs)
                oos_rets[sn].append((split_eq[-1] / split_eq[0] - 1.0) * 100.0)
                oos_dds[sn].append(_max_drawdown_pct(split_eq))
                oos_nts[sn].append(te_nt)
                oos_bar_rets[sn].append(_bar_returns(split_eq))

                if n_mc_paths > 0:
                    mc_tasks_deferred.append((sn, bp, blocks, si))

        # --- Batch MC checks across all splits with ThreadPoolExecutor ---
        mc_rets_all: Dict[str, List[float]] = {sn: [] for sn in strat_names}
        if mc_tasks_deferred:
            logger.info("  [%s] CPCV MC robustness: %d tasks, %d workers",
                        sym, len(mc_tasks_deferred) * n_mc_paths, rob_workers)
            with ThreadPoolExecutor(max_workers=rob_workers) as pool:
                futures = []
                for sn, bp, blocks, si in mc_tasks_deferred:
                    for mi in range(n_mc_paths):
                        fut = pool.submit(
                            _robustness_one_path, "mc", 42000 + si * 1000 + mi, sn, bp,
                            c, o, h, l, blocks, kernel_kw, mc_noise_std, 20,
                        )
                        futures.append((fut, sn))
                for fut, sn in futures:
                    mc_rets_all[sn].append(fut.result())

        evaluated = [sn for sn in strat_names if oos_rets[sn]]
        pooled = {sn: np.concatenate(oos_bar_rets[sn]) for sn in evaluated}
        moments = {sn: _sharpe_moments(pooled[sn], bpy) for sn in evaluated}
        n_distinct_test_bars = int(test_bar_mask.sum())
        test_years = max(0.1, float(np.mean(split_test_bars)) / bpy) if split_test_bars else 0.1

        sym_results: Dict[str, Any] = {}
        for sn in evaluated:
            avg_ret = float(np.mean(oos_rets[sn]))
            avg_dd = float(np.mean(oos_dds[sn]))
            total_nt = sum(oos_nts[sn])
            pct_pos = sum(1 for r in oos_rets[sn] if r > 0) / len(oos_rets[sn])

            growth = 1.0 + avg_ret / 100.0
            ann_r = (growth ** (1.0 / test_years) - 1.0) * 100.0 if growth > 0 else -100.0
            if total_nt < 3:
                shrp, skew, kurt = 0.0, 0.0, 3.0
            else:
                shrp, skew, kurt = moments[sn]
            dsr_p = 0.0
            cpcv_score = shrp * pct_pos

            mc_vals = mc_rets_all[sn]
            n_obs = int(len(pooled[sn])) if sn in pooled else n_distinct_test_bars
            sym_results[sn] = {
                "params": best_params_all[sn],
                "oos_ret_mean": avg_ret,
                "oos_ret_std": float(np.std(oos_rets[sn], ddof=1)) if len(oos_rets[sn]) > 1 else 0.0,
                "oos_dd_mean": avg_dd,
                "oos_trades_total": total_nt,
                "pct_splits_positive": pct_pos,
                "ann_ret": ann_r,
                "sharpe": shrp,
                "dsr_p": dsr_p,
                "cpcv_score": cpcv_score,
                "n_splits_evaluated": len(oos_rets[sn]),
                "mc_mean": float(np.mean(mc_vals)) if mc_vals else 0.0,
                "mc_pct_positive": (
                    sum(1 for x in mc_vals if x > 0) / max(1, len(mc_vals))
                ),
                "_dsr_n_obs": n_obs, "_dsr_skew": float(skew), "_dsr_kurt": float(kurt),
            }

        result.per_symbol[sym] = sym_results

    result.total_combos = total_combos
    result.elapsed_seconds = time.time() - t0
    n_cpcv_symbols = max(1, len(result.per_symbol))
    planned = planned_grid_trials(
        strat_names, param_grids, max(result.n_splits, 1), n_cpcv_symbols,
    )
    result.n_trials = max(int(total_combos), planned, 1)
    recompute_grid_dsr(
        result.per_symbol, result.n_trials, bpy,
        trades_key="oos_trades_total", score_key="cpcv_score",
    )
    return result

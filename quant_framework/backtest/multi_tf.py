"""Multi-timeframe fusion backtest — extracted from __init__.py."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from .kernels import (
    _equity_from_fused_positions,
    config_to_kernel_costs,
    eval_kernel_targets,
)
from .config import (
    BacktestConfig,
    _BARS_PER_DAY_CRYPTO,
    _BARS_PER_DAY_STOCK,
    _BARS_PER_YEAR_CRYPTO,
    _BARS_PER_YEAR_STOCK,
)
from .robust_scan import (
    DEFAULT_WF_WINDOWS,
    perturb_ohlc,
    stitch_equity_curves,
    stitched_oos_metrics,
    deflated_sharpe,
)


FUSION_MODES = ("trend_filter", "consensus", "primary")

_INTERVAL_RANK = {"1m": 0, "5m": 1, "15m": 2, "1h": 3, "4h": 4, "1d": 5, "1w": 6}


@dataclass
class MultiTFBacktestResult:
    """Result from a multi-timeframe fusion backtest."""
    mode: str
    tf_strategies: Dict[str, str]
    tf_params: Dict[str, tuple]
    ret_pct: float
    max_dd_pct: float
    n_trades: int
    sharpe: float
    sortino: float
    calmar: float
    equity: Optional[np.ndarray] = field(default=None, repr=False)
    daily_returns: Optional[np.ndarray] = field(default=None, repr=False)
    tf_positions: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)
    fused_positions: Optional[np.ndarray] = field(default=None, repr=False)
    finest_interval: str = ""

    def __repr__(self) -> str:
        strats = " | ".join(f"{iv}:{s}" for iv, s in sorted(
            self.tf_strategies.items(), key=lambda x: _INTERVAL_RANK.get(x[0], 99)))
        return (
            f"MultiTFBacktestResult[{self.mode}]({strats}: "
            f"ret={self.ret_pct:+.2f}% dd={self.max_dd_pct:.2f}% "
            f"sharpe={self.sharpe:.2f} trades={self.n_trades})"
        )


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


def _extract_timestamps(data) -> np.ndarray:
    """Extract unix timestamps from data (DataFrame or dict)."""
    if isinstance(data, pd.DataFrame):
        if hasattr(data.index, 'to_pydatetime'):
            try:
                ts = data.index.astype(np.int64) // 10**9
                return ts.values.astype(np.float64)
            except Exception:
                pass
        for col in ("timestamp", "date", "datetime", "time"):
            if col in data.columns:
                ts = pd.to_datetime(data[col]).astype(np.int64) // 10**9
                return ts.values.astype(np.float64)
        return np.arange(len(data), dtype=np.float64)
    if isinstance(data, dict):
        if "timestamps" in data:
            return np.asarray(data["timestamps"], dtype=np.float64)
        return np.arange(len(data.get("c", [])), dtype=np.float64)
    raise TypeError(f"Cannot extract timestamps from {type(data)}")


def _bar_close_times(ts: np.ndarray) -> np.ndarray:
    """Close time of each bar: its (open) timestamp plus the typical bar spacing."""
    ts = np.asarray(ts, dtype=np.float64)
    if len(ts) < 2:
        return ts.copy()
    return ts + float(np.median(np.diff(ts)))


def _config_for_interval(config: BacktestConfig, interval: str) -> BacktestConfig:
    """``config`` re-targeted to ``interval`` (bar counts follow); costs and
    risk settings are kept."""
    if config.interval == interval:
        return config
    crypto = str(config.asset_class).startswith("crypto")
    bpy = (_BARS_PER_YEAR_CRYPTO if crypto else _BARS_PER_YEAR_STOCK).get(interval, config.bars_per_year)
    bpd = (_BARS_PER_DAY_CRYPTO if crypto else _BARS_PER_DAY_STOCK).get(interval, config.bars_per_day)
    return dataclasses.replace(
        config, interval=interval, bars_per_year=float(bpy), bars_per_day=float(bpd),
    )


def _fine_funding(data) -> Optional[np.ndarray]:
    if isinstance(data, pd.DataFrame) and "funding_rate" in data.columns:
        return np.ascontiguousarray(data["funding_rate"].values, dtype=np.float64)
    if isinstance(data, dict) and data.get("funding") is not None:
        return np.ascontiguousarray(data["funding"], dtype=np.float64)
    return None


def _tf_targets(strat_name: str, params: tuple, ohlc: Tuple[np.ndarray, ...],
                config: BacktestConfig, funding=None) -> np.ndarray:
    """Kernel targets of one timeframe: decided at each of its bar closes."""
    c, o, h, l = ohlc
    k = config_to_kernel_costs(config)
    return np.asarray(eval_kernel_targets(
        strat_name, params, c, o, h, l,
        k["sb"], k["ss"], k["cm"], k["lev"], k["dc"],
        dc_short=k.get("dc_short", 0.0), sl=k["sl"], pfrac=k["pfrac"], sl_slip=k["sl_slip"],
        funding=funding,
    ), dtype=np.int64)


def _forward_fill_to_grid(fine_ts: np.ndarray, coarse_ts: np.ndarray,
                          coarse_pos: np.ndarray) -> np.ndarray:
    """For each fine time, the value of the latest coarse time at or before it.

    Callers pass bar *close* times on both sides, so a coarse target reaches
    only the fine bars that close at or after the coarse bar's close.
    """
    if len(coarse_ts) == 0 or len(coarse_pos) == 0:
        return np.zeros(len(fine_ts), dtype=np.int64)
    indices = np.searchsorted(coarse_ts, fine_ts, side="right") - 1
    indices = np.clip(indices, 0, len(coarse_pos) - 1)
    result = coarse_pos[indices]
    mask = fine_ts < coarse_ts[0]
    if np.any(mask):
        result = result.copy()
        result[mask] = 0
    return result.astype(np.int64)


def _fuse_trend_filter_njit(trend: np.ndarray, entry: np.ndarray) -> np.ndarray:
    n = len(trend)
    fused = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if trend[i] > 0 and entry[i] > 0:
            fused[i] = 1
        elif trend[i] < 0 and entry[i] < 0:
            fused[i] = -1
    return fused


def _fuse_trend_filter(tf_positions_aligned: Dict[str, np.ndarray],
                       sorted_intervals: List[str]) -> np.ndarray:
    trend = tf_positions_aligned[sorted_intervals[-1]]
    entry = tf_positions_aligned[sorted_intervals[0]]
    return _fuse_trend_filter_njit(trend, entry)


def _fuse_consensus_njit(arrays_2d: np.ndarray, threshold: float) -> np.ndarray:
    k = arrays_2d.shape[0]
    n = arrays_2d.shape[1]
    fused = np.zeros(n, dtype=np.int64)
    for i in range(n):
        longs = 0
        shorts = 0
        for j in range(k):
            if arrays_2d[j, i] > 0:
                longs += 1
            elif arrays_2d[j, i] < 0:
                shorts += 1
        if longs > threshold:
            fused[i] = 1
        elif shorts > threshold:
            fused[i] = -1
    return fused


def _fuse_consensus(tf_positions_aligned: Dict[str, np.ndarray],
                    sorted_intervals: List[str]) -> np.ndarray:
    arrays = [tf_positions_aligned[iv] for iv in sorted_intervals]
    arrays_2d = np.stack(arrays)
    threshold = len(arrays) / 2.0
    return _fuse_consensus_njit(arrays_2d, threshold)


def _fuse_primary(tf_positions_aligned: Dict[str, np.ndarray],
                  primary_interval: str) -> np.ndarray:
    return tf_positions_aligned[primary_interval].copy()


def backtest_multi_tf(
    tf_configs: Dict[str, Tuple[str, tuple]],
    tf_data: Dict[str, Any],
    config: Optional[BacktestConfig] = None,
    *,
    mode: str = "trend_filter",
    primary_interval: Optional[str] = None,
) -> MultiTFBacktestResult:
    """Multi-timeframe fusion backtest.

    Args:
        tf_configs: ``{interval: (strategy_name, params_tuple)}``.
        tf_data: ``{interval: ohlc_data}`` (DataFrame or dict).
        config: Cost / leverage configuration.  Defaults to crypto.
        mode: ``"trend_filter"`` | ``"consensus"`` | ``"primary"``.
        primary_interval: Required only for ``"primary"`` mode.

    Returns:
        MultiTFBacktestResult with equity curve, metrics, and per-TF positions.
    """
    if mode not in FUSION_MODES:
        raise ValueError(f"Unknown fusion mode '{mode}'. Choose from {FUSION_MODES}")
    if not tf_configs:
        raise ValueError("tf_configs must contain at least one interval")
    if set(tf_configs.keys()) != set(tf_data.keys()):
        missing = set(tf_configs.keys()) - set(tf_data.keys())
        extra = set(tf_data.keys()) - set(tf_configs.keys())
        raise ValueError(
            f"tf_configs and tf_data keys must match. "
            f"Missing data: {missing}, extra data: {extra}"
        )

    if config is None:
        config = BacktestConfig.crypto()

    for iv, d in tf_data.items():
        n = len(d) if isinstance(d, pd.DataFrame) else len(d.get("c", []))
        if n == 0:
            raise ValueError(f"Empty data for interval '{iv}'")

    sorted_intervals = sorted(
        tf_configs.keys(), key=lambda x: _INTERVAL_RANK.get(x, 99),
    )
    finest = sorted_intervals[0]

    config = _config_for_interval(config, finest)
    costs = config_to_kernel_costs(config)
    if costs.get("funding_mode") == "historical":
        for iv, data in tf_data.items():
            if _fine_funding(data) is None:
                raise ValueError(
                    f"funding_mode='historical' requires funding_rate on {iv} bars"
                )

    tf_ohlc: Dict[str, Tuple[np.ndarray, ...]] = {}
    tf_ts: Dict[str, np.ndarray] = {}
    tf_pos_raw: Dict[str, np.ndarray] = {}

    for iv in sorted_intervals:
        strat_name, params = tf_configs[iv]
        data = tf_data[iv]
        tf_ohlc[iv] = _parse_data(data)
        tf_ts[iv] = _extract_timestamps(data)
        tf_pos_raw[iv] = _tf_targets(
            strat_name, params, tf_ohlc[iv], _config_for_interval(config, iv),
            funding=_fine_funding(data),
        )

    fine_ts = tf_ts[finest]
    fine_c, fine_o, fine_h, fine_l = tf_ohlc[finest]

    fine_close = _bar_close_times(fine_ts)
    tf_pos_aligned: Dict[str, np.ndarray] = {}
    for iv in sorted_intervals:
        if iv == finest:
            tf_pos_aligned[iv] = tf_pos_raw[iv]
        else:
            tf_pos_aligned[iv] = _forward_fill_to_grid(
                fine_close, _bar_close_times(tf_ts[iv]), tf_pos_raw[iv],
            )

    if mode == "trend_filter":
        fused = _fuse_trend_filter(tf_pos_aligned, sorted_intervals)
    elif mode == "consensus":
        fused = _fuse_consensus(tf_pos_aligned, sorted_intervals)
    else:
        pri = primary_interval or sorted_intervals[-1]
        fused = _fuse_primary(tf_pos_aligned, pri)

    ret_pct, max_dd, n_trades, equity, _ = _equity_from_fused_positions(
        fused, fine_c, fine_o, fine_h, fine_l,
        costs["sb"], costs["ss"], costs["cm"], costs["lev"],
        costs["dc"], costs.get("dc_short", 0.0),
        costs["sl"], costs["pfrac"], costs["sl_slip"],
        funding=_fine_funding(tf_data[finest]),
    )

    bpy = getattr(config, "bars_per_year", None) or costs.get("bars_per_year", 252.0)
    bar_rets = np.diff(equity) / np.maximum(equity[:-1], 1e-10)
    if len(bar_rets) > 1:
        mu = float(np.mean(bar_rets))
        sigma = float(np.std(bar_rets, ddof=1))
        sharpe = mu / sigma * np.sqrt(bpy) if sigma > 0 else 0.0
        neg = bar_rets[bar_rets < 0]
        ds = float(np.std(neg, ddof=1)) if len(neg) > 0 else 1e-10
        sortino = mu / ds * np.sqrt(bpy) if ds > 0 else 0.0
    else:
        sharpe = sortino = 0.0

    ann_ret = (1.0 + ret_pct / 100.0) ** (bpy / max(len(fine_c), 1)) - 1.0
    calmar = ann_ret / (max_dd / 100.0) if max_dd > 0 else 0.0

    return MultiTFBacktestResult(
        mode=mode,
        tf_strategies={iv: tf_configs[iv][0] for iv in sorted_intervals},
        tf_params={iv: tf_configs[iv][1] for iv in sorted_intervals},
        ret_pct=float(ret_pct),
        max_dd_pct=float(max_dd),
        n_trades=int(n_trades),
        sharpe=float(sharpe),
        sortino=float(sortino),
        calmar=float(calmar),
        equity=equity,
        daily_returns=bar_rets,
        tf_positions=tf_pos_aligned,
        fused_positions=fused,
        finest_interval=finest,
    )


# =====================================================================
#  Lightweight position-only computation (for deduplication)
# =====================================================================

def compute_fused_positions(
    tf_configs: Dict[str, Tuple[str, tuple]],
    tf_data: Dict[str, Any],
    config: Optional[BacktestConfig] = None,
    mode: str = "trend_filter",
) -> np.ndarray:
    """Compute fused position array without equity calculation.

    Returns int64 array of {-1, 0, +1}. Useful for deduplication — if two
    combos produce the same fused positions, their backtests are identical.
    """
    if config is None:
        config = BacktestConfig.crypto()
    sorted_intervals = sorted(
        tf_configs.keys(), key=lambda x: _INTERVAL_RANK.get(x, 99),
    )
    finest = sorted_intervals[0]

    tf_ts: Dict[str, np.ndarray] = {}
    tf_pos_raw: Dict[str, np.ndarray] = {}

    for iv in sorted_intervals:
        strat_name, params = tf_configs[iv]
        data = tf_data[iv]
        tf_ts[iv] = _extract_timestamps(data)
        tf_pos_raw[iv] = _tf_targets(
            strat_name, params, _parse_data(data), _config_for_interval(config, iv),
        )

    fine_close = _bar_close_times(tf_ts[finest])
    tf_pos_aligned: Dict[str, np.ndarray] = {}
    for iv in sorted_intervals:
        if iv == finest:
            tf_pos_aligned[iv] = tf_pos_raw[iv]
        else:
            tf_pos_aligned[iv] = _forward_fill_to_grid(
                fine_close, _bar_close_times(tf_ts[iv]), tf_pos_raw[iv],
            )

    if mode == "trend_filter":
        return _fuse_trend_filter(tf_pos_aligned, sorted_intervals)
    elif mode == "consensus":
        return _fuse_consensus(tf_pos_aligned, sorted_intervals)
    else:
        return tf_pos_aligned.get(sorted_intervals[-1], np.array([], dtype=np.int64)).copy()


# =====================================================================
#  Walk-Forward Validated Multi-TF Backtest
# =====================================================================

def _slice_tf_data_by_time(
    tf_data: Dict[str, Any],
    start_frac: float,
    end_frac: float,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Slice all TF data by fractional index of each TF's own length.

    Returns dict with same keys, each containing sliced {c, o, h, l, timestamps}.
    """
    sliced = {}
    for iv, data in tf_data.items():
        c, o, h, l = _parse_data(data)
        ts = _extract_timestamps(data)
        n = len(c)
        s = int(n * start_frac)
        e = min(int(n * end_frac), n)
        if e <= s:
            e = s + 1 if s < n else n
        sliced[iv] = {
            "c": c[s:e], "o": o[s:e], "h": h[s:e], "l": l[s:e],
            "timestamps": ts[s:e],
        }
        fr = _fine_funding(data)
        if fr is not None:
            sliced[iv]["funding"] = fr[s:e]
    return sliced


def wfo_multi_tf(
    tf_configs: Dict[str, Tuple[str, tuple]],
    tf_data: Dict[str, Any],
    config: Optional[BacktestConfig] = None,
    *,
    mode: str = "trend_filter",
    windows: Optional[List[Tuple[float, float, float]]] = None,
    embargo: int = 5,
    n_mc_paths: int = 15,
    mc_noise_std: float = 0.002,
) -> dict:
    """Walk-forward validated multi-TF fusion backtest.

    Params are FIXED (from Phase 1 WFO). This function only validates
    whether the multi-TF fusion adds value out-of-sample.

    Returns dict with Phase-1-compatible fields:
        oos_ret, oos_dd, oos_trades, sharpe, dsr_p, mc_pct_positive, wf_score
    """
    if config is None:
        config = BacktestConfig.crypto()
    if windows is None:
        windows = DEFAULT_WF_WINDOWS

    oos_rets: List[float] = []
    oos_dds: List[float] = []
    oos_nts: List[int] = []
    oos_eqs: List[np.ndarray] = []

    for _tr_pct, va_pct, te_pct in windows:
        test_data = _slice_tf_data_by_time(tf_data, va_pct, te_pct)

        # Check minimum data
        min_bars = min(len(d["c"]) for d in test_data.values())
        if min_bars < 30:
            continue

        try:
            r = backtest_multi_tf(tf_configs, test_data, config, mode=mode)
        except (ValueError, RuntimeError):
            continue

        oos_rets.append(r.ret_pct)
        oos_dds.append(r.max_dd_pct)
        oos_nts.append(r.n_trades)
        if r.equity is not None:
            oos_eqs.append(r.equity)

    if not oos_rets:
        return {
            "oos_ret": 0.0, "oos_dd": 0.0, "oos_trades": 0,
            "sharpe": 0.0, "dsr_p": 0.0, "mc_pct_positive": 0.0,
            "wf_score": -1e18,
        }

    # Stitch OOS metrics
    stitched_ret, stitched_dd, stitched_nt = stitched_oos_metrics(
        oos_rets, oos_dds, oos_nts, equity_segments=oos_eqs or None,
    )

    # Real Sharpe from stitched equity
    stitched_eq = stitch_equity_curves(oos_eqs) if oos_eqs else None

    sorted_intervals = sorted(
        tf_configs.keys(), key=lambda x: _INTERVAL_RANK.get(x, 99),
    )
    finest = sorted_intervals[0]
    bpy_map = {"1m": 525960, "5m": 105192, "15m": 35064, "1h": 8760, "4h": 2190, "1d": 365}
    bpy = bpy_map.get(finest, 365.0)

    sharpe = 0.0
    if stitched_eq is not None and len(stitched_eq) > 30:
        bar_ret = np.diff(stitched_eq) / np.maximum(stitched_eq[:-1], 1e-10)
        mu = np.mean(bar_ret)
        sigma = np.std(bar_ret, ddof=1)
        if sigma > 1e-10:
            sharpe = float(mu / sigma * math.sqrt(bpy))

    # CAGR
    oos_total_bars = sum(len(eq) for eq in oos_eqs) if oos_eqs else max(len(oos_rets) * 100, 1)
    years = max(0.1, oos_total_bars / bpy)
    growth = 1.0 + stitched_ret / 100.0
    ann_ret = (growth ** (1.0 / years) - 1.0) * 100.0 if growth > 0 else -100.0

    # DSR
    n_trials = 500  # multi-TF combos tested
    dsr_p = deflated_sharpe(sharpe, n_trials, oos_total_bars, bars_per_year=bpy)

    # MC perturbation on last OOS window
    mc_pct_positive = 0.0
    if n_mc_paths > 0 and oos_eqs:
        last_data = _slice_tf_data_by_time(tf_data, windows[-1][1], windows[-1][2])
        fine_d = last_data[finest]
        mc_positives = 0
        for mi in range(n_mc_paths):
            cp, op, hp, lp = perturb_ohlc(
                fine_d["c"], fine_d["o"], fine_d["h"], fine_d["l"],
                mc_noise_std, 77000 + mi,
            )
            perturbed_data = dict(last_data)
            perturbed_data[finest] = {"c": cp, "o": op, "h": hp, "l": lp,
                                      "timestamps": fine_d["timestamps"]}
            try:
                r_mc = backtest_multi_tf(tf_configs, perturbed_data, config, mode=mode)
                if r_mc.ret_pct > 0:
                    mc_positives += 1
            except (ValueError, RuntimeError):
                pass
        mc_pct_positive = mc_positives / max(1, n_mc_paths)

    trade_factor = min(1.0, math.sqrt(stitched_nt / 30.0)) if stitched_nt > 0 else 0.0
    dsr_bonus = 1.0 + max(0.0, dsr_p - 0.5) * 2.0
    wf_score = sharpe * trade_factor * dsr_bonus

    return {
        "oos_ret": stitched_ret,
        "oos_dd": stitched_dd,
        "oos_trades": stitched_nt,
        "sharpe": sharpe,
        "ann_ret": ann_ret,
        "dsr_p": dsr_p,
        "mc_pct_positive": mc_pct_positive,
        "wf_score": wf_score,
    }

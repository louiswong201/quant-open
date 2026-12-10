"""Walk-forward OOS windows: warm indicators and metrics measured on the window only."""

import numpy as np
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernels import config_to_kernel_costs, eval_kernel_detailed
from quant_framework.backtest.robust_scan import (
    run_robust_scan,
    stitch_equity_curves,
    stitched_oos_metrics,
)


def _kernel_kwargs(costs):
    keys = ("sb", "ss", "cm", "lev", "dc", "dc_short", "sl", "pfrac", "sl_slip")
    return {k: costs[k] for k in keys}


def _zero_cost_config():
    return BacktestConfig(
        commission_pct_buy=0.0, commission_pct_sell=0.0,
        commission_pct_maker=0.0, commission_pct_taker=0.0,
        slippage_bps_buy=0.0, slippage_bps_sell=0.0,
        stop_loss_pct=0.5, stop_loss_slippage_pct=0.0, bars_per_year=2190.0,
    )


def _down_then_up(n=1000, turn=400):
    t = np.arange(n)
    log_p = np.where(t < turn, -0.001 * t, -0.001 * turn + 0.002 * (t - turn))
    close = 100.0 * np.exp(log_p + 0.003 * np.sin(1.7 * t))
    open_ = np.r_[close[0], close[:-1]]
    return {"c": close, "o": open_,
            "h": np.maximum(close, open_) * 1.001, "l": np.minimum(close, open_) * 0.999}


def test_test_window_trades_from_its_first_bar():
    # MA(5, 100) goes long when the fast average crosses above the slow one
    # (bar ~420) and stays long through the up-trend. The test window
    # [700, 1000) must therefore earn the window's buy-and-hold return. A
    # cold-started window sees no crossover and stays flat for its first 100
    # bars and beyond.
    data = _down_then_up()
    res = run_robust_scan(
        ["X"], {"X": data}, _zero_cost_config(),
        strategies=["MA"], param_grids={"MA": [(5, 100)]},
        wf_windows=[(0.4, 0.7, 1.0)], embargo=5,
        n_mc_paths=0, n_shuffle_paths=0, n_bootstrap_paths=0,
        n_robustness_threads=1, parallel_symbols="serial",
    )
    ma = res.per_symbol["X"]["MA"]
    c = data["c"]
    buy_and_hold = (c[-1] / c[699] - 1.0) * 100.0
    assert ma["oos_ret"] == pytest.approx(buy_and_hold, abs=0.01)
    assert ma["oos_trades"] == 1
    assert ma["oos_dd"] == pytest.approx(
        float(np.max(1 - c[699:] / np.maximum.accumulate(c[699:]))) * 100.0, abs=0.01)


def test_window_is_measured_as_a_fresh_account():
    # MA(5, 100) is long from bar ~322, flips short at ~582 and long again
    # at ~737. By the test window [650, 1000) the strategy has banked ~60 %,
    # which must neither dilute nor inflate the window's return: a fresh
    # 1.0 account holds the short from the close before the window, then
    # flips long with all of its equity (capped at 1.0, as the kernel sizes).
    t = np.arange(1000)
    log_p = np.interp(t, [0, 300, 550, 700, 1000], [0.0, -0.3, 0.2, -0.1, 0.35])
    close = 100.0 * np.exp(log_p + 0.003 * np.sin(1.7 * t))
    open_ = np.r_[close[0], close[:-1]]
    data = {"c": close, "o": open_,
            "h": np.maximum(close, open_) * 1.001, "l": np.minimum(close, open_) * 0.999}
    cfg = _zero_cost_config()
    _, _, _, eq, _, pos = eval_kernel_detailed("MA", (5, 100), close, open_, data["h"], data["l"],
                                               **_kernel_kwargs(config_to_kernel_costs(cfg)))
    s = 650
    assert pos[s - 1] == -1 and eq[s - 1] > 1.5
    flip = s + int(np.flatnonzero(pos[s:] == 1)[0])
    short_eq = close[s - 1] / open_[flip]
    expected = (short_eq + min(short_eq, 1.0) * (close[-1] / open_[flip] - 1.0) - 1.0) * 100.0

    res = run_robust_scan(
        ["X"], {"X": data}, cfg,
        strategies=["MA"], param_grids={"MA": [(5, 100)]},
        wf_windows=[(0.6, 0.65, 1.0)], embargo=5,
        n_mc_paths=0, n_shuffle_paths=0, n_bootstrap_paths=0,
        n_robustness_threads=1, parallel_symbols="serial",
    )
    ma = res.per_symbol["X"]["MA"]
    assert ma["oos_ret"] == pytest.approx(expected, abs=1e-6)
    assert ma["oos_trades"] == 2


def test_stitched_curve_has_no_duplicate_junction_points():
    eq = stitch_equity_curves([np.array([1.0, 1.1]), np.array([1.0, 1.2])])
    assert eq == pytest.approx([1.0, 1.1, 1.32])


def test_stitched_drawdown_spans_window_boundaries():
    # Window 1 rises to 2.0 and ends at 1.2 (+20 %, 40 % drawdown); window 2
    # falls 20 %. The stitched peak-to-trough drawdown is 2.0 -> 0.96 = 52 %.
    segments = [np.array([1.0, 2.0, 1.2]), np.array([1.0, 0.8])]
    ret, dd, nt = stitched_oos_metrics([20.0, -20.0], [40.0, 20.0], [1, 1],
                                       equity_segments=segments)
    assert ret == pytest.approx(-4.0)
    assert dd == pytest.approx(52.0)
    assert nt == 2

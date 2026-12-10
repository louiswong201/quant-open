"""run_cpcv_scan: no price jumps where non-adjacent ranges meet."""

import importlib
from itertools import combinations

import numpy as np
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernels import config_to_kernel_costs, eval_kernel_detailed
from quant_framework.backtest.robust_scan import run_cpcv_scan

# ``quant_framework.backtest.robust_scan`` the attribute is a re-exported function.
robust_scan_module = importlib.import_module("quant_framework.backtest.robust_scan")


def _zero_cost_config():
    return BacktestConfig(
        commission_pct_buy=0.0, commission_pct_sell=0.0,
        commission_pct_maker=0.0, commission_pct_taker=0.0,
        slippage_bps_buy=0.0, slippage_bps_sell=0.0,
        stop_loss_pct=0.5, stop_loss_slippage_pct=0.0, bars_per_year=2190.0,
    )


def _ohlc(close):
    open_ = np.r_[close[0], close[:-1]]
    return {"c": close, "o": open_,
            "h": np.maximum(close, open_) * 1.001, "l": np.minimum(close, open_) * 0.999}


def test_test_blocks_are_evaluated_separately_on_their_own_bars():
    # Down for 150 bars, then a steady rise: MA(5, 100) goes long at bar
    # ~172 and never exits. Each test group therefore earns its own
    # buy-and-hold return (group 0 from the entry), and a split earns the
    # product over its two groups. Concatenating the test groups instead
    # adds the move of the skipped groups at the junction, and cold-starting
    # them leaves the strategy flat.
    n, size = 1200, 200
    t = np.arange(n)
    log_p = np.where(t < 150, -0.001 * t, -0.15 + 0.002 * (t - 150)) + 0.003 * np.sin(1.7 * t)
    data = _ohlc(100.0 * np.exp(log_p))
    c, o = data["c"], data["o"]
    cfg = _zero_cost_config()

    costs = config_to_kernel_costs(cfg)
    _, _, _, _, _, pos = eval_kernel_detailed(
        "MA", (5, 100), c, o, data["h"], data["l"],
        **{k: costs[k] for k in ("sb", "ss", "cm", "lev", "dc", "dc_short", "sl", "pfrac", "sl_slip")})
    entry = int(np.flatnonzero(pos)[0])
    assert 150 < entry < size and np.all(pos[entry:] == 1)
    growth = [c[size - 1] / o[entry]] + [c[(g + 1) * size - 1] / c[g * size - 1] for g in range(1, 6)]
    split_rets = np.array([(growth[a] * growth[b] - 1.0) * 100.0 for a, b in combinations(range(6), 2)])

    res = run_cpcv_scan(["X"], {"X": data}, cfg, strategies=["MA"], param_grids={"MA": [(5, 100)]},
                        n_mc_paths=1, mc_noise_std=0.0, n_robustness_threads=1)
    ma = res.per_symbol["X"]["MA"]
    assert ma["n_splits_evaluated"] == 15
    assert ma["pct_splits_positive"] == 1.0
    assert ma["oos_ret_mean"] == pytest.approx(split_rets.mean(), abs=1e-6)
    assert ma["oos_ret_std"] == pytest.approx(split_rets.std(ddof=1), abs=1e-6)
    # Annualised over a split's 400 test bars, not over all 1200 bars.
    assert ma["ann_ret"] == pytest.approx(((1 + split_rets.mean() / 100) ** (2190 / 400) - 1) * 100, rel=1e-9)
    assert ma["mc_mean"] == pytest.approx(split_rets.mean(), abs=1e-6)


def test_training_ranges_are_joined_without_price_jumps(monkeypatch):
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(0.002 + 0.01 * rng.standard_normal(1200)))
    data = _ohlc(close)
    largest_bar = np.max(np.abs(np.diff(np.log(close))))

    seen = []
    real_scan = robust_scan_module.scan_all_kernels

    def spy(c, o, h, l, config, **kwargs):
        seen.append((np.array(c), np.array(o)))
        return real_scan(c, o, h, l, config, **kwargs)

    monkeypatch.setattr(robust_scan_module, "scan_all_kernels", spy)
    run_cpcv_scan(["X"], {"X": data}, _zero_cost_config(), strategies=["MA"],
                  param_grids={"MA": [(5, 20)]}, n_mc_paths=0, n_robustness_threads=1)

    assert len(seen) == 15
    for c_tr, o_tr in seen:
        assert np.max(np.abs(np.diff(np.log(c_tr)))) <= largest_bar + 1e-12
        assert np.max(np.abs(np.log(o_tr[1:] / c_tr[:-1]))) <= largest_bar + 1e-12

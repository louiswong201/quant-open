"""Research/validation callers must pass kernel cost arguments by keyword.

Several callers passed ``sl, pfrac, sl_slip`` positionally into the
``dc_short, sl, pfrac`` slots of ``eval_kernel(_detailed)``, so robustness
paths, the optimizer's neighbourhood test and the monitor all evaluated the
strategy with an 80 %/bar short-borrow cost and a 0.5 % position size.
"""

import numpy as np
import pytest

from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernels import config_to_kernel_costs, eval_kernel_detailed
from quant_framework.backtest.robust_scan import run_robust_scan
from quant_framework.research.monitor import compute_health_metrics, performance_attribution
from quant_framework.research.optimizer import param_neighborhood_stability

PARAMS = (10, 30)


def _trending_ohlc(n=1500, seed=7, drift=0.002, vol=0.01):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + drift + vol * rng.standard_normal(n))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + 0.001 * rng.standard_normal(n - 1))
    spread = np.abs(rng.standard_normal(n)) * 0.003 * close
    high = np.maximum(close, open_) + spread
    low = np.minimum(close, open_) - spread
    return {"c": close, "o": open_, "h": high, "l": low,
            "funding": np.zeros(n, dtype=np.float64)}


@pytest.fixture(scope="module")
def data():
    return _trending_ohlc()


@pytest.fixture(scope="module")
def config():
    return BacktestConfig.crypto(leverage=1.0, stop_loss_pct=0.4, interval="4h")


def _reference(data, config, params=PARAMS):
    co = config_to_kernel_costs(config)
    return eval_kernel_detailed(
        "MA", params, data["c"], data["o"], data["h"], data["l"],
        sb=co["sb"], ss=co["ss"], cm=co["cm"], lev=co["lev"], dc=co["dc"],
        dc_short=co["dc_short"], sl=co["sl"], pfrac=co["pfrac"], sl_slip=co["sl_slip"],
    )


def test_zero_noise_monte_carlo_reproduces_oos_return(data, config):
    res = run_robust_scan(
        ["X"], {"X": data}, config,
        strategies=["MA"], param_grids={"MA": [PARAMS]},
        wf_windows=[(0.5, 0.75, 1.0)],
        n_mc_paths=3, mc_noise_std=0.0, n_shuffle_paths=0, n_bootstrap_paths=0,
        n_robustness_threads=1, parallel_symbols="serial",
    )
    ma = res.per_symbol["X"]["MA"]
    assert ma["oos_trades"] > 0
    assert ma["mc_mean"] == pytest.approx(ma["oos_ret"], abs=1e-6)
    assert ma["mc_pct_positive"] == (1.0 if ma["oos_ret"] > 0 else 0.0)


def test_param_neighborhood_stability_sees_real_sharpe(data, config):
    ret = _reference(data, config)[0]
    assert ret > 0
    score = param_neighborhood_stability("MA", list(PARAMS), data, config, bars_per_year=2190)
    assert score > 0.5


def test_health_metrics_use_configured_costs(data, config):
    ret, _dd, nt, _eq, _fpos, _pos = _reference(data, config)
    health = compute_health_metrics("MA", PARAMS, data, config, interval="4h")
    assert health["ret_pct"] == pytest.approx(round(ret, 4))
    assert health["n_trades"] == nt


def test_performance_attribution_uses_configured_costs(data, config):
    recent_n = 90
    _ret, _dd, _nt, eq, _fpos, _pos = _reference(data, config)
    strategy_ret = eq[-1] / eq[-recent_n] - 1.0
    attr = performance_attribution("MA", PARAMS, data, config, recent_n=recent_n)
    assert attr["market_factor"] + attr["strategy_factor"] == pytest.approx(strategy_ret, abs=2e-4)
    # parameter_factor compares fractional returns (scan returns are in percent).
    assert abs(attr["parameter_factor"]) < 1.0

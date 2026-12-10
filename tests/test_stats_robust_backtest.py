"""``run_robust_backtest`` kernel path: cost arguments and annualisation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_framework.analysis.performance import sharpe_ratio
from quant_framework.backtest.config import BacktestConfig
from quant_framework.backtest.kernels import config_to_kernel_costs, eval_kernel_detailed
from quant_framework.backtest.robust import run_robust_backtest

PARAMS = (10, 30)


def _frame(n=1500, seed=7):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + 0.002 + 0.01 * rng.standard_normal(n))
    open_ = np.r_[close[0], close[:-1] * (1.0 + 0.001 * rng.standard_normal(n - 1))]
    spread = np.abs(rng.standard_normal(n)) * 0.003 * close
    return pd.DataFrame({
        "open": open_, "close": close,
        "high": np.maximum(close, open_) + spread,
        "low": np.minimum(close, open_) - spread,
    })


class _KernelStrategy:
    kernel_name = "MA"
    initial_capital = 1.0

    def __init__(self, params):
        self.kernel_params = params


def test_kernel_path_uses_configured_costs_and_bar_annualisation():
    frame = _frame()
    config = BacktestConfig.crypto(leverage=1.0, stop_loss_pct=0.4, interval="4h")
    engine = SimpleNamespace(
        config=config,
        data_manager=SimpleNamespace(load_data=lambda symbol, start, end: frame),
    )
    rows, _ = run_robust_backtest(
        engine, _KernelStrategy, "X", [("2020-01-01", "2021-01-01")], [PARAMS],
        risk_free_rate=0.0,
    )
    row = rows[0]

    co = config_to_kernel_costs(config)
    eq = eval_kernel_detailed(
        "MA", PARAMS, *(frame[k].to_numpy() for k in ("close", "open", "high", "low")),
        sb=co["sb"], ss=co["ss"], cm=co["cm"], lev=co["lev"], dc=co["dc"],
        dc_short=co["dc_short"], sl=co["sl"], pfrac=co["pfrac"], sl_slip=co["sl_slip"],
    )[3]
    dr = np.r_[0.0, np.diff(eq) / eq[:-1]]

    assert row["return_rate"] == pytest.approx(eq[-1] - 1.0)
    assert row["sharpe_ratio"] == pytest.approx(sharpe_ratio(dr, 0.0, 2190.0))

"""
Kernel execution model and input validation.

  - Gap-aware stop: a position carried into a bar that opens beyond the stop
    exits at the open, so the booked loss is max(sl, loss at open) + sl_slip.
  - Bad inputs raise ValueError (pyo3's PanicException is a BaseException
    and slips past ``except Exception``).
  - Cost arguments after ``dc`` are keyword-only, so the historical
    ``(..., dc, sl, pfrac, sl_slip)`` call can no longer shift them silently.
"""

import numpy as np
import pytest

import quant_core as qc
from quant_framework.backtest.kernels import (
    eval_kernel,
    eval_kernel_detailed,
    eval_kernel_position,
    eval_kernel_position_array,
    eval_kernel_position_series,
)

NEUTRAL = dict(sb=1.0, ss=1.0, cm=0.0, lev=1.0, dc=0.0)


def _bars(opens, closes, highs=None, lows=None):
    o = np.asarray(opens, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    h = np.maximum(o, c) if highs is None else np.asarray(highs, dtype=np.float64)
    l = np.minimum(o, c) if lows is None else np.asarray(lows, dtype=np.float64)
    return c, o, h, l


def _execute(signals, c, o, h, l, **costs):
    kw = {**NEUTRAL, **costs}
    return qc.execute_signals_py(np.asarray(signals, dtype=np.int8), c, o, h, l, **kw)


# ── Gap-aware stop ──────────────────────────────────────────────────

class TestGapStop:
    """Enter at open[1] = 100, then bar 3 opens beyond the stop."""

    def test_long_gap_books_open_loss(self):
        c, o, h, l = _bars([100, 100, 100, 80, 80, 80], [100, 100, 100, 80, 80, 80])
        ret, _, nt = _execute([1, 1, 1, 0, 0, 0], c, o, h, l, sl=0.05, sl_slip=0.005)
        assert nt == 1
        assert ret == pytest.approx(-(0.20 + 0.005) * 100, abs=1e-9)

    def test_short_gap_books_open_loss(self):
        c, o, h, l = _bars([100, 100, 100, 125, 125, 125], [100, 100, 100, 125, 125, 125])
        ret, _, nt = _execute([-1, -1, -1, 0, 0, 0], c, o, h, l, sl=0.05, sl_slip=0.005)
        assert nt == 1
        assert ret == pytest.approx(-(0.20 + 0.005) * 100, abs=1e-9)

    def test_leveraged_gap(self):
        c, o, h, l = _bars([100, 100, 100, 80, 80, 80], [100, 100, 100, 80, 80, 80])
        ret, _, _ = _execute([1, 1, 1, 0, 0, 0], c, o, h, l, lev=3.0, sl=0.30, sl_slip=0.005)
        assert ret == pytest.approx(-(3 * 0.20 + 0.005) * 100, abs=1e-9)

    def test_intrabar_touch_still_fills_at_stop(self):
        c, o, h, l = _bars(
            [100, 100, 100, 99, 95, 95], [100, 100, 100, 95, 95, 95],
            highs=[100, 100, 100, 99, 95, 95], lows=[100, 100, 100, 90, 95, 95],
        )
        ret, _, nt = _execute([1, 1, 1, 0, 0, 0], c, o, h, l, sl=0.05, sl_slip=0.005)
        assert nt == 1
        assert ret == pytest.approx(-(0.05 + 0.005) * 100, abs=1e-9)

    def test_coupled_kernel_uses_gap_model(self):
        # MA(2, 3) crosses up at bar 10 and fills at open[11] = 102; bar 14
        # gaps to 80 and every later bar is flat, so only the stop moves equity.
        closes = [100.0] * 10 + [101.0] + [102.0] * 3 + [80.0] * 6
        opens = [100.0] * 11 + [102.0] * 3 + [80.0] * 6
        c, o, h, l = _bars(opens, closes)
        ret, _, _ = eval_kernel("MA", (2, 3), c, o, h, l, **NEUTRAL, sl=0.05, sl_slip=0.005)
        assert ret == pytest.approx(-(1 - 80 / 102 + 0.005) * 100, abs=1e-9)


# ── Bad inputs raise ValueError ─────────────────────────────────────

def _ohlc(n=300, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return c, c.copy(), c * 1.01, c * 0.99


BAD_PARAMS = [
    ("MA", (10,)),
    ("MA", (10, 50, 3)),
    ("RSI", ()),
    ("MA", (float("nan"), 50)),
    ("MA", (float("inf"), 50)),
    ("MA", (1e300, 50)),
    ("MA", (-5, 50)),
    ("Turtle", (0, 10, 14, 2.0)),
    ("KAMA", (10, 2, 30, float("nan"), 14)),
    ("NOT_A_STRATEGY", (10, 50)),
]


class TestBadInputs:
    @pytest.mark.parametrize("name,params", BAD_PARAMS)
    def test_eval_kernel_params(self, name, params):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            eval_kernel(name, params, c, o, h, l, **NEUTRAL)

    @pytest.mark.parametrize("name,params", BAD_PARAMS)
    def test_detailed_params(self, name, params):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            eval_kernel_detailed(name, params, c, o, h, l, **NEUTRAL)

    @pytest.mark.parametrize("name,params", BAD_PARAMS)
    def test_signal_apis_params(self, name, params):
        c, o, h, l = _ohlc()
        for fn in (qc.generate_signals, qc.generate_signals_v2, qc.live_signal):
            with pytest.raises(ValueError):
                fn(name, list(params), c, o, h, l)

    def test_scan_rejects_bad_row(self):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            qc.scan_strategy_py("MA", [[5.0, 20.0], [10.0]], c, o, h, l, **NEUTRAL)

    def test_mismatched_lengths(self):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            eval_kernel("MA", (5, 20), c, o[:-10], h, l, **NEUTRAL)
        with pytest.raises(ValueError):
            eval_kernel_detailed("MA", (5, 20), c, o, h[:-1], l, **NEUTRAL)

    def test_nan_cost(self):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            eval_kernel("MA", (5, 20), c, o, h, l, 1.0, 1.0, float("nan"), 1.0, 0.0)

    def test_signal_array_checked(self):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            qc.execute_signals_py(np.zeros(len(c) - 5, dtype=np.int8), c, o, h, l, **NEUTRAL)
        with pytest.raises(ValueError):
            qc.execute_signals_py(np.full(len(c), 5, dtype=np.int8), c, o, h, l, **NEUTRAL)
        with pytest.raises(ValueError):
            qc.execute_signals_detailed_py(np.zeros(3, dtype=np.int8), c, o, h, l, **NEUTRAL)

    def test_raw_binding_rejects_non_contiguous(self):
        c, o, h, l = _ohlc()
        with pytest.raises(ValueError):
            qc.eval_kernel("MA", [5.0, 20.0], c[::2], o[::2], h[::2], l[::2], **NEUTRAL)

    def test_wrapper_accepts_non_contiguous(self):
        c, o, h, l = _ohlc()
        strided = eval_kernel("MA", (5, 20), c[::2], o[::2], h[::2], l[::2], **NEUTRAL)
        packed = eval_kernel("MA", (5, 20), *(np.ascontiguousarray(a[::2]) for a in (c, o, h, l)), **NEUTRAL)
        assert strided == packed


# ── Keyword-only cost arguments ─────────────────────────────────────

class TestKeywordOnlyCosts:
    @pytest.mark.parametrize("fn", [
        eval_kernel, eval_kernel_detailed, eval_kernel_position,
        eval_kernel_position_array, eval_kernel_position_series,
    ])
    def test_shifted_positional_call_raises(self, fn):
        c, o, h, l = _ohlc()
        with pytest.raises(TypeError):
            fn("MA", (5, 20), c, o, h, l, 1.0, 1.0, 0.0, 1.0, 0.0, 0.05, 1.0, 0.005)

    def test_raw_bindings_keyword_only(self):
        c, o, h, l = _ohlc()
        with pytest.raises(TypeError):
            qc.eval_kernel("MA", [5.0, 20.0], c, o, h, l, 1.0, 1.0, 0.0, 1.0, 0.0, 0.05, 1.0, 0.005)
        with pytest.raises(TypeError):
            qc.execute_signals_py(np.zeros(len(c), dtype=np.int8), c, o, h, l,
                                  1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.05, 1.0, 0.005)

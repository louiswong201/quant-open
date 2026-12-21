"""
Shared utility functions for backtest kernels.

Contains indicator helpers, precomputation functions, position/PnL mechanics,
and config translation utilities used across all strategy kernels.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict

import numpy as np

from .config import BacktestConfig


def validate_ohlc(c, o, h, l):
    """Validate OHLC arrays have no zeros, negatives, or NaN values."""
    for name, arr in [("close", c), ("open", o), ("high", h), ("low", l)]:
        if np.any(np.isnan(arr)):
            raise ValueError(f"{name} contains NaN values — clean data before backtesting")
        if np.any(arr <= 0):
            raise ValueError(f"{name} contains zero/negative values — clean data before backtesting")


# =====================================================================
#  Indicator helpers
# =====================================================================


def _ema(arr, span):
    n = len(arr); out = np.empty(n, dtype=np.float64)
    k = 2.0 / (span + 1.0); out[0] = arr[0]
    for i in range(1, n):
        out[i] = arr[i] * k + out[i - 1] * (1.0 - k)
    return out



def _rolling_mean(arr, w):
    n = len(arr); out = np.full(n, np.nan); s = 0.0
    for i in range(n):
        s += arr[i]
        if i >= w:
            s -= arr[i - w]
        if i >= w - 1:
            out[i] = s / w
    return out



def _rolling_std(arr, w):
    n = len(arr); out = np.full(n, np.nan); s = 0.0; s2 = 0.0
    for i in range(n):
        s += arr[i]; s2 += arr[i] * arr[i]
        if i >= w:
            s -= arr[i - w]; s2 -= arr[i - w] * arr[i - w]
        if i >= w - 1:
            if w <= 1:
                out[i] = 0.0
            else:
                m = s / w; out[i] = np.sqrt(max(0.0, (s2 - w * m * m) / (w - 1)))
    return out



def _atr(high, low, close, period):
    n = len(close); tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                     max(abs(high[i] - close[i - 1]),
                         abs(low[i] - close[i - 1])))
    out = np.full(n, np.nan); s = 0.0
    for i in range(period):
        s += tr[i]
    out[period - 1] = s / period
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out



def _rsi_wilder(close, period):
    n = len(close); out = np.full(n, np.nan)
    if n < period + 1:
        return out
    gs = 0.0; ls = 0.0
    for i in range(1, period + 1):
        d = close[i] - close[i - 1]
        if d > 0:
            gs += d
        else:
            ls -= d
    ag = gs / period; al = ls / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1 + ag / al)
    for i in range(period + 1, n):
        d = close[i] - close[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        ag = (ag * (period - 1) + g) / period
        al = (al * (period - 1) + l) / period
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1 + ag / al)
    return out



def _score(ret, dd, nt):
    return ret / max(1.0, dd) * min(1.0, nt / 20.0)


# =====================================================================
#  Precomputation
# =====================================================================


def precompute_up_prefix(close):
    """Prefix-sum of up-bars for O(1) drift ratio lookup."""
    n = len(close)
    psum = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n):
        psum[i + 1] = psum[i] + (1 if close[i] > close[i - 1] else 0)
    return psum



def _rolling_max_1d(arr, w):
    """O(n) rolling max for a single window using block decomposition."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if w < 1 or w > n:
        return out
    prefix = np.empty(n, dtype=np.float64)
    suffix = np.empty(n, dtype=np.float64)
    for bi in range(0, n, w):
        be = min(bi + w, n)
        suffix[bi] = arr[bi]
        for j in range(bi + 1, be):
            suffix[j] = arr[j] if arr[j] > suffix[j - 1] else suffix[j - 1]
        prefix[be - 1] = arr[be - 1]
        for j in range(be - 2, bi - 1, -1):
            prefix[j] = arr[j] if arr[j] > prefix[j + 1] else prefix[j + 1]
    for i in range(w - 1, n):
        p = prefix[i - w + 1]
        s = suffix[i]
        out[i] = p if p > s else s
    return out



def _rolling_min_1d(arr, w):
    """O(n) rolling min for a single window using block decomposition."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if w < 1 or w > n:
        return out
    prefix = np.empty(n, dtype=np.float64)
    suffix = np.empty(n, dtype=np.float64)
    for bi in range(0, n, w):
        be = min(bi + w, n)
        suffix[bi] = arr[bi]
        for j in range(bi + 1, be):
            suffix[j] = arr[j] if arr[j] < suffix[j - 1] else suffix[j - 1]
        prefix[be - 1] = arr[be - 1]
        for j in range(be - 2, bi - 1, -1):
            prefix[j] = arr[j] if arr[j] < prefix[j + 1] else prefix[j + 1]
    for i in range(w - 1, n):
        p = prefix[i - w + 1]
        s = suffix[i]
        out[i] = p if p < s else s
    return out


# =====================================================================
#  Sparse precomputation — compute only the windows actually needed
#  by the param grids.
# =====================================================================


def precompute_sparse_ma(close, windows):
    """MA for specific window sizes only.  `windows`: int64 array."""
    n = len(close)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_w = 0
    for i in range(nw):
        if windows[i] > max_w:
            max_w = int(windows[i])
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for i in range(n):
        cs[i + 1] = cs[i] + close[i]
    mas = np.full((max_w + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        w = int(windows[wi])
        if w >= 2 and w <= n:
            inv_w = 1.0 / w
            for i in range(w - 1, n):
                mas[w, i] = (cs[i + 1] - cs[i - w + 1]) * inv_w
    return mas



def precompute_sparse_ema(close, windows):
    """EMA for specific span sizes only."""
    n = len(close)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_s = 0
    for i in range(nw):
        if windows[i] > max_s:
            max_s = int(windows[i])
    emas = np.full((max_s + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        s = int(windows[wi])
        if s >= 2:
            k = 2.0 / (s + 1.0)
            emas[s, 0] = close[0]
            for i in range(1, n):
                emas[s, i] = close[i] * k + emas[s, i - 1] * (1.0 - k)
    return emas



def precompute_sparse_rsi(close, windows):
    """RSI (Wilder's smoothing) for specific period sizes only."""
    n = len(close)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_p = 0
    for i in range(nw):
        if windows[i] > max_p:
            max_p = int(windows[i])
    rsi = np.full((max_p + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        p = int(windows[wi])
        if p < 2 or n <= p:
            continue
        gs = 0.0
        ls = 0.0
        for i in range(1, p + 1):
            d = close[i] - close[i - 1]
            if d > 0:
                gs += d
            else:
                ls -= d
        ag = gs / p
        al = ls / p
        rsi[p, p] = 100.0 if al == 0 else 100.0 - 100.0 / (1 + ag / al)
        for i in range(p + 1, n):
            d = close[i] - close[i - 1]
            g = d if d > 0 else 0.0
            l_ = -d if d < 0 else 0.0
            ag = (ag * (p - 1) + g) / p
            al = (al * (p - 1) + l_) / p
            rsi[p, i] = 100.0 if al == 0 else 100.0 - 100.0 / (1 + ag / al)
    return rsi



def precompute_sparse_rolling_max(arr, windows):
    """Rolling max for specific window sizes only."""
    n = len(arr)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_w = 0
    for i in range(nw):
        if windows[i] > max_w:
            max_w = int(windows[i])
    out = np.full((max_w + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        w = int(windows[wi])
        if w >= 2 and w <= n:
            rm = _rolling_max_1d(arr, w)
            for i in range(n):
                out[w, i] = rm[i]
    return out



def precompute_sparse_rolling_min(arr, windows):
    """Rolling min for specific window sizes only."""
    n = len(arr)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_w = 0
    for i in range(nw):
        if windows[i] > max_w:
            max_w = int(windows[i])
    out = np.full((max_w + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        w = int(windows[wi])
        if w >= 2 and w <= n:
            rm = _rolling_min_1d(arr, w)
            for i in range(n):
                out[w, i] = rm[i]
    return out



def precompute_sparse_rolling_std(close, windows):
    """Rolling std for specific window sizes only."""
    n = len(close)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_w = 0
    for i in range(nw):
        if windows[i] > max_w:
            max_w = int(windows[i])
    stds = np.full((max_w + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        w = int(windows[wi])
        if w < 2:
            continue
        s = 0.0
        s2 = 0.0
        for i in range(n):
            s += close[i]
            s2 += close[i] * close[i]
            if i >= w:
                s -= close[i - w]
                s2 -= close[i - w] * close[i - w]
            if i >= w - 1:
                m = s / w
                if w <= 1:
                    stds[w, i] = 0.0
                else:
                    stds[w, i] = np.sqrt(max(0.0, (s2 - w * m * m) / (w - 1)))
    return stds



def precompute_sparse_rolling_vol(close, windows):
    """Rolling volatility for specific window sizes only."""
    n = len(close)
    nw = len(windows)
    if nw == 0:
        return np.full((1, n), np.nan, dtype=np.float64)
    max_vp = 0
    for i in range(nw):
        if windows[i] > max_vp:
            max_vp = int(windows[i])
    rets = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        rets[i] = (close[i] / close[i - 1] - 1.0) if close[i - 1] > 0 else 0.0
    vols = np.full((max_vp + 1, n), np.nan, dtype=np.float64)
    for wi in range(nw):
        vp = int(windows[wi])
        if vp < 2:
            continue
        s = 0.0
        s2 = 0.0
        for i in range(vp):
            s += rets[i]
            s2 += rets[i] * rets[i]
        if vp > 1:
            m = s / vp
            # Sample std (ddof=1): var = (sum_sq - n*mean^2) / (n-1)
            vols[vp, vp - 1] = np.sqrt(max(1e-20, (s2 - vp * m * m) / (vp - 1)))
        for i in range(vp, n):
            s += rets[i] - rets[i - vp]
            s2 += rets[i] * rets[i] - rets[i - vp] * rets[i - vp]
            m = s / vp
            vols[vp, i] = np.sqrt(max(1e-20, (s2 - vp * m * m) / (vp - 1)))
    return vols



def _compute_mama_fama(close):
    """Precompute MAMA/FAMA arrays for MESA strategy."""
    n = len(close)
    mama = np.zeros(n, dtype=np.float64)
    fama = np.zeros(n, dtype=np.float64)
    if n < 40:
        return mama, fama
    smooth = np.zeros(n); det = np.zeros(n); I1 = np.zeros(n); Q1 = np.zeros(n)
    jI = np.zeros(n); jQ = np.zeros(n); I2 = np.zeros(n); Q2 = np.zeros(n)
    Re_ = np.zeros(n); Im_ = np.zeros(n); per = np.zeros(n); sp_ = np.zeros(n)
    ph = np.zeros(n)
    for i in range(min(6, n)):
        mama[i] = close[i]; fama[i] = close[i]; per[i] = 6.0; sp_[i] = 6.0
    for i in range(6, n):
        smooth[i] = (4*close[i]+3*close[i-1]+2*close[i-2]+close[i-3])/10.0
        adj = 0.075*per[i-1]+0.54
        det[i] = (0.0962*smooth[i]+0.5769*smooth[max(0,i-2)]-0.5769*smooth[max(0,i-4)]-0.0962*smooth[max(0,i-6)])*adj
        I1[i] = det[max(0,i-3)]
        Q1[i] = (0.0962*det[i]+0.5769*det[max(0,i-2)]-0.5769*det[max(0,i-4)]-0.0962*det[max(0,i-6)])*adj
        jI[i] = (0.0962*I1[i]+0.5769*I1[max(0,i-2)]-0.5769*I1[max(0,i-4)]-0.0962*I1[max(0,i-6)])*adj
        jQ[i] = (0.0962*Q1[i]+0.5769*Q1[max(0,i-2)]-0.5769*Q1[max(0,i-4)]-0.0962*Q1[max(0,i-6)])*adj
        I2[i] = I1[i]-jQ[i]; Q2[i] = Q1[i]+jI[i]
        I2[i] = 0.2*I2[i]+0.8*I2[i-1]; Q2[i] = 0.2*Q2[i]+0.8*Q2[i-1]
        Re_[i] = I2[i]*I2[i-1]+Q2[i]*Q2[i-1]; Im_[i] = I2[i]*Q2[i-1]-Q2[i]*I2[i-1]
        Re_[i] = 0.2*Re_[i]+0.8*Re_[i-1]; Im_[i] = 0.2*Im_[i]+0.8*Im_[i-1]
        per[i] = (2*np.pi/np.arctan(Im_[i]/Re_[i])) if (Im_[i]!=0 and Re_[i]!=0) else per[i-1]
        if per[i] > 1.5*per[i-1]: per[i] = 1.5*per[i-1]
        if per[i] < 0.67*per[i-1]: per[i] = 0.67*per[i-1]
        if per[i] < 6.0: per[i] = 6.0
        if per[i] > 50.0: per[i] = 50.0
        per[i] = 0.2*per[i]+0.8*per[i-1]; sp_[i] = 0.33*per[i]+0.67*sp_[i-1]
        ph[i] = (np.arctan(Q1[i]/I1[i])*180.0/np.pi) if I1[i]!=0 else ph[i-1]
        dp = ph[i-1]-ph[i]
        if dp < 1.0: dp = 1.0
        alpha = 0.5/dp  # fl=0.5 placeholder, actual alpha set per combo
        if alpha < 0.05: alpha = 0.05
        if alpha > 0.5: alpha = 0.5
        mama[i] = alpha*close[i]+(1-alpha)*mama[i-1]
        fama[i] = 0.5*alpha*mama[i]+(1-0.5*alpha)*fama[i-1]
    return mama, fama



def _compute_kama(close, er_p, fast_sc, slow_sc):
    """Precompute KAMA array for given parameters."""
    n = len(close)
    kama = np.full(n, np.nan, dtype=np.float64)
    if n < er_p + 2:
        return kama
    fc = 2.0/(fast_sc+1.0); sc_v = 2.0/(slow_sc+1.0)
    kama[er_p-1] = close[er_p-1]
    for i in range(er_p, n):
        d = abs(close[i]-close[i-er_p]); v = 0.0
        for j in range(1, er_p+1):
            v += abs(close[i-j+1]-close[i-j])
        er = d/v if v > 0 else 0.0; sc2 = (er*(fc-sc_v)+sc_v)**2
        kama[i] = kama[i-1]+sc2*(close[i]-kama[i-1])
    return kama


# =====================================================================
#  Core fill/exit/MTM helpers with leverage
# =====================================================================


def _deploy(tr, pfrac):
    """Deploy capital: tr * pfrac, capped to prevent runaway sizing.

    tr: treasury ratio (available capital, 1.0 = initial)
    pfrac: position fraction (0.25 = 25% per trade, >1.0 = leveraged)
    Returns: capital amount to deploy (always >= 0, <= tr for non-leveraged)
    """
    d = tr * pfrac
    # Cap: don't over-deploy when treasury has grown beyond initial
    if tr > 1.0 and d > pfrac:
        d = pfrac
    # Safety: deployed amount should never be negative
    if d < 0.0:
        d = 0.0
    return d



def _fx_lev(pend, pos, ep, oi, tr, sb, ss, cm, lev, daily_cost, dc_short, pfrac,
            funding_rate=None):
    if pos != 0:
        deployed = _deploy(tr, pfrac)
        if funding_rate is None:
            cost = deployed * daily_cost
        else:
            # Historical: long pays a positive rate, short receives it.
            cost = deployed * lev * float(funding_rate) * (1.0 if pos > 0 else -1.0)
        if pos < 0:
            cost += deployed * dc_short
        tr -= cost
        if tr < 0.01:
            return 0, 0.0, 0.01, 0, 1
    if pend == 0:
        return pos, ep, tr, 0, 0
    tc = 0; liq = 0
    if abs(pend) >= 2:
        deployed = _deploy(tr, pfrac)
        if pos == 1 and ep > 0:
            raw = (oi * ss * (1.0 - cm)) / (ep * (1.0 + cm))
            pnl = (raw - 1.0) * lev
            tr += deployed * pnl
            if tr < 0.01:
                tr = 0.01
            tc = 1
        elif pos == -1 and ep > 0 and oi > 0:
            raw = (ep * (1.0 - cm)) / (oi * sb * (1.0 + cm))
            pnl = (raw - 1.0) * lev
            tr += deployed * pnl
            if tr < 0.01:
                tr = 0.01
            tc = 1
        pos = 0
    if pend == 1 or pend == 3:
        ep = oi * sb; pos = 1
    elif pend == -1 or pend == -3:
        ep = oi * ss; pos = -1
    return pos, ep, tr, tc, liq



def _sl_exit(pos, ep, tr, oi, hi, li, sb, ss, cm, lev, sl, pfrac, sl_slip):
    """Same rule as the Rust kernels' sl_exit: trigger on the bar's adverse
    extreme, book max(sl, loss at the open) + sl_slip."""
    if pos == 0 or ep <= 0:
        return pos, ep, tr, 0

    def pnl_at(px):
        if pos == 1:
            return ((px * ss * (1.0 - cm)) / (ep * (1.0 + cm)) - 1.0) * lev
        denom = px * sb * (1.0 + cm)
        return (((ep * (1.0 - cm)) / denom if denom > 0 else 1.0) - 1.0) * lev

    if pnl_at(li if pos == 1 else hi) >= -sl:
        return pos, ep, tr, 0
    actual_loss = max(sl, -pnl_at(oi)) + sl_slip
    tr -= _deploy(tr, pfrac) * actual_loss
    if tr < 0.01:
        tr = 0.01
    return 0, 0.0, tr, 1



def _mtm_lev(pos, tr, ci, ep, sb, ss, cm, lev, sl, pfrac):
    deployed = _deploy(tr, pfrac)
    if pos == 1 and ep > 0:
        raw = (ci * ss * (1 - cm)) / (ep * (1 + cm))
        pnl = (raw - 1.0) * lev
        pnl = max(pnl, -sl)
        return tr + deployed * pnl
    if pos == -1 and ep > 0 and ci > 0:
        raw = (ep * (1 - cm)) / (ci * sb * (1 + cm))
        pnl = (raw - 1.0) * lev
        pnl = max(pnl, -sl)
        return tr + deployed * pnl
    return tr


# =====================================================================
#  Common epilogue helper — used by equity kernels
# =====================================================================


def _close_pos(pos, ep, tr, c_last, sb, ss, cm, lev, pfrac):
    """Close any open position at the last bar. Returns (tr, extra_trades)."""
    if ep <= 0:
        return tr, 0
    if pos == 1:
        raw = (c_last * ss * (1 - cm)) / (ep * (1 + cm))
        dep = _deploy(tr, pfrac); tr += dep * ((raw - 1.0) * lev)
        return max(0.01, tr), 1
    if pos == -1:
        raw = (ep * (1 - cm)) / (c_last * sb * (1 + cm))
        dep = _deploy(tr, pfrac); tr += dep * ((raw - 1.0) * lev)
        return max(0.01, tr), 1
    return tr, 0



def _equity_from_fused_positions(fused_pos, c, o, h, l, sb, ss, cm, lev, dc, dc_short, sl, pfrac, sl_slip,
                               funding=None):
    """Compute equity from a pre-computed fused position series.

    fused_pos[i] is the target position decided after bar i; execution
    at bar i+1's open — matching the kernel convention.

    Parameters
    ----------
    h, l : array
        High and low prices for intra-bar stop-loss checks via _sl_exit().
    """
    n = len(c)
    if n == 0:
        return 0.0, 0.0, 0, np.ones(0, dtype=np.float64), 0
    eq_arr = np.ones(n, dtype=np.float64)
    pos = 0; ep = 0.0; tr = 1.0; pk = 1.0; mdd = 0.0; nt = 0

    for i in range(1, n):
        target = fused_pos[i - 1]

        if target == pos:
            pend = 0
        elif pos == 0:
            pend = int(target)
        elif target == 0:
            pend = 2
        elif target == 1:
            pend = 3
        elif target == -1:
            pend = -3
        else:
            pend = 0

        fr = None if funding is None else float(funding[i])
        pos, ep, tr, tc, liq = _fx_lev(pend, pos, ep, o[i], tr, sb, ss, cm, lev, dc, dc_short, pfrac,
                                      funding_rate=fr)
        nt += tc

        if liq:
            pos = 0; ep = 0.0; eq_arr[i] = tr; continue

        pos, ep, tr, tc2 = _sl_exit(pos, ep, tr, o[i], h[i], l[i], sb, ss, cm, lev, sl, pfrac, sl_slip)
        nt += tc2

        eq = _mtm_lev(pos, tr, c[i], ep, sb, ss, cm, lev, sl, pfrac)
        eq_arr[i] = eq

        if eq > pk:
            pk = eq
        dd_ = (pk - eq) / pk * 100.0 if pk > 0 else 0.0
        if dd_ > mdd:
            mdd = dd_

    fpos = pos
    tr, tc = _close_pos(pos, ep, tr, c[n - 1], sb, ss, cm, lev, pfrac)
    nt += tc
    eq_arr[n - 1] = tr

    return (tr - 1.0) * 100.0, mdd, nt, eq_arr, fpos


# =====================================================================
#  Config translation
# =====================================================================

POSITION_FRAC: Dict[int, float] = {
    1: 1.0, 2: 0.90, 4: 0.70, 5: 0.60,
    10: 0.40, 20: 0.25, 50: 0.15,
}


def scale_funding_for_leverage(daily_rate: float, leverage: float, bars_per_day: float) -> float:
    """Per-bar funding as a fraction of deployed margin, with a leverage surcharge.

    ``daily_rate / bars_per_day * leverage * (1 + 0.02 * leverage)`` for
    ``leverage > 1``, else ``daily_rate / bars_per_day``.  The ``leverage``
    factor converts the notional rate into a rate on margin; the
    ``1 + 0.02 * leverage`` surcharge is a heuristic for higher funding at
    high margin utilization (+6% at 3x, +20% at 10x), not an exchange rule.
    """
    per_bar = daily_rate / bars_per_day if bars_per_day > 0 else daily_rate
    if leverage > 1.0:
        per_bar *= leverage * (1.0 + 0.02 * leverage)
    return per_bar


def config_to_kernel_costs(config: BacktestConfig) -> Dict[str, float]:
    """Translate BacktestConfig into the flat cost params kernels expect.

    Kernel cost model (``rust/src/kernels/helpers.rs``, mirrored by the
    Python helpers above).  ``tr`` is equity as a multiple of initial capital.

    * Fills: a signal on bar i's close fills at bar i+1's open (the
      ``market_fill_mode`` field is ignored).  Entries/exits pay slippage
      ``sb = 1 + buy_bps * sqrt(lev)`` / ``ss = 1 - sell_bps * sqrt(lev)``.
    * Commission ``cm``: one rate charged on both legs, P&L ratio
      ``(exit * (1 - cm)) / (entry * (1 + cm))``.  It is the mean of
      ``effective_commission_pct_buy/sell`` — the rates the Python engines
      charge — so a round trip costs buy + sell.  Fixed and per-share
      commissions are not modelled.
    * Sizing: a trade deploys ``tr * pfrac`` of margin, capped at ``pfrac``
      once ``tr > 1``, and earns ``deployed * price_return * lev``.  Profits
      therefore never grow position size (no compounding above initial
      equity) while losses shrink it.  With ``auto_scale_position_fraction``
      and ``position_fraction == 1``, ``pfrac`` comes from ``POSITION_FRAC``.
    * Funding: default crypto research uses a per-bar historical rate,
      signed by position (long pays a positive rate, short receives it).
      ``funding_mode='constant_unsigned'`` keeps the old stress in ``dc``:
      every bar a position is open, long or short, pays ``deployed * dc``.
      With ``funding_leverage_scaling`` a ``1 + 0.02 * lev`` surcharge is
      added (``scale_funding_for_leverage``).
    * Borrow ``dc_short``: shorts also pay ``short_borrow_rate_annual``
      per bar on notional (``borrow_rates_by_symbol`` is not used).
    * Stop ``sl``: after the open fill, a position whose *leveraged* loss at
      the bar's low (long) / high (short) exceeds ``sl`` — a price move of
      about ``sl / lev`` — is closed.  The booked loss is
      ``max(sl, loss at the bar's open) + sl_slip`` of deployed margin, so a
      gap through the stop costs the gap, not just ``sl``.  Without
      ``stop_loss_pct`` the stop is ``liquidation_threshold_pct``, which also
      caps ``stop_loss_pct`` when ``lev > 1``; there is no other margin or
      liquidation model.  Take-profit and trailing stops are not modelled.
    * ``tr`` is floored at 0.01.
    """
    lev = config.leverage
    sb = 1.0 + config.effective_slippage_bps("buy") / 10000.0
    ss = 1.0 - config.effective_slippage_bps("sell") / 10000.0
    cm = 0.5 * (config.effective_commission_pct_buy + config.effective_commission_pct_sell)

    bpd = getattr(config, "bars_per_day", 1.0)
    funding_mode = getattr(config, "funding_mode", "constant_unsigned")
    if funding_mode == "historical":
        dc = 0.0
    elif config.funding_leverage_scaling:
        dc = scale_funding_for_leverage(config.daily_funding_rate, lev, bpd)
    else:
        dc = config.daily_funding_rate / bpd * lev if bpd > 0 else config.daily_funding_rate * lev
    dc *= float(getattr(config, "funding_scale", 1.0))
    bpy = getattr(config, "bars_per_year", 252.0)
    dc_short = config.short_borrow_rate_annual / bpy * lev if bpy > 0 else 0.0

    sl = config.stop_loss_pct if config.stop_loss_pct is not None else config.liquidation_threshold_pct
    if lev > 1:
        sl = min(sl, config.liquidation_threshold_pct)
    pfrac = config.position_fraction
    if config.auto_scale_position_fraction and pfrac == 1.0 and lev > 1:
        pfrac = POSITION_FRAC.get(int(lev), max(0.10, 1.0 / math.sqrt(lev)))
    sl_slip = config.stop_loss_slippage_pct

    _warn_kernel_ignored_fields(config)
    return {
        "sb": sb, "ss": ss, "cm": cm, "lev": lev,
        "dc": dc, "dc_short": dc_short, "sl": sl, "pfrac": pfrac, "sl_slip": sl_slip,
        "bars_per_year": bpy,
        "funding_mode": funding_mode,
        "funding_scale": float(getattr(config, "funding_scale", 1.0)),
    }


def _warn_kernel_ignored_fields(config: BacktestConfig) -> None:
    ignored = [
        name for name, active in (
            ("commission_fixed_buy/sell", config.commission_fixed_buy > 0 or config.commission_fixed_sell > 0),
            ("slippage_fixed_buy/sell", config.slippage_fixed_buy > 0 or config.slippage_fixed_sell > 0),
            ("take_profit_pct", bool(config.take_profit_pct)),
            ("trailing_stop_pct", config.trailing_stop_pct is not None),
            ("market_fill_mode='current_close'", config.market_fill_mode == "current_close"),
            ("impact_bps_buy/sell_coeff", config.impact_bps_buy_coeff > 0 or config.impact_bps_sell_coeff > 0),
            ("max_participation_rate", config.max_participation_rate < 1.0),
            ("borrow_rates_by_symbol", bool(config.borrow_rates_by_symbol)),
        ) if active
    ]
    if ignored:
        warnings.warn(
            f"Rust kernels ignore {', '.join(ignored)}; only the Python engines apply them",
            stacklevel=3,
        )

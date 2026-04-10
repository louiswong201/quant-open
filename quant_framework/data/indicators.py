"""
Vectorised technical indicator engine.

Pure NumPy/Python implementations — no Numba dependency.
Loop-based kernels are kept as plain Python where vectorisation
would not produce identical numerical results or would add complexity
without meaningful benefit.

Fallback hierarchy: Rust (quant_core) > Python.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Optional

NUMBA_AVAILABLE = False

try:
    import quant_core as _qc
    _RUST_AVAILABLE = True
except ImportError:
    _RUST_AVAILABLE = False


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """O(n) rolling mean using cumsum."""
    n = len(arr)
    result = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n == 0 or n < window:
        return result
    s = 0.0
    for i in range(window):
        s += arr[i]
    result[window - 1] = s / window
    for i in range(window, n):
        s += arr[i] - arr[i - window]
        result[i] = s / window
    return result


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    """Welford-style numerically stable rolling std.

    Maintains running mean (M) and sum-of-squared-deviations (S) to avoid
    catastrophic cancellation from ``s2/n - mean^2``.
    """
    n = len(arr)
    result = np.full(n, np.nan, dtype=np.float64)
    if window <= 0 or n == 0 or n < window:
        return result
    mean = 0.0
    m2 = 0.0
    for i in range(window):
        delta = arr[i] - mean
        mean += delta / (i + 1)
        m2 += delta * (arr[i] - mean)
    result[window - 1] = np.sqrt(m2 / window) if m2 >= 0.0 else 0.0
    for i in range(window, n):
        old = arr[i - window]
        new = arr[i]
        old_mean = mean
        mean += (new - old) / window
        m2 += (new - old) * (new - mean + old - old_mean)
        result[i] = np.sqrt(m2 / window) if m2 >= 0.0 else 0.0
    return result


def _rsi(prices: np.ndarray, period: int) -> np.ndarray:
    """RSI using Wilder smoothing."""
    n = len(prices)
    rsi = np.full(n, np.nan, dtype=np.float64)

    if n < period + 1:
        return rsi

    deltas = np.diff(prices.astype(np.float64))
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    if avg_loss == 0:
        rsi[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period

        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


def _macd(prices: np.ndarray, fast: int, slow: int, signal: int) -> tuple:
    """MACD using single-pass EMA loops."""
    n = len(prices)

    fast_alpha = 2.0 / (fast + 1.0)
    slow_alpha = 2.0 / (slow + 1.0)
    signal_alpha = 2.0 / (signal + 1.0)

    fast_ema = np.full(n, np.nan, dtype=np.float64)
    slow_ema = np.full(n, np.nan, dtype=np.float64)

    fast_ema[0] = slow_ema[0] = float(prices[0])
    for i in range(1, n):
        fast_ema[i] = fast_alpha * prices[i] + (1.0 - fast_alpha) * fast_ema[i - 1]
        slow_ema[i] = slow_alpha * prices[i] + (1.0 - slow_alpha) * slow_ema[i - 1]

    macd = fast_ema - slow_ema

    signal_line = np.full(n, np.nan, dtype=np.float64)
    signal_line[0] = macd[0]
    for i in range(1, n):
        signal_line[i] = signal_alpha * macd[i] + (1.0 - signal_alpha) * signal_line[i - 1]

    histogram = macd - signal_line

    return macd, signal_line, histogram


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """ATR: rolling mean of True Range."""
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)
    return _rolling_mean(tr, period)


def _cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """O(N) CCI using rolling cumsum for SMA and two-pass mean-deviation."""
    n = len(close)
    tp = (high + low + close) / 3.0
    cci = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return cci
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for i in range(n):
        cs[i + 1] = cs[i] + tp[i]
    inv_p = 1.0 / period
    for i in range(period - 1, n):
        sma = (cs[i + 1] - cs[i - period + 1]) * inv_p
        mad = 0.0
        for j in range(i - period + 1, i + 1):
            mad += abs(tp[j] - sma)
        mad *= inv_p
        if mad > 1e-12:
            cci[i] = (tp[i] - sma) / (0.015 * mad)
        else:
            cci[i] = 0.0
    return cci


def _rolling_max_deque(arr: np.ndarray, w: int) -> np.ndarray:
    """O(N) rolling max using a monotonic deque (indices stored in int array)."""
    n = len(arr)
    out = np.full(n, np.nan)
    dq = np.empty(n, dtype=np.int64)
    head = 0
    tail = 0
    for i in range(n):
        while head < tail and arr[dq[tail - 1]] <= arr[i]:
            tail -= 1
        dq[tail] = i
        tail += 1
        if dq[head] <= i - w:
            head += 1
        if i >= w - 1:
            out[i] = arr[dq[head]]
    return out


def _rolling_min_deque(arr: np.ndarray, w: int) -> np.ndarray:
    """O(N) rolling min using a monotonic deque."""
    n = len(arr)
    out = np.full(n, np.nan)
    dq = np.empty(n, dtype=np.int64)
    head = 0
    tail = 0
    for i in range(n):
        while head < tail and arr[dq[tail - 1]] >= arr[i]:
            tail -= 1
        dq[tail] = i
        tail += 1
        if dq[head] <= i - w:
            head += 1
        if i >= w - 1:
            out[i] = arr[dq[head]]
    return out


def _willr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """O(N) Williams %R using monotonic-deque rolling max/min."""
    n = len(close)
    out = np.full(n, np.nan)
    hh = _rolling_max_deque(high, period)
    ll = _rolling_min_deque(low, period)
    for i in range(period - 1, n):
        r = hh[i] - ll[i]
        if r > 1e-12:
            out[i] = -100.0 * (hh[i] - close[i]) / r
        else:
            out[i] = -50.0
    return out


def _stoch(high: np.ndarray, low: np.ndarray, close: np.ndarray, k_period: int, d_period: int) -> tuple:
    """O(N) Stochastic using monotonic-deque rolling max/min + cumsum SMA."""
    n = len(close)
    k = np.full(n, np.nan)
    hh = _rolling_max_deque(high, k_period)
    ll = _rolling_min_deque(low, k_period)
    for i in range(k_period - 1, n):
        r = hh[i] - ll[i]
        if r > 1e-12:
            k[i] = 100.0 * (close[i] - ll[i]) / r
        else:
            k[i] = 50.0
    d = np.full(n, np.nan)
    if d_period <= 1:
        for i in range(k_period - 1, n):
            d[i] = k[i]
        return k, d
    cs = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        cs[i + 1] = cs[i] + (k[i] if not np.isnan(k[i]) else 0.0)
    inv_d = 1.0 / d_period
    start = k_period - 1 + d_period - 1
    for i in range(start, n):
        d[i] = (cs[i + 1] - cs[i - d_period + 1]) * inv_d
    return k, d


def _adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """ADX(period): TR/+DM/-DM Wilder smoothing -> +DI/-DI -> DX -> ADX Wilder smoothing."""
    n = len(close)
    if n < period + period:
        return np.full(n, np.nan)
    tr = np.empty(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        if up > down and up > 0:
            plus_dm[i] = up
        if down > up and down > 0:
            minus_dm[i] = down
    atr = np.full(n, np.nan)
    smooth_plus = np.mean(plus_dm[1:period])
    smooth_minus = np.mean(minus_dm[1:period])
    atr[period - 1] = np.mean(tr[1:period])
    plus_di = np.full(n, np.nan)
    minus_di = np.full(n, np.nan)
    if atr[period - 1] > 1e-12:
        plus_di[period - 1] = 100.0 * smooth_plus / atr[period - 1]
        minus_di[period - 1] = 100.0 * smooth_minus / atr[period - 1]
    else:
        plus_di[period - 1] = 0.0
        minus_di[period - 1] = 0.0
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
        smooth_plus = (smooth_plus * (period - 1) + plus_dm[i]) / period
        smooth_minus = (smooth_minus * (period - 1) + minus_dm[i]) / period
        if atr[i] > 1e-12:
            plus_di[i] = 100.0 * smooth_plus / atr[i]
            minus_di[i] = 100.0 * smooth_minus / atr[i]
        else:
            plus_di[i] = plus_di[i - 1]
            minus_di[i] = minus_di[i - 1]
    dx = np.full(n, np.nan)
    for i in range(period, n):
        di_sum = plus_di[i] + minus_di[i]
        if di_sum > 1e-12:
            dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / di_sum
        else:
            dx[i] = 0.0
    adx = np.full(n, np.nan)
    adx[2 * period - 1] = np.mean(dx[period : 2 * period])
    for i in range(2 * period, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return adx


def _ema(prices: np.ndarray, period: int) -> np.ndarray:
    """EMA. O(n) single pass."""
    n = len(prices)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or period <= 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = prices[0]
    for i in range(1, n):
        out[i] = alpha * prices[i] + (1.0 - alpha) * out[i - 1]
    return out


# ---------------------------------------------------------------------------
# Legacy aliases — kept so any external code referencing the old names
# continues to work without changes.
# ---------------------------------------------------------------------------
_rolling_mean_numba = _rolling_mean
_rolling_std_numba = _rolling_std
_rsi_numba = _rsi
_macd_numba = _macd
_atr_numba = _atr
_cci_numba = _cci
_willr_numba = _willr
_stoch_numba = _stoch
_adx_numba = _adx
_ema_numba = _ema

# Legacy numpy aliases (identical implementations now)
_atr_numpy = _atr
_cci_numpy = _cci
_willr_numpy = _willr
_stoch_numpy = _stoch
_adx_numpy = _adx
_rsi_numpy = _rsi
_macd_numpy = _macd


class VectorizedIndicators:
    """Vectorised technical indicator engine."""

    @staticmethod
    def calculate_all(data: pd.DataFrame, indicators: Optional[Dict] = None) -> pd.DataFrame:
        """
        批量计算所有技术指标（原地写入 data 的列，不复制 DataFrame；若需保留原表请调用方先 copy）。

        Args:
            data: 价格数据（必须包含 close 列），会被原地添加指标列
            indicators: 指标配置字典，例如：
                {
                    'ma': [5, 10, 20],
                    'rsi': {'period': 14},
                    'macd': {'fast': 12, 'slow': 26, 'signal': 9},
                    'bb': {'period': 20, 'std': 2},
                    'atr': {'period': 14},
                    'cci': {'period': 20},
                    'willr': {'period': 14},
                    'stoch': {'k_period': 14, 'd_period': 3},
                    'adx': {'period': 14},
                }
                含 high/low 时会计算 atr/cci/willr/stoch/adx。

        Returns:
            包含所有指标的DataFrame
        """
        # In-place modification: adds indicator columns to the input DataFrame.
        # Caller should pass data.copy() if they want to preserve the original.
        df = data
        close = np.ascontiguousarray(df["close"].values, dtype=np.float64)

        if indicators is None:
            indicators = {
                'ma': [5, 10, 20],
                'rsi': {'period': 14},
                'macd': {'fast': 12, 'slow': 26, 'signal': 9},
                'bb': {'period': 20, 'std': 2},
                'atr': {'period': 14},
                'cci': {'period': 20},
                'willr': {'period': 14},
                'stoch': {'k_period': 14, 'd_period': 3},
                'adx': {'period': 14},
            }
        has_hl = "high" in df.columns and "low" in df.columns
        high = np.ascontiguousarray(df["high"].values, dtype=np.float64) if has_hl else None
        low = np.ascontiguousarray(df["low"].values, dtype=np.float64) if has_hl else None

        # 移动平均线
        if 'ma' in indicators:
            periods = indicators['ma']
            if isinstance(periods, list):
                uniq_periods = sorted({int(p) for p in periods if int(p) > 0})
                for period in uniq_periods:
                    df[f'ma{period}'] = VectorizedIndicators.ma(close, period)

        # RSI
        if 'rsi' in indicators:
            rsi_config = indicators['rsi']
            period = rsi_config.get('period', 14) if isinstance(rsi_config, dict) else rsi_config
            df['rsi'] = VectorizedIndicators.rsi(close, period)

        # MACD
        if 'macd' in indicators:
            macd_config = indicators['macd']
            if isinstance(macd_config, dict):
                fast = macd_config.get('fast', 12)
                slow = macd_config.get('slow', 26)
                signal = macd_config.get('signal', 9)
            else:
                fast, slow, signal = 12, 26, 9
            macd, signal_line, histogram = VectorizedIndicators.macd(close, fast, slow, signal)
            df['macd'] = macd
            df['macd_signal'] = signal_line
            df['macd_hist'] = histogram

        # 布林带
        if 'bb' in indicators:
            bb_config = indicators['bb']
            if isinstance(bb_config, dict):
                period = bb_config.get('period', 20)
                std = bb_config.get('std', 2)
            else:
                period, std = 20, 2
            upper, middle, lower = VectorizedIndicators.bollinger_bands(close, period, std)
            df['bb_upper'] = upper
            df['bb_middle'] = middle
            df['bb_lower'] = lower

        # ATR / CCI / Williams %R / Stochastic / ADX（需 high/low）
        if has_hl:
            if 'atr' in indicators:
                atr_cfg = indicators['atr']
                period = atr_cfg.get('period', 14) if isinstance(atr_cfg, dict) else 14
                df['atr'] = VectorizedIndicators.atr(high, low, close, period)
            if 'cci' in indicators:
                cci_cfg = indicators['cci']
                period = cci_cfg.get('period', 20) if isinstance(cci_cfg, dict) else 20
                df['cci'] = VectorizedIndicators.cci(high, low, close, period)
            if 'willr' in indicators:
                wr_cfg = indicators['willr']
                period = wr_cfg.get('period', 14) if isinstance(wr_cfg, dict) else 14
                df['willr'] = VectorizedIndicators.willr(high, low, close, period)
            if 'stoch' in indicators:
                sc = indicators['stoch']
                kp = sc.get('k_period', 14) if isinstance(sc, dict) else 14
                dp = sc.get('d_period', 3) if isinstance(sc, dict) else 3
                sk, sd = VectorizedIndicators.stoch(high, low, close, kp, dp)
                df['stoch_k'] = sk
                df['stoch_d'] = sd
            if 'adx' in indicators:
                adx_cfg = indicators['adx']
                period = adx_cfg.get('period', 14) if isinstance(adx_cfg, dict) else 14
                df['adx'] = VectorizedIndicators.adx(high, low, close, period)

        return df

    @staticmethod
    def ma(prices: np.ndarray, window: int) -> np.ndarray:
        """移动平均线。优先 Rust > Python。"""
        if _RUST_AVAILABLE:
            return np.asarray(_qc.rust_rolling_mean(np.ascontiguousarray(prices, dtype=np.float64), window))
        return _rolling_mean(np.ascontiguousarray(prices, dtype=np.float64), window)

    @staticmethod
    def rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
        """相对强弱指标。优先 Rust > Python。"""
        if _RUST_AVAILABLE:
            return np.asarray(_qc.rust_rsi(np.ascontiguousarray(prices, dtype=np.float64), period))
        return _rsi(np.ascontiguousarray(prices, dtype=np.float64), period)

    @staticmethod
    def macd(prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
        """MACD指标。"""
        return _macd(np.ascontiguousarray(prices, dtype=np.float64), fast, slow, signal)

    @staticmethod
    def bollinger_bands(prices: np.ndarray, period: int = 20, std_dev: float = 2.0) -> tuple:
        """布林带。"""
        p = np.ascontiguousarray(prices, dtype=np.float64)
        middle = _rolling_mean(p, period)
        std = _rolling_std(p, period)
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower

    @staticmethod
    def ema(prices: np.ndarray, period: int) -> np.ndarray:
        """Exponential Moving Average — O(n) single pass."""
        p = np.ascontiguousarray(prices, dtype=np.float64)
        if _RUST_AVAILABLE:
            return np.asarray(_qc.rust_ema(p, period))
        return _ema(p, period)

    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """平均真实波幅。优先 Rust > Python。"""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        # Guard: return NaN array if data shorter than period
        if len(c) < period:
            return np.full(len(c), np.nan, dtype=np.float64)
        if _RUST_AVAILABLE:
            return np.asarray(_qc.rust_atr(h, l, c, period))
        return _atr(h, l, c, period)

    @staticmethod
    def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
        """商品通道指数 CCI。"""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        return _cci(h, l, c, period)

    @staticmethod
    def willr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """Williams %R。"""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        return _willr(h, l, c, period)

    @staticmethod
    def stoch(high: np.ndarray, low: np.ndarray, close: np.ndarray, k_period: int = 14, d_period: int = 3) -> tuple:
        """随机指标 %K / %D。"""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        return _stoch(h, l, c, k_period, d_period)

    @staticmethod
    def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        """平均趋向指数 ADX。"""
        h = np.ascontiguousarray(high, dtype=np.float64)
        l = np.ascontiguousarray(low, dtype=np.float64)
        c = np.ascontiguousarray(close, dtype=np.float64)
        return _adx(h, l, c, period)


def indicator_warmup_bars(indicator_name: str, period: int = 14, **kwargs) -> int:
    """Return the minimum warmup bars needed before an indicator produces valid output.

    This is CRITICAL for correct backtesting: using indicator values before
    they have enough history produces garbage signals (NaN or unstable values).

    ADX specifically needs 2*period+1 bars (first period for TR/DM smoothing,
    second period for DX smoothing, +1 for the initial bar).

    Args:
        indicator_name: One of 'ma', 'ema', 'rsi', 'macd', 'bb', 'atr', 'cci',
                        'willr', 'stoch', 'adx', 'kama', 'mesa'
        period: The primary period parameter of the indicator.

    Returns:
        Minimum number of bars before the indicator is valid.
    """
    name = indicator_name.lower()
    if name in ('ma', 'sma', 'rolling_mean', 'rolling_std'):
        return period
    elif name in ('ema',):
        # EMA needs ~3x period to converge within 5% of true value
        return period * 3
    elif name in ('rsi',):
        # Wilder RSI: period for initial average + stability buffer
        return period + 1
    elif name in ('macd',):
        slow = kwargs.get('slow', 26)
        signal = kwargs.get('signal', 9)
        return slow + signal  # Need slow EMA warmup + signal line warmup
    elif name in ('bb', 'bollinger'):
        return period
    elif name in ('atr',):
        return period + 1  # First ATR needs period bars of TR
    elif name in ('cci',):
        return period
    elif name in ('willr', 'williams_r'):
        return period
    elif name in ('stoch', 'stochastic'):
        k_period = kwargs.get('k_period', period)
        d_period = kwargs.get('d_period', 3)
        return k_period + d_period
    elif name in ('adx',):
        # ADX = EMA of DX, which requires EMA of +DI/-DI
        # Total: 2*period + 1 (first period for DI smoothing, second for DX)
        return 2 * period + 1
    elif name in ('kama',):
        return period + 10  # KAMA needs period for ER + extra for convergence
    elif name in ('mesa', 'mama', 'fama'):
        return 50  # MESA/Hilbert needs ~50 bars for phase estimation
    else:
        # Conservative default: 2x period
        return period * 2

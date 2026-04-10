"""
Unified Alpha Factor API — Rust-first, Numba-fallback.

Usage:
    from quant_framework.alpha.rust_alpha import AlphaFactors

    # Order Flow
    ofi = AlphaFactors.ofi(high, low, close, volume, window=20)
    vpin = AlphaFactors.vpin(close, volume, n_buckets=50)
    ti = AlphaFactors.trade_imbalance(close, volume, window=20)

    # Volatility
    yz = AlphaFactors.yang_zhang_vol(open_, high, low, close, window=20)
    vov = AlphaFactors.vol_of_vol(close, vol_window=20, vov_window=20)
    vr = AlphaFactors.vol_ratio(close, fast_window=10, slow_window=60)

    # Cross-Asset
    beta = AlphaFactors.rolling_beta(close_asset, close_bench, window=60)
    corr = AlphaFactors.rolling_correlation(close_a, close_b, window=30)
    ll = AlphaFactors.lead_lag_ratio(close_a, close_b, window=30)

All functions return numpy arrays. Rust is used when available (10-50x faster),
with automatic fallback to Numba kernels.
"""
from __future__ import annotations

import numpy as np

# Try Rust backend
try:
    import quant_core as _rc
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

# Numba fallback
from .order_flow import _ofi_numba, _vpin_numba, _trade_imbalance_numba
from .volatility import _yang_zhang_vol_numba, _vol_of_vol_numba, _vol_ratio_numba
from .cross_asset import _rolling_beta_numba, _rolling_correlation_numba, _lead_lag_ratio_numba, _to_returns


def _f64(arr: np.ndarray) -> np.ndarray:
    """Ensure contiguous float64."""
    return np.ascontiguousarray(arr, dtype=np.float64)


class AlphaFactors:
    """Unified alpha factor API — Rust-first, Numba-fallback."""

    # ==================================================================
    #  Order Flow
    # ==================================================================

    @staticmethod
    def ofi(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        window: int = 20,
    ) -> np.ndarray:
        """Order Flow Imbalance — rolling sum of bar-level directional volume."""
        if _HAS_RUST:
            return _rc.rust_ofi(_f64(high), _f64(low), _f64(close), _f64(volume), window)
        return _ofi_numba(_f64(high), _f64(low), _f64(close), _f64(volume), window)

    @staticmethod
    def vpin(
        close: np.ndarray,
        volume: np.ndarray,
        n_buckets: int = 50,
    ) -> np.ndarray:
        """VPIN — probability of informed trading (volume-bucketed)."""
        if _HAS_RUST:
            return _rc.rust_vpin(_f64(close), _f64(volume), n_buckets)
        return _vpin_numba(_f64(close), _f64(volume), n_buckets)

    @staticmethod
    def trade_imbalance(
        close: np.ndarray,
        volume: np.ndarray,
        window: int = 20,
    ) -> np.ndarray:
        """Rolling trade imbalance — normalized buy/sell volume difference."""
        if _HAS_RUST:
            return _rc.rust_trade_imbalance(_f64(close), _f64(volume), window)
        return _trade_imbalance_numba(_f64(close), _f64(volume), window)

    # ==================================================================
    #  Volatility
    # ==================================================================

    @staticmethod
    def yang_zhang_vol(
        open_: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        window: int = 20,
    ) -> np.ndarray:
        """Yang-Zhang estimator — most efficient OHLC volatility measure."""
        if _HAS_RUST:
            return _rc.rust_yang_zhang_vol(_f64(open_), _f64(high), _f64(low), _f64(close), window)
        return _yang_zhang_vol_numba(_f64(open_), _f64(high), _f64(low), _f64(close), window)

    @staticmethod
    def vol_of_vol(
        close: np.ndarray,
        vol_window: int = 20,
        vov_window: int = 20,
    ) -> np.ndarray:
        """Volatility of volatility — measures vol process convexity."""
        if _HAS_RUST:
            return _rc.rust_vol_of_vol(_f64(close), vol_window, vov_window)
        return _vol_of_vol_numba(_f64(close), vol_window, vov_window)

    @staticmethod
    def vol_ratio(
        close: np.ndarray,
        fast_window: int = 10,
        slow_window: int = 60,
    ) -> np.ndarray:
        """Volatility ratio — fast/slow vol for regime detection."""
        if _HAS_RUST:
            return _rc.rust_vol_ratio(_f64(close), fast_window, slow_window)
        return _vol_ratio_numba(_f64(close), fast_window, slow_window)

    # ==================================================================
    #  Cross-Asset
    # ==================================================================

    @staticmethod
    def rolling_beta(
        close_asset: np.ndarray,
        close_benchmark: np.ndarray,
        window: int = 60,
    ) -> np.ndarray:
        """Rolling beta of asset vs benchmark."""
        if _HAS_RUST:
            return _rc.rust_rolling_beta(_f64(close_asset), _f64(close_benchmark), window)
        ret_a = _to_returns(_f64(close_asset))
        ret_b = _to_returns(_f64(close_benchmark))
        return _rolling_beta_numba(ret_a, ret_b, window)

    @staticmethod
    def rolling_correlation(
        close_a: np.ndarray,
        close_b: np.ndarray,
        window: int = 30,
    ) -> np.ndarray:
        """Rolling Pearson correlation between two assets' returns."""
        if _HAS_RUST:
            return _rc.rust_rolling_correlation(_f64(close_a), _f64(close_b), window)
        ret_a = _to_returns(_f64(close_a))
        ret_b = _to_returns(_f64(close_b))
        return _rolling_correlation_numba(ret_a, ret_b, window)

    @staticmethod
    def lead_lag_ratio(
        close_a: np.ndarray,
        close_b: np.ndarray,
        window: int = 30,
    ) -> np.ndarray:
        """Lead-lag ratio between two assets. >1 means A leads B."""
        if _HAS_RUST:
            return _rc.rust_lead_lag_ratio(_f64(close_a), _f64(close_b), window)
        ret_a = _to_returns(_f64(close_a))
        ret_b = _to_returns(_f64(close_b))
        return _lead_lag_ratio_numba(ret_a, ret_b, window)

    # ==================================================================
    #  Utility
    # ==================================================================

    @staticmethod
    def using_rust() -> bool:
        """Check if Rust backend is active."""
        return _HAS_RUST

    @staticmethod
    def available_factors() -> list[str]:
        """List all available alpha factors."""
        return [
            "ofi", "vpin", "trade_imbalance",
            "yang_zhang_vol", "vol_of_vol", "vol_ratio",
            "rolling_beta", "rolling_correlation", "lead_lag_ratio",
        ]

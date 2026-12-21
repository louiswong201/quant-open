"""Multi-exchange funding rate loader with parquet cache.

Supports Binance, OKX, and Bybit perpetual futures funding rates.
Each exchange settles funding every 8 hours; this module downloads
historical rates, caches to Parquet, and maps them to any bar interval.

Usage::

    loader = MultiExchangeFundingLoader(cache_dir="data/funding")

    # Single exchange (backward compatible)
    df = loader.download("BTC", "2024-01-01", "2024-12-31", exchange="binance")

    # All exchanges, merged with exchange column
    df = loader.download_all_exchanges("BTC", "2024-01-01", "2024-12-31")

    # Map to bar timestamps
    rates = loader.map_to_bars(df, bar_timestamps, interval="4h")
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exchange API endpoints (public, no auth required)
# ---------------------------------------------------------------------------

_BINANCE_FUNDING_HOSTS = (
    "https://fapi.binance.com",
    "https://www.binance.com",
)

_ENDPOINTS = {
    "binance": {
        "url": "https://fapi.binance.com/fapi/v1/fundingRate",
        "limit": 1000,
    },
    "okx": {
        "url": "https://www.okx.com/api/v5/public/funding-rate-history",
        "limit": 100,
    },
    "bybit": {
        "url": "https://api.bybit.com/v5/market/funding/history",
        "limit": 200,
    },
}


# ---------------------------------------------------------------------------
# Per-exchange download functions
# ---------------------------------------------------------------------------

def _download_binance(symbol: str, start_ms: int, end_ms: int) -> List[dict]:
    """Download funding rates from Binance Futures."""
    sym = symbol.upper()
    if not sym.endswith("USDT"):
        sym = f"{sym}USDT"
    limit = _ENDPOINTS["binance"]["limit"]
    rows = []
    current = start_ms
    hosts = list(_BINANCE_FUNDING_HOSTS)
    while current <= end_ms:
        params = {"symbol": sym, "startTime": current, "endTime": end_ms, "limit": limit}
        data = None
        last_err = None
        qs = "&".join(f"{k}={v}" for k, v in params.items())
        for host in list(hosts):
            url = f"{host}/fapi/v1/fundingRate"
            try:
                req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "quant-framework/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode())
                break
            except Exception as e:
                last_err = e
                code = getattr(e, "code", None)
                if code == 451 and host in hosts:
                    hosts.remove(host)
                    logger.warning("Binance funding HTTP 451 from %s, trying next host", host)
                    continue
                logger.warning("Binance funding fetch failed on %s: %s", host, e)
        if data is None:
            logger.warning("Binance funding fetch failed: %s", last_err)
            break
        if not isinstance(data, list) or not data:
            break
        for r in data:
            rows.append({
                "timestamp": pd.Timestamp(int(r["fundingTime"]), unit="ms", tz="UTC"),
                "funding_rate": float(r["fundingRate"]),
                "exchange": "binance",
            })
        current = int(data[-1]["fundingTime"]) + 1
        if len(data) < limit:
            break
    return rows


def _download_okx(symbol: str, start_ms: int, end_ms: int) -> List[dict]:
    """Download funding rates from OKX.

    OKX returns newest-first and uses 'after' param (fetch records older than this ts).
    """
    inst_id = f"{symbol.upper()}-USDT-SWAP"
    url = _ENDPOINTS["okx"]["url"]
    limit = _ENDPOINTS["okx"]["limit"]
    rows = []
    after_ts = ""  # OKX 'after' = fetch records with fundingTime < after_ts
    max_pages = 500
    for _ in range(max_pages):
        params = {"instId": inst_id, "limit": str(limit)}
        if after_ts:
            params["after"] = after_ts
        try:
            qs = "&".join(f"{k}={v}" for k, v in params.items())
            req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "quant-framework/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode())
        except Exception as e:
            logger.warning("OKX funding fetch failed: %s", e)
            break
        data = body.get("data", [])
        if not data:
            break
        reached_start = False
        for r in data:
            ts_ms = int(r["fundingTime"])
            if ts_ms < start_ms:
                reached_start = True
                break
            if ts_ms <= end_ms:
                rows.append({
                    "timestamp": pd.Timestamp(ts_ms, unit="ms", tz="UTC"),
                    "funding_rate": float(r["fundingRate"]),
                    "exchange": "okx",
                })
        if reached_start:
            break
        # Use oldest timestamp in this page as cursor for next page
        after_ts = data[-1]["fundingTime"]
        if len(data) < limit:
            break
    return rows


def _download_bybit(symbol: str, start_ms: int, end_ms: int) -> List[dict]:
    """Download funding rates from Bybit.

    Bybit returns newest-first with cursor-based pagination.
    Uses 'startTime' + 'endTime' params for date filtering.
    """
    sym = f"{symbol.upper()}USDT"
    url = _ENDPOINTS["bybit"]["url"]
    limit = _ENDPOINTS["bybit"]["limit"]
    rows = []
    cursor = ""
    max_pages = 500
    for _ in range(max_pages):
        params = {
            "category": "linear",
            "symbol": sym,
            "limit": str(limit),
            "startTime": str(start_ms),
            "endTime": str(end_ms),
        }
        if cursor:
            params["cursor"] = cursor
        try:
            qs = "&".join(f"{k}={v}" for k, v in params.items())
            req = urllib.request.Request(f"{url}?{qs}")
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode())
        except Exception as e:
            logger.warning("Bybit funding fetch failed: %s", e)
            break
        result = body.get("result", {})
        data = result.get("list", [])
        if not data:
            break
        for r in data:
            ts_ms = int(r["fundingRateTimestamp"])
            rows.append({
                "timestamp": pd.Timestamp(ts_ms, unit="ms", tz="UTC"),
                "funding_rate": float(r["fundingRate"]),
                "exchange": "bybit",
            })
        cursor = result.get("nextPageCursor", "")
        if not cursor or len(data) < limit:
            break
    return rows


_EXCHANGE_DOWNLOADERS = {
    "binance": _download_binance,
    "okx": _download_okx,
    "bybit": _download_bybit,
}


# ---------------------------------------------------------------------------
# Main class (backward compatible + multi-exchange)
# ---------------------------------------------------------------------------

class FundingRateLoader:
    """Backward-compatible single-exchange loader (Binance default)."""

    def __init__(self, cache_dir: str = "data/funding") -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def download(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
    ) -> pd.DataFrame:
        """Download from Binance (backward compatible)."""
        return MultiExchangeFundingLoader(str(self._cache_dir)).download(
            symbol, start, end, exchange="binance",
        )

    def _cache_path(self, symbol: str) -> Path:
        sym = symbol.upper().replace("USDT", "")
        return self._cache_dir / f"{sym}_funding.parquet"

    def download_and_cache(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
    ) -> pd.DataFrame:
        df = self.download(symbol, start, end)
        if not df.empty:
            df.to_parquet(self._cache_path(symbol), index=False)
        return df

    def load_or_download(self, symbol, start, end):
        """Load from cache if covers range, else download."""
        p = self._cache_path(symbol)
        if p.exists():
            df = pd.read_parquet(p)
            if not df.empty:
                ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
                cached_start = pd.Timestamp(df[ts_col].min())
                if cached_start.tzinfo is not None:
                    cached_start = cached_start.tz_localize(None)
                cached_end = pd.Timestamp(df[ts_col].max())
                if cached_end.tzinfo is not None:
                    cached_end = cached_end.tz_localize(None)
                req_start = pd.Timestamp(start)
                if req_start.tzinfo is not None:
                    req_start = req_start.tz_localize(None)
                req_end = pd.Timestamp(end)
                if req_end.tzinfo is not None:
                    req_end = req_end.tz_localize(None)
                if cached_start <= req_start and cached_end >= req_end:
                    return df
        return self.download_and_cache(symbol, start, end)

    def load_cached(self, symbol: str) -> np.ndarray:
        """Load cached funding rates as numpy array."""
        p = self._cache_path(symbol)
        if not p.exists():
            return np.array([], dtype=np.float64)
        df = pd.read_parquet(p)
        if "funding_rate" not in df.columns:
            return np.array([], dtype=np.float64)
        return df["funding_rate"].values.astype(np.float64)

    @staticmethod
    def map_to_bars(
        funding_df: pd.DataFrame,
        bar_timestamps: np.ndarray,
        interval: Optional[str] = None,
    ) -> np.ndarray:
        """Map 8h funding rates to bar-level via forward-fill."""
        if funding_df.empty or bar_timestamps.size == 0:
            return np.full(bar_timestamps.shape[0], np.nan, dtype=np.float64)
        ts_col = "timestamp" if "timestamp" in funding_df.columns else funding_df.columns[0]
        fr_col = "funding_rate" if "funding_rate" in funding_df.columns else funding_df.columns[1]
        funding_ts = pd.to_datetime(funding_df[ts_col]).values.astype("datetime64[ns]")
        funding_vals = funding_df[fr_col].values.astype(np.float64)
        bar_ts = np.atleast_1d(bar_timestamps)
        if bar_ts.dtype.kind in ("O", "U", "M") or str(bar_ts.dtype).startswith("datetime"):
            bar_dt = pd.to_datetime(bar_ts).values.astype("datetime64[ns]")
        else:
            bar_dt = bar_ts.astype("datetime64[ns]")
        idx = np.searchsorted(funding_ts, bar_dt, side="right") - 1
        idx = np.clip(idx, 0, len(funding_vals) - 1)
        result = funding_vals[idx].copy()
        invalid = bar_dt < funding_ts[0]
        result[invalid] = np.nan
        beyond_end = bar_dt > funding_ts[-1]
        if np.any(beyond_end):
            result[beyond_end] = np.nan
            import logging
            logging.getLogger(__name__).warning(
                "Funding: %d bars beyond coverage range, set to NaN", int(np.sum(beyond_end))
            )
        return result.reshape(np.shape(bar_timestamps))

    @staticmethod
    def settlements_to_bars(
        funding_df: pd.DataFrame,
        bar_timestamps: np.ndarray,
        interval: Optional[str] = None,
    ) -> np.ndarray:
        """Sum funding settlements that fall in each bar's [open, next_open).

        Unlike :meth:`map_to_bars`, this does **not** forward-fill the 8h rate
        onto every bar.  A 4h series therefore charges only the bars that
        contain 00:00 / 08:00 / 16:00 UTC settlements.  Daily bars sum the
        three settlements of that day.
        """
        n = int(np.size(bar_timestamps))
        out = np.zeros(n, dtype=np.float64)
        if funding_df is None or funding_df.empty or n == 0:
            return out.reshape(np.shape(bar_timestamps)) if n else out
        ts_col = "timestamp" if "timestamp" in funding_df.columns else funding_df.columns[0]
        fr_col = "funding_rate" if "funding_rate" in funding_df.columns else funding_df.columns[1]
        funding_ts = pd.to_datetime(funding_df[ts_col], utc=True)
        funding_vals = funding_df[fr_col].to_numpy(dtype=np.float64)
        bar_dt = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(bar_timestamps), utc=True))
        if n == 1:
            delta = pd.Timedelta(interval) if interval else pd.Timedelta(hours=8)
            ends = bar_dt + delta
        else:
            ends = pd.DatetimeIndex(list(bar_dt[1:]) + [bar_dt[-1] + (bar_dt[-1] - bar_dt[-2])])
        # Assign each settlement to the bar whose open is the last open <= funding time.
        bar_ns = bar_dt.asi8
        fund_ns = pd.DatetimeIndex(funding_ts).asi8
        idx = np.searchsorted(bar_ns, fund_ns, side="right") - 1
        funding_ts = pd.DatetimeIndex(funding_ts)
        for j, bi in enumerate(idx):
            if bi < 0 or bi >= n:
                continue
            t = funding_ts[j]
            if t < bar_dt[bi] or t >= ends[bi]:
                continue
            if np.isfinite(funding_vals[j]):
                out[bi] += float(funding_vals[j])
        return out.reshape(np.shape(bar_timestamps))


class MultiExchangeFundingLoader:
    """Multi-exchange funding rate loader with per-exchange caching.

    Downloads historical perpetual futures funding rates from Binance,
    OKX, and Bybit. Caches per exchange+symbol in Parquet files.

    Parameters
    ----------
    cache_dir : str
        Directory for Parquet cache files.

    Examples
    --------
    ::

        loader = MultiExchangeFundingLoader("data/funding")

        # Single exchange
        df = loader.download("BTC", "2024-01-01", "2024-12-31", exchange="binance")

        # All exchanges merged
        df = loader.download_all("BTC", "2024-01-01", "2024-12-31")

        # Cross-exchange funding spread
        spread = loader.funding_spread("BTC", "2024-01-01", "2024-12-31")
    """

    SUPPORTED_EXCHANGES = ("binance", "okx", "bybit")

    def __init__(self, cache_dir: str = "data/funding") -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, symbol: str, exchange: str) -> Path:
        sym = symbol.upper().replace("USDT", "")
        return self._cache_dir / f"{sym}_{exchange}_funding.parquet"

    def download(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
        exchange: str = "binance",
    ) -> pd.DataFrame:
        """Download funding rates from a single exchange.

        Parameters
        ----------
        symbol : str
            Base symbol (e.g., "BTC", "ETH").
        start, end : str or Timestamp
            Date range.
        exchange : str
            "binance", "okx", or "bybit".

        Returns
        -------
        pd.DataFrame
            Columns: timestamp, funding_rate, exchange.
        """
        exchange = exchange.lower()
        if exchange not in _EXCHANGE_DOWNLOADERS:
            raise ValueError(f"Unsupported exchange: {exchange}. Use one of {self.SUPPORTED_EXCHANGES}")

        start_ms = int(pd.Timestamp(start).value // 1_000_000)
        end_ms = int(pd.Timestamp(end).value // 1_000_000)

        logger.info("Downloading %s funding rates from %s (%s to %s)",
                     symbol.upper(), exchange, start, end)

        downloader = _EXCHANGE_DOWNLOADERS[exchange]
        rows = downloader(symbol, start_ms, end_ms)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        logger.info("Downloaded %d funding rates from %s for %s", len(df), exchange, symbol.upper())
        return df

    def download_and_cache(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
        exchange: str = "binance",
    ) -> pd.DataFrame:
        """Download and cache to Parquet."""
        df = self.download(symbol, start, end, exchange)
        if not df.empty:
            path = self._cache_path(symbol, exchange)
            df.to_parquet(path, index=False)
            logger.info("Cached %d rows to %s", len(df), path)
        return df

    def load_or_download(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
        exchange: str = "binance",
    ) -> pd.DataFrame:
        """Load from cache if it covers the range, else download."""
        path = self._cache_path(symbol, exchange)
        if path.exists():
            df = pd.read_parquet(path)
            if not df.empty and "timestamp" in df.columns:
                cached_start = pd.Timestamp(df["timestamp"].min())
                if cached_start.tzinfo is not None:
                    cached_start = cached_start.tz_localize(None)
                cached_end = pd.Timestamp(df["timestamp"].max())
                if cached_end.tzinfo is not None:
                    cached_end = cached_end.tz_localize(None)
                req_start = pd.Timestamp(start)
                if req_start.tzinfo is not None:
                    req_start = req_start.tz_localize(None)
                req_end = pd.Timestamp(end)
                if req_end.tzinfo is not None:
                    req_end = req_end.tz_localize(None)
                if cached_start <= req_start and cached_end >= req_end:
                    logger.debug("Cache hit for %s/%s funding", symbol, exchange)
                    return df
        return self.download_and_cache(symbol, start, end, exchange)

    def download_all(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
        exchanges: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Download from all exchanges and merge into one DataFrame.

        Parameters
        ----------
        exchanges : list of str, optional
            Exchanges to query. Default: all three.

        Returns
        -------
        pd.DataFrame
            Columns: timestamp, funding_rate, exchange.
            Sorted by timestamp, all exchanges interleaved.
        """
        exchanges = exchanges or list(self.SUPPORTED_EXCHANGES)
        dfs = []
        for exc in exchanges:
            try:
                df = self.load_or_download(symbol, start, end, exchange=exc)
                if not df.empty:
                    dfs.append(df)
            except Exception as e:
                logger.warning("Failed to load %s from %s: %s", symbol, exc, e)
        if not dfs:
            return pd.DataFrame(columns=["timestamp", "funding_rate", "exchange"])
        merged = pd.concat(dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        return merged

    def funding_spread(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
        base_exchange: str = "binance",
        quote_exchange: str = "okx",
    ) -> pd.DataFrame:
        """Compute funding rate spread between two exchanges.

        Useful for cross-exchange arbitrage: if Binance funding > OKX funding,
        there may be an arb opportunity (short on Binance, long on OKX).

        Returns DataFrame with columns: timestamp, base_rate, quote_rate, spread.
        """
        base_df = self.load_or_download(symbol, start, end, exchange=base_exchange)
        quote_df = self.load_or_download(symbol, start, end, exchange=quote_exchange)

        if base_df.empty or quote_df.empty:
            return pd.DataFrame(columns=["timestamp", "base_rate", "quote_rate", "spread"])

        # Align on nearest 8h boundary
        base_df = base_df.set_index("timestamp").resample("8h").last().dropna()
        quote_df = quote_df.set_index("timestamp").resample("8h").last().dropna()

        merged = base_df[["funding_rate"]].join(
            quote_df[["funding_rate"]], lsuffix="_base", rsuffix="_quote", how="inner"
        )
        merged["spread"] = merged["funding_rate_base"] - merged["funding_rate_quote"]
        merged = merged.reset_index().rename(columns={
            "funding_rate_base": "base_rate",
            "funding_rate_quote": "quote_rate",
        })
        return merged

    def summary(
        self,
        symbol: str,
        start: Union[pd.Timestamp, str],
        end: Union[pd.Timestamp, str],
    ) -> Dict[str, dict]:
        """Per-exchange funding rate statistics for a symbol."""
        result = {}
        for exc in self.SUPPORTED_EXCHANGES:
            try:
                df = self.load_or_download(symbol, start, end, exchange=exc)
                if df.empty:
                    result[exc] = {"n_rates": 0}
                    continue
                rates = df["funding_rate"].values
                result[exc] = {
                    "n_rates": len(rates),
                    "mean": float(np.nanmean(rates)),
                    "std": float(np.nanstd(rates)),
                    "min": float(np.nanmin(rates)),
                    "max": float(np.nanmax(rates)),
                    "annual_cost": float(np.nanmean(rates) * 3 * 365),  # 3 settlements/day
                    "start": str(df["timestamp"].min()),
                    "end": str(df["timestamp"].max()),
                }
            except Exception as e:
                result[exc] = {"error": str(e)}
        return result

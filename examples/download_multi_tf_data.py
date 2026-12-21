#!/usr/bin/env python3
"""
Download multi-timeframe OHLCV data (15m, 1h, 4h, 1d) for backtesting.

- Crypto: Binance USDT-M perpetual REST klines for the 9 coins used by
  scripts/comprehensive_backtest.py (variable history per interval).
  Falls back from fapi.binance.com to www.binance.com when the former
  answers HTTP 451.  Historical funding is written as ``funding_rate``
  on each bar (settlements that fall inside the bar, not a forward-fill).
- Stocks: yfinance 15m (last 60 days), 1h (730 days) and 1d; 4h is
  resampled from 1h within each trading session.

Only closed bars are written: the kline/bar that is still forming at
download time is dropped.

Output: data/<interval>/<SYMBOL>_<interval>.csv

Usage:
    python examples/download_multi_tf_data.py
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CRYPTO_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT",
]
STOCK_SYMBOLS = ["SPY", "QQQ", "NVDA", "META", "MSFT", "AMZN"]
BINANCE_LIMIT = 1000
# USDT-M perpetual klines.  Spot v3 is a named stress path, not the default.
# Tried in order; a host that answers HTTP 451 (restricted location) is dropped.
BINANCE_HOSTS = ["https://fapi.binance.com", "https://www.binance.com"]
BINANCE_KLINE_PATH = "/fapi/v1/klines"

INTERVALS = {
    "15m": {"crypto_months": 6, "stock_method": "yfinance", "stock_period": "60d"},
    "1h":  {"crypto_months": 12, "stock_method": "yfinance", "stock_period": "730d"},
    "4h":  {"crypto_months": 24, "stock_method": "resample_1h"},
    "1d":  {"crypto_months": 24, "stock_method": "yfinance", "stock_period": "730d"},
}

BAR_LENGTH = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}


def _get_klines(params: dict) -> list:
    while True:
        host = BINANCE_HOSTS[0]
        resp = requests.get(f"{host}{BINANCE_KLINE_PATH}", params=params, timeout=30)
        if resp.status_code == 451 and len(BINANCE_HOSTS) > 1:
            print(f"(HTTP 451 from {host}, using {BINANCE_HOSTS[1]})", end=" ", flush=True)
            BINANCE_HOSTS.pop(0)
            continue
        resp.raise_for_status()
        return resp.json()


def download_binance(symbol: str, interval: str, months: int) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=months * 30)).timestamp() * 1000)

    all_bars = []
    cursor = start_ms
    while cursor < end_ms:
        data = _get_klines({"symbol": symbol, "interval": interval,
                            "startTime": cursor, "limit": BINANCE_LIMIT})
        if not data:
            break
        now_ms = int(time.time() * 1000)
        for k in data:
            # k[6] is the kline close time; until then the bar is still forming.
            if int(k[6]) >= now_ms:
                continue
            all_bars.append({
                "date": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        cursor = int(data[-1][0]) + 1
        if len(data) < BINANCE_LIMIT:
            break
        time.sleep(0.12)

    df = pd.DataFrame(all_bars)
    if df.empty:
        return df
    df.drop_duplicates(subset="date", inplace=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _attach_funding(df: pd.DataFrame, symbol: str, interval: str) -> pd.DataFrame:
    """Add per-bar funding_rate from Binance USDT-M settlement history."""
    if df.empty:
        return df
    sys.path.insert(0, str(PROJECT_ROOT))
    from quant_framework.data.funding_rates import FundingRateLoader

    start = pd.Timestamp(df["date"].iloc[0]) - pd.Timedelta(days=2)
    end = pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=1)
    loader = FundingRateLoader(cache_dir=str(DATA_DIR / "funding"))
    funding_df = loader.load_or_download(symbol, start, end)
    if funding_df is None or funding_df.empty:
        raise RuntimeError(f"no funding history for {symbol}")
    rates = FundingRateLoader.settlements_to_bars(
        funding_df, df["date"].to_numpy(), interval=interval,
    )
    out = df.copy()
    out["funding_rate"] = np.asarray(rates, dtype=float)
    return out


def drop_unclosed(df: pd.DataFrame, bar_length: pd.Timedelta, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop bars whose period has not ended yet (yfinance returns the live bar)."""
    if df.empty:
        return df
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    ends = pd.to_datetime(df["date"], utc=True) + bar_length
    return df[ends <= now].reset_index(drop=True)


def download_yfinance(symbol: str, interval: str, period: str) -> pd.DataFrame:
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)
    if df.empty:
        df = yf.download(symbol, period=period, interval=interval, progress=False)
    if df.empty:
        return df

    df = df.reset_index()
    col_map = {}
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("datetime", "date", "index"):
            col_map[c] = "date"
        elif cl == "open":
            col_map[c] = "open"
        elif cl == "high":
            col_map[c] = "high"
        elif cl == "low":
            col_map[c] = "low"
        elif cl == "close":
            col_map[c] = "close"
        elif cl == "volume":
            col_map[c] = "volume"
    df.rename(columns=col_map, inplace=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep].copy()
    for c in ("open", "high", "low", "close", "volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["close"], inplace=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return drop_unclosed(df, BAR_LENGTH[interval])


def resample_ohlcv(src_path: Path, factor: int) -> pd.DataFrame:
    """Aggregate ``factor`` consecutive bars, never across trading days.

    Stock timestamps are in exchange time (e.g. ``09:30:00-05:00``), so the
    date prefix is the session date and overnight gaps stay between bars.
    """
    if not src_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(src_path)
    for col in df.columns:
        df.rename(columns={col: col.strip().lower()}, inplace=True)
    if "close" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()
    for c in ("open", "high", "low", "close", "volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["close"], inplace=True)

    session = df["date"].astype(str).str[:10]
    block = df.groupby(session).cumcount() // factor
    agg = {"date": "first", "open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    return df.groupby([session, block], sort=False).agg(agg).reset_index(drop=True)


def main():
    print("=" * 60)
    print("  Multi-Timeframe Data Downloader (15m / 1h / 4h / 1d)")
    print("=" * 60)

    for interval, cfg in INTERVALS.items():
        out_dir = DATA_DIR / interval
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n--- {interval.upper()} ---")

        # Crypto: Binance
        for sym in CRYPTO_SYMBOLS:
            short = sym.replace("USDT", "")
            out = out_dir / f"{short}_{interval}.csv"
            print(f"  [{short}] Binance {interval} ({cfg['crypto_months']}mo) ...", end=" ", flush=True)
            try:
                df = download_binance(sym, interval, cfg["crypto_months"])
                df = _attach_funding(df, sym, interval)
                df.to_csv(out, index=False)
                print(f"{len(df):,} bars")
            except Exception as e:
                print(f"FAILED: {e}")

        # Stocks
        method = cfg["stock_method"]
        for sym in STOCK_SYMBOLS:
            out = out_dir / f"{sym}_{interval}.csv"

            if method == "yfinance":
                print(f"  [{sym}] yfinance {interval} ({cfg['stock_period']}) ...", end=" ", flush=True)
                try:
                    df = download_yfinance(sym, interval, cfg["stock_period"])
                    df.to_csv(out, index=False)
                    print(f"{len(df):,} bars")
                except Exception as e:
                    print(f"FAILED: {e}")

            elif method == "resample_1h":
                src = out_dir.parent / "1h" / f"{sym}_1h.csv"
                print(f"  [{sym}] Resample 1h -> {interval} ...", end=" ", flush=True)
                factor = 4  # 1h * 4 = 4h
                df = drop_unclosed(resample_ohlcv(src, factor), BAR_LENGTH[interval])
                if df.empty:
                    print("NO SOURCE (need 1h data first)")
                else:
                    df.to_csv(out, index=False)
                    print(f"{len(df):,} bars")

    print("\n" + "=" * 60)
    print("  Multi-timeframe download complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

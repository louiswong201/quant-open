# Market Data

This directory holds OHLCV market data used by the framework. Data files are not included in the repository and must be downloaded separately.

## Directory Structure

```
data/
├── 1m/          # 1-minute bars
├── 5m/          # 5-minute bars
├── 15m/         # 15-minute bars
├── 1h/          # 1-hour bars
├── 4h/          # 4-hour bars
└── 1d/          # 1-day bars
```

## CSV Format

Each file follows the naming convention `{SYMBOL}_{interval}.csv`:

```
data/4h/BTC_4h.csv
data/1h/ETH_1h.csv
data/1d/AAPL_1d.csv
```

Required columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | Bar timestamp |
| `open` | float | Opening price |
| `high` | float | High price |
| `low` | float | Low price |
| `close` | float | Closing price |
| `volume` | float | Trading volume |
| `funding_rate` | float | Crypto only: funding settlements that fall in this bar |

## Downloading Data

Use the included download script:

```bash
# Download crypto (Binance) and stock (yfinance) data at multiple timeframes
python examples/download_multi_tf_data.py
```

This fetches data for major symbols (BTC, ETH, SOL, AAPL, MSFT, etc.) at 1h, 4h, and 1d intervals.

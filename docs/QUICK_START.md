# Quick Start Guide

This guide walks you through installing the framework, downloading sample data, and running your first backtest.

## Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Python | 3.9+ | Runtime |
| Rust toolchain | stable (via rustup) | Building the native kernel |
| maturin | 1.0+ | Python/Rust build tool (in `requirements-dev.txt`) |
| pip | recent | Package management |

Install Rust if you don't have it:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

## Step 1: Install Python Dependencies

Run every command in this guide from the repository root.

```bash
cd quant-open
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` installs `requirements.txt` plus `pytest`, `pytest-cov` and `maturin`. Runtime dependencies: `pandas`, `numpy`, `scipy`, `scikit-learn`, `pyarrow`, `numba`, `matplotlib`, `yfinance`, `requests`, `PyYAML`, `python-dotenv`, `websockets`, `aiohttp`, `dash`, `plotly`. Optional, listed as comments in `requirements.txt`: `sqlalchemy` (`DatabaseDataAdapter`), `polars` (faster I/O) and `sentence-transformers` (RAG embeddings).

## Step 2: Build the Rust Kernel

The Rust kernel (`quant_core`) provides high-performance strategy execution and indicator computation.

**With a virtual environment (recommended):**

```bash
cd rust
maturin develop --release
cd ..
```

**Without a virtual environment:**

```bash
cd rust
maturin build --release
pip install target/wheels/quant_core-*.whl
cd ..
```

Verify the build:

```bash
python -c "import quant_core; print(f'{len(quant_core.list_strategies())} strategies loaded')"
# Expected: 18 strategies loaded
python -m pytest   # test paths come from pytest.ini
```

## Step 3: Download Sample Data

The framework expects OHLCV data in CSV format under `data/<interval>/<SYMBOL>_<interval>.csv`. Use the included download script:

```bash
python examples/download_multi_tf_data.py
```

This downloads 15m, 1h, 4h and 1d bars for 9 Binance coins (BTC, ETH, BNB, SOL, XRP, ADA, DOGE, AVAX, DOT) and 6 US stocks (SPY, QQQ, NVDA, META, MSFT, AMZN; via yfinance, 15m limited to the last 60 days, 4h resampled from 1h within each session). Only closed bars are written. Crypto bars are USDT-M perpetuals; where `fapi.binance.com` answers HTTP 451 the script switches to `www.binance.com`. Each crypto CSV includes `funding_rate`.

The CSV format uses columns: `date`, `open`, `high`, `low`, `close`, `volume`. `date` is the bar's open time.

The coin and stock lists are today's large caps, so backtests on them carry survivorship bias; see [EXECUTION_MODEL.md](EXECUTION_MODEL.md#data).

## Step 4: Run Your First Backtest

### Single-strategy backtest

```python
from quant_framework.backtest import BacktestConfig, run_kernel_detailed, KERNEL_NAMES
import numpy as np
import pandas as pd

# Load data
df = pd.read_csv("data/4h/BTC_4h.csv", parse_dates=["date"]).sort_values("date")
c = np.ascontiguousarray(df["close"].values, dtype=np.float64)
o = np.ascontiguousarray(df["open"].values, dtype=np.float64)
h = np.ascontiguousarray(df["high"].values, dtype=np.float64)
l = np.ascontiguousarray(df["low"].values, dtype=np.float64)

# Configure for crypto with 1x leverage
cfg = BacktestConfig.crypto(leverage=1.0, stop_loss_pct=0.4, interval="4h")

# Run the Bollinger Bands strategy
result = run_kernel_detailed("Bollinger", (75, 3.0), c, o, h, l, cfg)

print(f"Return:      {result.ret_pct:+.1f}%")
print(f"Max DD:      {result.max_dd_pct:.1f}%")
print(f"Sharpe:      {result.sharpe:.2f}")
print(f"Sortino:     {result.sortino:.2f}")
print(f"Calmar:      {result.calmar:.2f}")
print(f"Trades:      {result.n_trades}")
print(f"Equity pts:  {len(result.equity)}")

# List all available strategies
print(f"\nAvailable strategies: {KERNEL_NAMES}")
```

### Scan multiple strategies

```python
from quant_framework.backtest import BacktestConfig, run_kernel_detailed, DEFAULT_PARAM_GRIDS

cfg = BacktestConfig.crypto(leverage=1.0, interval="4h")

for name in ["MA", "RSI", "MACD", "Bollinger"]:
    params = DEFAULT_PARAM_GRIDS[name][0]  # first param combo
    result = run_kernel_detailed(name, params, c, o, h, l, cfg)
    print(f"{name:12s} params={params}  ret={result.ret_pct:+.1f}%  sharpe={result.sharpe:.2f}")
```

## Step 5: Multi-Timeframe Fusion Backtest

Combine signals from multiple timeframes for more robust strategies:

```python
from quant_framework.backtest import backtest_multi_tf, BacktestConfig

# Load data at multiple timeframes
df_1h = pd.read_csv("data/1h/BTC_1h.csv", parse_dates=["date"]).sort_values("date")
df_4h = pd.read_csv("data/4h/BTC_4h.csv", parse_dates=["date"]).sort_values("date")
df_1d = pd.read_csv("data/1d/BTC_1d.csv", parse_dates=["date"]).sort_values("date")

# trend_filter: 1d sets direction, 1h provides entry timing
result = backtest_multi_tf(
    tf_configs={
        "1h": ("MA", (10, 50)),
        "4h": ("RSI", (14, 25, 75)),
        "1d": ("MACD", (28, 112, 3)),
    },
    tf_data={"1h": df_1h, "4h": df_4h, "1d": df_1d},
    mode="trend_filter",
)
print(result)
```

**Fusion modes:**

| Mode | Behavior |
|------|----------|
| `trend_filter` | Highest timeframe sets directional bias; lowest provides entry signals |
| `consensus` | Majority vote across all timeframe positions |
| `primary` | Only the designated primary timeframe generates trade signals |

## Step 6: Run the Example Scripts

```bash
# MA crossover with BacktestEngine on data/1d/SPY_1d.csv; plot saved to output/
python examples/example_ma_strategy.py        # or: ... example_ma_strategy.py BTC

# Multi-timeframe analysis
python examples/multi_tf_backtest_example.py

# Paper trading (requires data + WebSocket connectivity for crypto)
python examples/paper_trading.py --symbols BTCUSDT --strategy MA --interval 4h
```

## Step 7: Explore Further

- **Execution and cost assumptions** behind every backtest number: [docs/EXECUTION_MODEL.md](EXECUTION_MODEL.md)
- **All 18 strategies** with parameters: [docs/STRATEGIES.md](STRATEGIES.md)
- **Live/paper trading** setup: [docs/LIVE_TRADING.md](LIVE_TRADING.md)
- **Architecture** deep dive: [docs/ARCHITECTURE.md](ARCHITECTURE.md)

## Configuration

The default configuration lives in `config/default.yaml`:

```yaml
backtest:
  asset_class: crypto_perp
  commission_pct_buy: 0.0004
  commission_pct_sell: 0.0004
  slippage_bps_buy: 3.0
  slippage_bps_sell: 3.0
  leverage: 1
  interval: "4h"

risk:
  max_leverage: 3.0
  max_position_weight: 0.25
  max_drawdown_pct: 0.15
  max_daily_loss_pct: 0.05
  max_positions: 50

research:
  wfo_folds: 5
  n_permutations: 1000
  significance: 0.05
```

Override settings programmatically:

```python
cfg = BacktestConfig.from_yaml("config/default.yaml")
# or
cfg = BacktestConfig.crypto(leverage=2.0, stop_loss_pct=0.2, interval="1h")
```

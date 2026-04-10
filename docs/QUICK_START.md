# Quick Start Guide

This guide walks you through installing the framework, downloading sample data, and running your first backtest.

## Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Python | 3.9+ | Runtime |
| Rust toolchain | stable (via rustup) | Building the native kernel |
| maturin | 1.0+ | Python/Rust build tool |
| pip | recent | Package management |

Install Rust and maturin if you don't have them:

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install maturin
pip install maturin
```

## Step 1: Install Python Dependencies

```bash
cd quant-open
pip install -r requirements.txt
```

Core dependencies: `pandas`, `numpy`, `scipy`, `scikit-learn`, `pyarrow`, `yfinance`, `websockets`, `aiohttp`, `dash`, `plotly`.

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
```

## Step 3: Download Sample Data

The framework expects OHLCV data in CSV format under `data/<interval>/`. Use the included download script:

```bash
python examples/download_multi_tf_data.py
```

This downloads data for major crypto and stock symbols at multiple timeframes (1h, 4h, 1d) from Binance and yfinance.

The CSV format uses columns: `date`, `open`, `high`, `low`, `close`, `volume`.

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
# Simple MA crossover backtest
python examples/example_ma_strategy.py

# Multi-timeframe analysis
python examples/multi_tf_backtest_example.py

# Paper trading (requires data + WebSocket connectivity for crypto)
python examples/paper_trading.py --symbols BTCUSDT --strategy MA --interval 4h
```

## Step 7: Explore Further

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

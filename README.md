# Quant Framework

A quantitative trading research framework featuring **18 built-in strategies**, a **Rust-accelerated backtest kernel**, **multi-timeframe signal fusion**, **22-check pre-trade risk management**, and **async live/paper trading** with real-time dashboards.

> **Status: research software, not production-grade.** Backtest results depend on simplified execution and cost assumptions (no full liquidation model in the kernel, a hindsight-selected universe) that are documented in [docs/EXECUTION_MODEL.md](docs/EXECUTION_MODEL.md). Validate any result out of sample and paper trade before risking capital.

## Architecture

```mermaid
flowchart TB
    subgraph data_layer [Data Layer]
        DM[DataManager]
        PF[PriceFeedManager]
        RAG[RAG Pipeline]
    end

    subgraph strategy_layer [Strategy Layer]
        K[Rust Kernel - 18 strategies]
        KA[KernelAdapter]
        MTF[MultiTFAdapter - trend filter / consensus / primary]
    end

    subgraph execution_layer [Execution Layer]
        RM[RiskManagedBroker]
        PT[PreTradeRiskManager - 22 checks]
        CB[CircuitBreaker]
        BR[PaperBroker / BinanceFutures / IBKR]
    end

    subgraph analysis_layer [Analysis Layer]
        PA[PerformanceAnalyzer]
        TJ[TradeJournal]
        DB[Dashboard]
    end

    DM --> K
    PF --> KA
    KA --> MTF
    MTF --> RM
    K --> PA
    RM --> PT --> CB --> BR
    BR --> TJ --> DB
    RAG -.-> KA
```

## Key Features

- **18 Strategies** -- MA, RSI, MACD, Bollinger, Keltner, Turtle, MESA, KAMA, Drift, RAMOM, VolRegime, MultiFactor, Donchian, ZScore, MomBreak, RegimeEMA, DualMom, Consensus
- **Rust Kernel** -- PyO3-based native extension (`quant_core`) with `opt-level=3`, LTO, and rayon parallelism for high-throughput parameter scanning
- **Multi-Timeframe Fusion** -- Combine signals across 1h/4h/1d with trend-filter, consensus, or primary modes
- **Risk Management** -- 22 independent pre-trade checks (leverage, drawdown, concentration, VaR, CVaR, fat-finger, stale data, liquidation proximity, and more) plus circuit breaker and daily loss limits
- **Live Trading** -- Async event loop with Binance WebSocket feeds, paper/live brokers, position reconciliation, kill switch, and health monitoring
- **Walk-Forward Validation** -- Out-of-sample testing, CPCV, deflated Sharpe ratio, permutation tests, and Hansen's SPA test
- **Dashboard** -- Real-time Dash/Plotly web UI with equity curves, position tables, PnL charts, and trade logs
- **RAG Integration** -- Retrieval-Augmented Generation pipeline for incorporating unstructured text (news, reports) into strategy decisions

## Quick Start

Requires Python 3.9+ and a Rust toolchain ([rustup](https://rustup.rs)) for the `quant_core` extension. Run all commands from the repository root.

### 1. Install Python dependencies

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt   # runtime deps + pytest + maturin
```

`requirements.txt` alone has the runtime dependencies. SQLAlchemy (`DatabaseDataAdapter`), Polars and sentence-transformers (RAG) are optional and listed there as comments.

### 2. Build the Rust kernel

```bash
cd rust
maturin develop --release
cd ..
```

> If not using a virtualenv, use `maturin build --release` then `pip install target/wheels/*.whl`.

Check the install with `python -m pytest` (the test paths come from `pytest.ini`).

### 3. Download sample data

```bash
python examples/download_multi_tf_data.py
```

This writes `data/<interval>/<SYMBOL>_<interval>.csv` (15m, 1h, 4h, 1d) for 9 Binance coins and 6 US stocks, keeping only closed bars. Crypto bars are USDT-M perpetuals from `fapi.binance.com`, or from `www.binance.com` where the former answers HTTP 451, with historical funding in a `funding_rate` column.

### 4. Run a backtest

```python
from quant_framework.backtest import BacktestConfig, run_kernel_detailed
import numpy as np, pandas as pd

df = pd.read_csv("data/4h/BTC_4h.csv", parse_dates=["date"]).sort_values("date")
c = np.ascontiguousarray(df["close"].values, dtype=np.float64)
o = np.ascontiguousarray(df["open"].values, dtype=np.float64)
h = np.ascontiguousarray(df["high"].values, dtype=np.float64)
l = np.ascontiguousarray(df["low"].values, dtype=np.float64)

cfg = BacktestConfig.crypto(leverage=1.0, stop_loss_pct=0.4, interval="4h")
result = run_kernel_detailed("Bollinger", (75, 3.0), c, o, h, l, cfg)

print(f"Return: {result.ret_pct:+.1f}%")
print(f"Sharpe: {result.sharpe:.2f}")
print(f"Max DD: {result.max_dd_pct:.1f}%")
print(f"Trades: {result.n_trades}")
```

### 5. Multi-timeframe fusion backtest

```python
from quant_framework.backtest import backtest_multi_tf, BacktestConfig

result = backtest_multi_tf(
    tf_configs={
        "1h": ("MA", (10, 50)),
        "4h": ("RSI", (14, 25, 75)),
        "1d": ("MACD", (28, 112, 3)),
    },
    tf_data={"1h": df_1h, "4h": df_4h, "1d": df_1d},
    mode="trend_filter",
)
```

### 6. Paper trading

```bash
python examples/paper_trading.py --symbols BTCUSDT --strategy MA --interval 1h
```

## Documentation

| Document | Description |
|----------|-------------|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, data flow, and Rust integration |
| [docs/QUICK_START.md](docs/QUICK_START.md) | Step-by-step installation and first backtest tutorial |
| [docs/STRATEGIES.md](docs/STRATEGIES.md) | All 18 strategies with parameters and categories |
| [docs/EXECUTION_MODEL.md](docs/EXECUTION_MODEL.md) | Fill timing, fees, funding, sizing, stops and known biases of each backtest path |
| [docs/LIVE_TRADING.md](docs/LIVE_TRADING.md) | Paper/live trading setup, risk controls, dashboard |

## Project Structure

```
quant-open/
├── config/default.yaml          # Default backtest, risk, and research settings
├── data/                        # Market data (CSV, downloaded separately)
├── docs/                        # Documentation
├── examples/                    # Runnable demo scripts
├── quant_framework/             # Core Python package
│   ├── alpha/                   # Alpha signal generators
│   ├── analysis/                # Performance analytics
│   ├── backtest/                # Backtest engine + Rust kernel bridge
│   ├── broker/                  # Paper / Binance / IBKR brokers
│   ├── core/                    # Config, protocols, cost models
│   ├── data/                    # Data loading, caching, validation
│   ├── extras/                  # Optional: dashboard, RAG
│   ├── features/                # Feature engineering pipeline
│   ├── live/                    # Live trading runner + risk gateway
│   ├── research/                # Walk-forward, CPCV, experiment tracking
│   ├── risk/                    # Pre/post-trade risk checks
│   └── strategy/                # Strategy implementations
├── rust/                        # Rust kernel (quant_core via PyO3)
├── scripts/                     # Production scan and validation scripts
└── tests/                       # Test suite
```

## License

MIT License. See [LICENSE](LICENSE) for details.

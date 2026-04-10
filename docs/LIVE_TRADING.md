# Live Trading Guide

This guide covers setting up paper trading, configuring multi-symbol live trading, risk controls, the web dashboard, and alert channels.

## Overview

The live trading system uses an async event loop (`TradingRunner`) that:

1. Connects to real-time price feeds (Binance WebSocket for crypto, yfinance polling for stocks)
2. Maintains rolling OHLC windows per symbol and timeframe
3. Runs strategy adapters on each new bar to generate signals
4. Routes orders through the risk management pipeline
5. Records all trades and equity snapshots for audit

All live trading runs through `PaperBroker` by default (simulated fills). Exchange brokers (`BinanceFuturesBroker`, `IBKRBroker`) are available as library components for custom integration.

---

## Paper Trading -- Single Strategy

Use `examples/paper_trading.py` for quick single-strategy paper trading:

```bash
# Single strategy, single symbol
python examples/paper_trading.py \
    --symbols BTCUSDT \
    --strategy Bollinger \
    --params 75,3.0 \
    --interval 4h \
    --leverage 1 \
    --initial-cash 100000

# Multiple symbols
python examples/paper_trading.py \
    --symbols BTCUSDT,ETHUSDT \
    --strategy MA \
    --params 10,50 \
    --interval 1h
```

### Multi-Timeframe Paper Trading

```bash
python examples/paper_trading.py \
    --symbols BTCUSDT \
    --multi-tf "1h:MA:5,142|4h:RegimeEMA:20,0.018,10,30,80|1d:MESA:0.1,0.01" \
    --tf-mode trend_filter \
    --leverage 1
```

The `--multi-tf` format is `interval:strategy:param1,param2,...` separated by `|`.

### Key CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--symbols` | required | Comma-separated symbols (e.g., `BTCUSDT,ETHUSDT`) |
| `--strategy` | `MA` | Strategy name (from 18 built-in) |
| `--params` | auto | Comma-separated parameters |
| `--interval` | `1h` | Bar interval |
| `--leverage` | `1` | Trading leverage |
| `--stop-loss` | auto | Stop-loss percentage (auto-scales with leverage) |
| `--initial-cash` | `100000` | Starting capital |
| `--position-size` | `0.05` | Per-trade size as fraction of equity |
| `--lookback` | `200` | Historical bars to load on startup |
| `--dashboard-port` | `8050` | Dashboard web server port |
| `--no-dashboard` | false | Run without web dashboard |
| `--db-path` | `live_trading.db` | SQLite path for trade journal |

---

## Multi-Symbol Live Trading

For production-style multi-symbol trading using scan results, use the `run_live_trading.py` entry point (not included in this repo but easy to build):

### Configuration File

Create a `live_trading_config.json`:

```json
{
  "recommendations": [
    {
      "rank": 1,
      "symbol": "BTC",
      "type": "multi-TF",
      "mode": "trend_filter",
      "tf_configs": {
        "4h": { "strategy": "RegimeEMA", "params": [20, 0.018, 10, 30, 80] },
        "1d": { "strategy": "MESA", "params": [0.1, 0.01] }
      },
      "leverage": 1
    },
    {
      "rank": 2,
      "symbol": "ETH",
      "type": "single-TF",
      "strategy": "Bollinger",
      "params": [75, 3.0],
      "interval": "4h",
      "leverage": 1
    }
  ]
}
```

### Building a Multi-Symbol Runner

```python
import asyncio
from quant_framework.backtest.config import BacktestConfig
from quant_framework.broker.paper import PaperBroker
from quant_framework.live.kernel_adapter import KernelAdapter, MultiTFAdapter
from quant_framework.live.price_feed import PriceFeedManager
from quant_framework.live.risk import RiskConfig, RiskGate, CircuitBreaker, RiskManagedBroker
from quant_framework.live.trade_journal import TradeJournal
from quant_framework.live.trading_runner import TradingRunner
from quant_framework.risk.checks import PreTradeRiskManager
from pathlib import Path

# Build adapters
btc_4h = KernelAdapter("RegimeEMA", (20, 0.018, 10, 30, 80),
                        BacktestConfig.crypto(leverage=1, interval="4h"))
btc_1d = KernelAdapter("MESA", (0.1, 0.01),
                        BacktestConfig.crypto(leverage=1, interval="1d"))
btc_adapter = MultiTFAdapter(adapters={"4h": btc_4h, "1d": btc_1d}, mode="trend_filter")

eth_adapter = KernelAdapter("Bollinger", (75, 3.0),
                             BacktestConfig.crypto(leverage=1, interval="4h"))

# Feed
feed = PriceFeedManager(interval="1d", data_dir=Path("data"))
feed.add_symbol_multi_tf("BTCUSDT", ["4h", "1d"])
feed.add_symbol_multi_tf("ETHUSDT", ["4h"])

# Risk
risk_cfg = RiskConfig(max_daily_loss_pct=0.05, max_order_notional=10000)
cb = CircuitBreaker(risk_cfg, initial_capital=100000)
broker = RiskManagedBroker(
    broker=PaperBroker.from_backtest_config(
        BacktestConfig.crypto(leverage=1), initial_cash=100000
    ),
    risk_gate=RiskGate(risk_cfg),
    circuit_breaker=cb,
    pre_trade_risk=PreTradeRiskManager(),
)

# Runner
runner = TradingRunner(
    feed=feed,
    broker=broker,
    journal=TradeJournal(db_path="trading.db"),
    strategies={"BTCUSDT": btc_adapter, "ETHUSDT": eth_adapter},
    bt_config=BacktestConfig.crypto(leverage=1),
    position_size_pct=0.05,
)

asyncio.run(runner.run(lookback=200))
```

---

## Risk Controls

### Pre-Trade Risk Manager

Every order passes through 22 independent risk checks before execution:

| Check | What it validates |
|-------|-------------------|
| FatFingerCheck | Order size within reasonable bounds |
| LeverageCheck | Portfolio leverage under limit |
| ConcentrationCheck | Single-position weight under limit |
| DrawdownCheck | Portfolio drawdown under threshold |
| DailyLossCheck | Daily P&L loss under limit |
| BadTickCheck | Price data sanity (no zero/negative/extreme values) |
| StaleDataCheck | Data freshness within threshold |
| SelfTradeCheck | Not trading against own resting orders |
| PositionLimitCheck | Total position count under limit |
| TurnoverCheck | Trading frequency within bounds |
| LiquidationProximityCheck | Margin buffer above maintenance |
| FundingExposureCheck | Funding cost exposure acceptable |
| CVaRCheck | Conditional Value-at-Risk within limit |
| VaRCheck | Value-at-Risk within limit |
| CorrelationCheck | Portfolio correlation bounds |
| TradingHoursCheck | Market hours validation |
| SlippageModelCheck | Expected slippage reasonable |
| LiquidationCascadeCheck | Cascade liquidation risk |
| CounterpartyRiskCheck | Exchange/broker risk assessment |
| BorrowCostSpikeCheck | Short borrow costs acceptable |
| ModelStalenessCheck | Strategy model recency |
| BasisRiskCheck | Basis risk between instruments |

### Circuit Breaker

The circuit breaker automatically halts trading when:
- **Daily loss** exceeds `max_daily_loss_pct` (default 5%)
- **Consecutive order errors** exceed `max_consecutive_errors` (default 5)

Once tripped, no new orders are accepted until manual reset or next trading day.

### Kill Switch

The `KillSwitch` can be triggered:
- Programmatically via `runner.activate_kill_switch()`
- From the dashboard UI (emergency button)
- Via the health endpoint

It immediately flattens all open positions and stops the trading loop.

---

## Dashboard

The web dashboard starts automatically (unless `--no-dashboard` is passed) and provides:

- **Equity curve** -- real-time portfolio value over time
- **Position table** -- current open positions with P&L
- **Candlestick charts** -- per-symbol price action with strategy signals
- **P&L bar chart** -- daily profit/loss breakdown
- **Trade log** -- recent trade history with entry/exit details
- **Kill switch button** -- emergency position flatten

Access at `http://localhost:8050` (configurable via `--dashboard-port`).

### Health Endpoint

A separate HTTP server (default port 8080) exposes:
- `GET /health` -- JSON health status (uptime, positions, P&L, feed status)
- `GET /metrics` -- Prometheus-compatible metrics

---

## Alert Configuration

### Telegram Alerts

```bash
python examples/paper_trading.py \
    --symbols BTCUSDT \
    --strategy MA \
    --telegram-token "YOUR_BOT_TOKEN" \
    --telegram-chat-id "YOUR_CHAT_ID"
```

Or via environment variables:

```bash
export TELEGRAM_BOT_TOKEN="your_token"
export TELEGRAM_CHAT_ID="your_chat_id"
```

### Discord Alerts

```bash
python examples/paper_trading.py \
    --symbols BTCUSDT \
    --strategy MA \
    --discord-webhook "https://discord.com/api/webhooks/..."
```

Or via environment variable:

```bash
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

Alerts fire on: trade execution, stop-loss triggered, circuit breaker tripped, daily P&L summary, and position reconciliation discrepancies.

---

## Broker Configuration

### Paper Broker (Default)

No configuration needed. Simulates fills at next-bar open price with configurable commission and slippage from `BacktestConfig`.

### Binance Futures (Library Component)

```python
from quant_framework.broker.binance_futures import BinanceFuturesBroker

broker = BinanceFuturesBroker(
    api_key="YOUR_API_KEY",
    secret="YOUR_SECRET",
    testnet=True,  # use testnet first!
)
```

Credentials can also be set via environment variables (`BINANCE_API_KEY`, `BINANCE_SECRET`) or `config/credentials.yaml`.

### Interactive Brokers (Library Component)

```python
from quant_framework.broker.ibkr_broker import IBKRBroker

broker = IBKRBroker(host="127.0.0.1", port=7497)  # TWS paper trading port
```

> **Important**: Exchange brokers are provided as library components. Wiring them into `TradingRunner` replaces `PaperBroker` in the execution pipeline. Always test on paper/testnet first.

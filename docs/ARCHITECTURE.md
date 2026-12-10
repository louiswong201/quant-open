# Architecture

This document describes the system architecture of the Quant Framework, covering its layered design, data flow, Rust kernel integration, risk management pipeline, and live trading event loop.

## System Layers

```mermaid
flowchart TB
    subgraph L1 [Data Layer]
        direction LR
        CSV[CSV / Parquet / Arrow]
        WS[Binance WebSocket]
        YF[yfinance]
        DM[DataManager]
        Cache[CacheManager]
        CSV --> DM
        WS --> PF[PriceFeedManager]
        YF --> PF
        DM --> Cache
    end

    subgraph L2 [Strategy Layer]
        direction LR
        RustK["Rust Kernel (quant_core)"]
        PyStrat[Python Strategies]
        Registry[Strategy Registry]
        RustK --> Registry
        PyStrat --> Registry
    end

    subgraph L3 [Execution Layer]
        direction LR
        KA[KernelAdapter]
        MTF[MultiTFAdapter]
        RiskGate[RiskGate]
        PTR[PreTradeRiskManager]
        CB[CircuitBreaker]
        Broker[Broker]
        KA --> MTF
        MTF --> RiskGate --> PTR --> CB --> Broker
    end

    subgraph L4 [Analysis Layer]
        direction LR
        Perf[PerformanceAnalyzer]
        Journal[TradeJournal]
        Dash[Dashboard]
        Journal --> Dash
    end

    L1 --> L2 --> L3 --> L4
```

### Layer 1: Data

The data layer handles market data acquisition, storage, and delivery.

- **DataManager** loads OHLCV data from CSV, Parquet, or Arrow files with optional `fast_io=True` for binary mmap reads. A `CacheManager` provides in-memory and disk-level caching.
- **PriceFeedManager** manages real-time feeds. For crypto, it connects via Binance combined WebSocket streams (`<symbol>@kline_<interval>`). For stocks, it polls yfinance at configurable intervals.
- **DataValidator** checks for gaps, zero prices, stale timestamps, and monotonicity before data enters the pipeline.
- **RagContextProvider** (optional) feeds unstructured text through a RAG pipeline. Retrieval is point-in-time: pass `as_of_date` (or call `bind_as_of`) and only documents whose `created_at` is strictly earlier are returned; undated documents are excluded. `BaseStrategy.get_rag_context` refuses to query without an as-of date. Engines pass the bar's open time as the current date, so news published during the bar is excluded; pass the bar's close time to include it.
- **Universe tools** (`UniverseManager`, `CryptoUniverse`) answer point-in-time membership questions. `CrossSectionalMomentum` uses one when given `universe=`; without it the run inherits the survivorship bias of the symbol list.

### Layer 2: Strategy

Strategies generate position signals (+1 long, 0 flat, -1 short) from OHLC arrays.

- **Rust Kernel (`quant_core`)** implements all 18 built-in strategies in Rust via PyO3. Each strategy receives `(close, open, high, low, params)` and returns an `i8` signal array. The kernel also provides vectorized indicators (EMA, RSI, ATR, MACD, Bollinger bands, etc.), fill simulation helpers, and alpha factor computation.
- **Strategy Registry** (`backtest/strategies/_registry.py`) unifies Rust and Python strategies behind a common interface. Strategies are identified by name and can be queried, listed, or dispatched through `eval_kernel`.
- **Python Strategies** (`strategy/`) provide higher-level implementations (e.g., `AdaptiveRegimeEnsemble`, `CrossSectionalMomentum`) using the `BaseStrategy` protocol. Fill timing, costs and sizing for each backtest path are described in [EXECUTION_MODEL.md](EXECUTION_MODEL.md).

### Layer 3: Execution

The execution layer converts signals into orders and manages risk.

- **KernelAdapter** wraps a strategy name, parameters, and backtest config. On each new bar, it runs the kernel on the rolling OHLC window and emits buy/sell signals when the position changes.
- **MultiTFAdapter** composes multiple `KernelAdapter` instances across timeframes. Three fusion modes:
  - **trend_filter**: highest timeframe sets directional bias; lowest timeframe provides entry timing
  - **consensus**: majority vote across all timeframe positions
  - **primary**: only the designated primary timeframe generates signals
- **RiskManagedBroker** wraps the underlying broker with a risk pipeline: `RiskGate` (order-level validation) -> `PreTradeRiskManager` (22 independent checks) -> `CircuitBreaker` (daily loss / error limits) -> actual `Broker.submit_order()`.
- **Brokers**: `PaperBroker` (simulated fills), `BinanceFuturesBroker` (Binance USDT-M perpetuals), `IBKRBroker` (Interactive Brokers TWS/Gateway).

### Layer 4: Analysis

- **PerformanceAnalyzer** computes Sharpe, Sortino, Calmar, max drawdown, VaR, CVaR, Kelly fraction, and information ratio from returns or equity curves.
- **TradeJournal** persists every trade and equity snapshot to SQLite for audit and replay.
- **Dashboard** (optional, `extras/dashboard/`) provides a real-time Dash/Plotly web interface with equity charts, candlestick views, position tables, PnL bar charts, and trade logs.

---

## Rust Kernel Integration

```mermaid
flowchart LR
    Python["Python: kernels.py"] -->|"PyO3 FFI"| Rust["quant_core (Rust)"]
    Rust -->|"numpy arrays"| Python
    subgraph RustCrate [quant_core crate]
        Lib[lib.rs - PyModule]
        Strats[strategies.rs - 18 strategies]
        Ind[indicators.rs - EMA / RSI / ATR / ...]
        Dispatch[dispatch.rs - eval_kernel]
        FillSim[fill_sim.rs - market impact]
        Alpha[alpha_factors.rs]
        Lib --> Dispatch --> Strats
        Lib --> Ind
        Lib --> FillSim
        Lib --> Alpha
    end
```

The Rust kernel is compiled as a Python extension module via **maturin** and **PyO3**. Key design decisions:

1. **Zero-copy arrays**: NumPy arrays are passed to Rust as `&[f64]` slices without copying via `pyo3::numpy`.
2. **Strategy trait**: Each strategy implements a `Strategy` trait with `generate_signals(&self, c, o, h, l, params) -> Vec<i8>`. Strategies register themselves in a global registry on module load.
3. **Execution in Rust**: `eval_kernel` generates signals and then runs the full backtest execution loop (position tracking, commission, slippage, stop-loss, funding costs) entirely in Rust, returning `(return%, max_dd%, n_trades, equity_curve, final_position)`.
4. **Release profile**: `opt-level=3`, `lto="fat"`, `codegen-units=1` for maximum single-thread performance. Rayon is available for parallel parameter scanning.

---

## Risk Management Pipeline

Orders pass through multiple layers before reaching the broker:

```mermaid
flowchart TD
    Signal[Strategy Signal] --> RG[RiskGate]
    RG -->|"valid action/symbol/qty"| PTR[PreTradeRiskManager]
    PTR -->|"22 checks"| CB[CircuitBreaker]
    CB -->|"daily loss / error count OK"| Broker[Broker.submit_order]
    PTR -->|"CRITICAL failure"| Block[Order Blocked]
    CB -->|"tripped"| Block
    RG -->|"invalid"| Block
```

### Pre-Trade Risk Checks (22)

| Category | Checks |
|----------|--------|
| **Position sizing** | FatFingerCheck, LeverageCheck, ConcentrationCheck, PositionLimitCheck |
| **Drawdown** | DrawdownCheck, DailyLossCheck |
| **Market data** | BadTickCheck, StaleDataCheck, TradingHoursCheck, ModelStalenessCheck |
| **Execution** | SelfTradeCheck, TurnoverCheck, SlippageModelCheck |
| **Margin / liquidation** | LiquidationProximityCheck, LiquidationCascadeCheck, FundingExposureCheck |
| **Portfolio risk** | VaRCheck, CVaRCheck, CorrelationCheck, BasisRiskCheck |
| **Counterparty** | CounterpartyRiskCheck, BorrowCostSpikeCheck |

A CRITICAL failure on any check blocks the order immediately. WARNING-level failures are logged but allowed through (unless `strict_mode=True`).

---

## Live Trading Event Loop

```mermaid
sequenceDiagram
    participant Feed as PriceFeedManager
    participant Runner as TradingRunner
    participant Adapter as KernelAdapter
    participant Risk as RiskManagedBroker
    participant Broker as PaperBroker
    participant Journal as TradeJournal

    Feed->>Runner: on_bar(symbol, interval, ohlcv)
    Runner->>Runner: Update rolling window
    Runner->>Adapter: on_bar(window) -> signal
    alt Signal generated
        Runner->>Risk: submit_order(symbol, action, qty)
        Risk->>Risk: RiskGate + 22 checks + CircuitBreaker
        Risk->>Broker: submit_order(...)
        Broker-->>Runner: Fill confirmation
        Runner->>Journal: record_trade(...)
    end
    Runner->>Runner: Update equity snapshot
    Runner->>Runner: Check stop-loss / take-profit
```

The `TradingRunner` is an async event loop that:

1. Subscribes to price feeds (WebSocket for crypto, polling for stocks)
2. Maintains rolling OHLC windows per symbol per interval
3. Runs strategy adapters on each new bar
4. Submits orders through the risk pipeline
5. Records trades and equity snapshots to the journal
6. Runs position reconciliation against the broker every 60 seconds
7. Exposes health/metrics endpoints for monitoring

The kill switch (`KillSwitch`) can be triggered manually or from the dashboard to immediately flatten all positions and halt trading.

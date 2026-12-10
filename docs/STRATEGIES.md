# Strategy Reference

The framework includes 18 built-in strategies implemented in Rust for maximum performance. All strategies generate position signals: `+1` (long), `0` (flat), `-1` (short).

## Strategy Overview

| # | Strategy | Category | Description |
|---|----------|----------|-------------|
| 1 | **MA** | Trend | Moving average crossover (short/long periods) |
| 2 | **RSI** | Mean Reversion | Relative Strength Index with oversold/overbought thresholds |
| 3 | **MACD** | Trend / Momentum | Moving Average Convergence Divergence (fast/slow/signal) |
| 4 | **Bollinger** | Mean Reversion | Bollinger Bands breakout/reversion |
| 5 | **Keltner** | Trend | Keltner Channel (EMA + ATR bands) |
| 6 | **Turtle** | Trend | Donchian breakout with ATR-based stops (Turtle Traders style) |
| 7 | **Donchian** | Trend | Donchian channel breakout with ATR trailing stop |
| 8 | **MESA** | Adaptive | MESA Adaptive Moving Average (Ehlers) with fast/slow limit |
| 9 | **KAMA** | Adaptive | Kaufman Adaptive Moving Average with ATR filter |
| 10 | **Drift** | Momentum | Drift detection with lookback, threshold, and hold period |
| 11 | **RAMOM** | Momentum | Risk-Adjusted Momentum with volatility normalization |
| 12 | **DualMom** | Momentum | Dual momentum (fast vs slow lookback) |
| 13 | **MomBreak** | Momentum | Momentum breakout near highs/lows with hold period |
| 14 | **MultiFactor** | Composite | RSI + Momentum + Volatility multi-factor scoring |
| 15 | **VolRegime** | Regime | Volatility regime detection (low-vol MA, high-vol RSI) |
| 16 | **RegimeEMA** | Regime | ATR-based regime switch between fast/slow/trend EMAs |
| 17 | **ZScore** | Mean Reversion | Z-score of price with entry/exit/stop thresholds |
| 18 | **Consensus** | Composite | Multi-indicator voting (MA + RSI + Momentum) |

## Detailed Parameters

### MA -- Moving Average Crossover

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `short` | Short MA period | 5 -- 95 (step 5) |
| `long` | Long MA period | short+5 -- 200 (step 8) |

Goes long when short MA crosses above long MA; short when it crosses below.

### RSI -- Relative Strength Index

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `period` | RSI lookback period | 5 -- 100 (step 7) |
| `oversold` | Buy threshold | 15, 20, 25, 30, 35 |
| `overbought` | Sell threshold | 60, 65, 70, 75, 80, 85 |

Goes long when RSI drops below oversold; short when it rises above overbought.

### MACD -- Moving Average Convergence Divergence

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `fast` | Fast EMA period | 4 -- 49 (step 5) |
| `slow` | Slow EMA period | fast+5 -- 119 (step 8) |
| `signal` | Signal line period | 3 -- min(slow, 50)-1 (step 6) |

Goes long when MACD line crosses above signal; short on crossover below.

### Bollinger -- Bollinger Bands

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `period` | Moving average period | 10 -- 115 (step 5) |
| `num_std` | Standard deviation multiplier | 1.0, 1.5, 2.0, 2.5, 3.0 |

Uses price position relative to Bollinger Bands for breakout/reversion signals.

### Keltner -- Keltner Channel

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `ema_period` | EMA center line period | 10 -- 90 (step 10) |
| `atr_period` | ATR period for bands | 10, 14, 20 |
| `atr_mult` | ATR multiplier for band width | 1.0 -- 3.0 (step 0.5) |

Trend-following on Keltner Channel breakouts.

### Turtle -- Turtle Trading

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `entry_period` | Donchian entry lookback | 10 -- 70 (step 10) |
| `exit_period` | Donchian exit lookback | 5 -- 39 (step 7) |
| `atr_period` | ATR period for stops | 10, 14, 20 |
| `atr_mult` | ATR multiplier for stop distance | 1.5, 2.0, 2.5, 3.0 |

Classic Turtle Trading breakout system with ATR-based position stops.

### Donchian -- Donchian Channel

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `entry_period` | Channel lookback | 10, 20, 40, 60, 80 |
| `atr_period` | ATR period | 10, 14, 20 |
| `atr_mult` | ATR trailing stop multiplier | 1.5, 2.0, 2.5, 3.0 |

Price breaks above/below Donchian channel with ATR trailing stop.

### MESA -- MESA Adaptive Moving Average

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `fast_limit` | Fast adaptation limit | 0.3, 0.5, 0.7 |
| `slow_limit` | Slow adaptation limit | 0.02, 0.05, 0.10 |

Ehlers' MESA method adapts to the dominant cycle in price data.

### KAMA -- Kaufman Adaptive Moving Average

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `er_period` | Efficiency Ratio lookback | 10, 15, 20 |
| `fast_sc` | Fast smoothing constant | 2, 3 |
| `slow_sc` | Slow smoothing constant | 20, 30, 50 |
| `atr_mult` | ATR filter multiplier | 1.5 -- 3.0 (step 0.5) |
| `atr_period` | ATR period | 14, 20 |

Adapts smoothing speed based on market efficiency; ATR filter reduces false signals.

### Drift -- Drift Detection

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `lookback` | Return lookback window | 10, 20, 40, 60, 80, 100 |
| `drift_threshold` | Directional drift threshold | 0.55, 0.60, 0.65, 0.70 |
| `hold_period` | Minimum hold bars | 3, 7, 11, 15, 19, 25 |

Detects directional drift (proportion of up-moves) and holds position for a fixed period.

### RAMOM -- Risk-Adjusted Momentum

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `mom_period` | Momentum lookback | 5 -- 95 (step 15) |
| `vol_period` | Volatility lookback | 5 -- 45 (step 10) |
| `entry_z` | Entry z-score threshold | 1.0, 2.0, 3.0 |
| `exit_z` | Exit z-score threshold | 0.0, 0.5, 1.0 |

Normalizes momentum by volatility; enters when z-score exceeds threshold.

### DualMom -- Dual Momentum

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `fast_lookback` | Fast momentum period | 5, 10, 20, 30, 50 |
| `slow_lookback` | Slow momentum period | 30, 50, 80, 120, 200 |

Combines fast and slow momentum: long when both positive, short when both negative.

### MomBreak -- Momentum Breakout

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `period` | Lookback for high/low | 20, 40, 60, 100 |
| `proximity` | Proximity to high/low (fraction) | 0.00, 0.02, 0.05, 0.08 |
| `hold_period` | Bars to hold after entry | 5, 10, 20 |
| `exit_mult` | Exit multiplier | 1.5, 2.0, 3.0 |

Enters on breakout near recent highs/lows; holds for a specified period.

### MultiFactor -- Multi-Factor Scoring

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `rsi_period` | RSI lookback | 7, 14, 21 |
| `mom_period` | Momentum lookback | 10, 20, 40 |
| `vol_period` | Volatility lookback | 10, 20 |
| `long_thresh` | Long entry score threshold | 1.5, 2.0, 2.5 |
| `short_thresh` | Short entry score threshold | 0.3, 0.5, 0.7 |

Combines RSI, momentum, and volatility into a composite score for entry decisions.

### VolRegime -- Volatility Regime

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `atr_period` | ATR period for regime detection | 14, 20 |
| `vol_threshold` | Volatility regime boundary | 0.015, 0.020, 0.030 |
| `ma_short` | Short MA (low-vol regime) | 5, 10, 20 |
| `ma_long` | Long MA (low-vol regime) | 30, 50, 80 |
| `rsi_oversold` | RSI oversold (high-vol regime) | 25, 30 |
| `rsi_overbought` | RSI overbought (high-vol regime) | 70, 75 |

Switches between MA crossover (low volatility) and RSI mean-reversion (high volatility).

### RegimeEMA -- Regime-Switching EMA

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `atr_period` | ATR period | 14, 20 |
| `vol_threshold` | Regime switch threshold | 0.015, 0.020, 0.025 |
| `fast_ema` | Fast EMA period | 5, 10, 15 |
| `slow_ema` | Slow EMA period | 30, 50 |
| `trend_ema` | Trend EMA period | 80, 100, 150 |

Uses ATR to detect volatility regime, then applies fast/slow EMA crossover with trend filter.

### ZScore -- Z-Score Reversion

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `lookback` | Rolling statistics window | 15, 20, 30, 50, 80 |
| `entry_z` | Entry z-score threshold | 1.5, 2.0, 2.5, 3.0 |
| `exit_z` | Exit z-score threshold | 0.0, 0.5, 1.0 |
| `stop_z` | Stop-loss z-score | 2.5, 3.0, 4.0 |

Mean-reversion based on z-score of price relative to rolling mean/std.

### Consensus -- Multi-Indicator Voting

| Parameter | Description | Default Range |
|-----------|-------------|---------------|
| `ma_short` | Short MA period | 10, 20 |
| `ma_long` | Long MA period | 50, 100, 150 |
| `rsi_period` | RSI period | 14, 21 |
| `mom_lookback` | Momentum lookback | 10, 20, 40 |
| `rsi_oversold` | RSI oversold | 25, 30 |
| `rsi_overbought` | RSI overbought | 70, 75 |
| `vote_threshold` | Minimum votes for signal | 2, 3 |

Combines MA crossover, RSI, and momentum as independent voters. Signal requires at least `vote_threshold` indicators to agree.

---

## Strategy Categories

### Trend Following
Strategies that profit from sustained directional moves: **MA**, **MACD**, **Keltner**, **Turtle**, **Donchian**.

### Mean Reversion
Strategies that bet on price returning to a mean: **RSI**, **Bollinger**, **ZScore**.

### Momentum
Strategies based on rate-of-change or directional persistence: **Drift**, **RAMOM**, **DualMom**, **MomBreak**.

### Adaptive
Strategies that dynamically adjust to market conditions: **MESA**, **KAMA**.

### Regime-Based
Strategies that switch behavior based on detected market regime: **VolRegime**, **RegimeEMA**.

### Composite / Multi-Factor
Strategies that combine multiple indicators: **MultiFactor**, **Consensus**.

---

## Python Strategy Classes

`quant_framework.strategy` also has `BaseStrategy` subclasses for the event engine (`BacktestEngine.run(strategy, df)`). Their labels, filters and sizing are point-in-time; items marked **(changed in this fix series)** behave differently from earlier versions:

| Class | Point-in-time behaviour |
|---|---|
| `MLStrategy` | Trains on features at bar *t* against the direction of the *next* bar's return; the current bar, whose label is unknown, is left out of training. **(changed in this fix series)** |
| `LorentzianClassificationStrategy` | Training bar *j* is labelled `sign(close[j + lookback_bars] − close[j])`, and only bars whose label is known at bar *i* (`j + lookback_bars ≤ i`) are used. Entries need ADX ≥ `adx_threshold`. **(changed in this fix series)** |
| `KAMAStrategy` | The fast-path KAMA cache is kept per symbol, so multi-symbol runs don't reuse another symbol's values. **(changed in this fix series)** |
| `CrossSectionalMomentum` | Rebalances on bars 1, 1 + `rebalance_freq`, …; `rebalance_freq=1` rebalances every bar. Pass `universe=` (`UniverseManager`, `CryptoUniverse` or a callable) to rank only point-in-time members; without it a survivorship warning is logged. **(changed in this fix series)** |
| `AdaptiveRegimeEnsemble`, `MicrostructureMomentum` | Entries are sized by inverse volatility instead of the engine's full-NAV default. **(changed in this fix series)** |

VPIN (`alpha.order_flow`, `quant_core.rust_vpin`, used by `MicrostructureMomentum`) sizes volume buckets from the volume seen up to each bar and only reports completed buckets, so values never depend on later bars. Early values, before about `n_buckets` buckets have filled, are noisy. **(changed in this fix series)**

---

## Adding a Custom Strategy

### Option 1: Register a Python Strategy

```python
from quant_framework.backtest.strategies import register_py_strategy
import numpy as np

def my_strategy(c, o, h, l, params):
    """Return int8 position array: +1 long, 0 flat, -1 short."""
    period = int(params[0])
    positions = np.zeros(len(c), dtype=np.int8)
    for i in range(period, len(c)):
        if c[i] > c[i - period]:
            positions[i] = 1
        else:
            positions[i] = -1
    return positions

register_py_strategy(
    name="MyMomentum",
    signal_fn=my_strategy,
    params=[("period", 20)],
)
```

### Option 2: Implement in Rust

Add your strategy in `rust/src/kernels/rust_strategies.rs`:

```rust
pub struct MyStrategy;

impl Strategy for MyStrategy {
    fn name(&self) -> &str { "MyStrategy" }

    fn generate_signals(
        &self, c: &[f64], o: &[f64], h: &[f64], l: &[f64], params: &[f64],
    ) -> Vec<i8> {
        let period = params[0] as usize;
        let mut signals = vec![0i8; c.len()];
        for i in period..c.len() {
            signals[i] = if c[i] > c[i - period] { 1 } else { -1 };
        }
        signals
    }
}
```

Register it in `rust/src/lib.rs` and rebuild with `maturin develop --release`.

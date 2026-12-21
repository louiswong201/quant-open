# Execution and Cost Model

What a backtest in this framework assumes about fills, fees, funding, sizing and stops. Read it before trusting a backtest number, and before comparing numbers from different entry points: the three paths below share `BacktestConfig` but do not model every cost the same way.

## Execution paths

| Path | Entry points | Used by |
|---|---|---|
| Rust kernel (`quant_core`) | `backtest()`, `optimize()`, `run_kernel()`, `run_kernel_detailed()`, `eval_kernel*()`, `scan_all_kernels()` | parameter scans, `scripts/comprehensive_backtest.py`, the README examples |
| Python multi-timeframe | `backtest_multi_tf()` (equity from `_equity_from_fused_positions` in `kernel_common.py`) | multi-TF fusion, `examples/multi_tf_backtest_example.py` |
| Python event engine | `BacktestEngine.run(strategy, df)` (`_dataframe_runner.py`) and `BacktestEngine.run(strategy, "SYM", start, end)` (`backtest_engine.py`) | strategy classes with `on_bar`, `examples/example_ma_strategy.py` |

All three share `BacktestConfig` (`quant_framework/backtest/config.py`) and translate it differently; the kernel path goes through `config_to_kernel_costs()` in `kernel_common.py`.

## Fill timing

- A signal is computed from bar *i* (its close is known) and filled at bar *i+1*'s **open**: `open × (1 + slip)` for buys, `open × (1 − slip)` for sells. This holds for the kernel and for the Python engines' default `market_fill_mode="next_open"`. With `"close"` the Python engines fill on the signal bar's close.
- The Python engine sizes an order when the signal is generated, from the signal bar's close, and fills it at the next open.
- Bars are labelled by their **open** time. A daily bar dated `2024-03-04` is only complete after that day's close.

## Commission

- Kernel: one rate `cm` applied on both legs. A long round trip returns `(exit × (1 − cm)) / (entry × (1 + cm))`, and the P&L is multiplied by leverage.
- The rate is `effective_commission_pct_buy/sell`. An explicit `commission_pct_buy/sell` always wins. Left unset, crypto uses `maker_ratio × commission_pct_maker + (1 − maker_ratio) × commission_pct_taker` and other asset classes use a flat 10 bp. `maker_ratio` defaults to 0, so a market order pays the taker fee (5 bp on `crypto()`). The kernel charges the mean of the buy and sell rates, the same numbers the Python engines use.
- Fixed per-order and per-share commissions exist only in the Python engines.

## Slippage

- Kernel: buy slippage `slippage_bps_buy × sqrt(leverage)` and sell slippage `slippage_bps_sell × sqrt(leverage)`, each on its own side.
- Python engines: `slippage_bps_<side> × sqrt(leverage)` (`effective_slippage_bps`), plus the optional dynamic impact model in the DataManager path.

## Funding and borrow

- Kernel default (`BacktestConfig.crypto()`): each bar charges the historical USDT-M funding settlements that fall in that bar. The rate is on notional and **signed by position**: a long pays a positive rate, a short receives it; a negative rate reverses the cash flow. Settlements are summed onto the bar, not forward-filled onto every bar.
- Named stress `BacktestConfig.crypto_constant_funding_stress()`: the old constant `0.03%/day`, both sides pay, with the optional `1 + 0.02 × lev` surcharge.
- Shorts additionally pay `short_borrow_rate_annual / bars_per_year` per bar.
- Research downloads USDT-M perpetual klines (`fapi` / `fstream`), not spot.

## Position size and compounding

- Kernel: each trade deploys `deployed = equity × pfrac`, capped at `pfrac` once equity is above the initial capital. **Profits are not compounded**, while losses shrink later positions.
- With `position_fraction = 1.0` and leverage > 1, `pfrac` is reduced automatically (`POSITION_FRAC`: 2x → 0.90, 5x → 0.60, 10x → 0.40, …) unless `auto_scale_position_fraction=False`.
- Python engine: a signal without `shares` is sized as `NAV × fraction × leverage / price`, where `fraction` is `position_fraction` (or `default_position_fraction` when `auto_position_sizing=True`). A buy first covers an open short and a sell first closes an open long. `AdaptiveRegimeEnsemble` and `MicrostructureMomentum` size their own entries by inverse volatility.

## Leverage, margin and liquidation

- The kernels have no separate liquidation engine. With no `stop_loss_pct`, the stop is `liquidation_threshold_pct`, and when leverage is above 1 that threshold also caps `stop_loss_pct`. Equity is floored at 1% of the initial capital (`tr < 0.01`), where the position is closed. `liquidation_penalty_bps` is not applied in the kernel.
- The Python engines (`PortfolioTracker.process_bar_costs`) close a leveraged position when its loss reaches `liquidation_threshold_pct`; the DataManager path adds `liquidation_penalty_bps` of slippage to that fill.

## Stops

- The kernel stop is measured on the **leveraged** return of the position: it triggers when `(raw − 1) × lev < −sl`. The trigger uses the bar's low (longs) or high (shorts).
- The default `sl` is `stop_loss_pct`, or 0.80 when unset. `safe_stop_loss(lev)` returns 0.40 up to 1x, otherwise `min(0.40, 0.80 / lev)`. At 5x that is 0.16, a **3.2%** price move; at 10x it is 0.08, a **0.8%** price move. High-leverage runs stop out often, so the stop fill assumption matters.
- Unrealised loss in the equity curve is clamped at `−sl`.
- Stop fill, kernel and the Python multi-TF executor: the booked loss is `max(sl, the loss at the bar's open) + stop_loss_slippage_pct`. A bar that gaps through the stop costs the gap. A bar that only trades through the stop intraday, and opens on the right side of it, costs `sl` plus the slippage.
- Python event engines: a stop, trailing stop or liquidation fills at the trigger level, or at the open when the bar gaps through it, plus `stop_loss_slippage_pct`. A take-profit fills at its target, with no stop slippage. When a bar touches both, the stop wins.

## Multi-timeframe fusion

- Each timeframe contributes the kernel's **target** position, decided at that bar's close. A coarse target is forward-filled onto the fine grid only from the fine bar whose close is at or after the coarse bar's close (`_bar_close_times`, `_forward_fill_to_grid`), then fused (`trend_filter`, `consensus`, `primary`).
- A move inside a coarse bar, including a stop, cannot change the fused position of the fine bars that closed before it. Stops on the fused book are applied by the fine-bar executor.

## Data

- `examples/download_multi_tf_data.py` writes `data/<interval>/<SYMBOL>_<interval>.csv` (USDT-M perpetual klines plus a `funding_rate` column) and drops the bar that is still forming at download time.
- The 9-coin universe (`BTC ETH BNB SOL XRP ADA DOGE AVAX DOT`) and the stock list are today's large caps chosen in hindsight: results carry **survivorship bias**. `CrossSectionalMomentum` accepts a point-in-time `universe` (`UniverseManager`, `CryptoUniverse` or a callable). The kernel scans and `comprehensive_backtest.py` do not use one.
- Stock daily bars from yfinance are dividend-adjusted, intraday bars are not, so daily and intraday price levels differ.
- Annualisation uses `bars_per_year` from the interval preset (crypto 365 days, stocks 252 trading days).

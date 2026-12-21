"""Async trading runner — the central event loop for paper/live trading.

Ties together PriceFeed + Strategy/KernelAdapter + Broker + TradeJournal.
Publishes state updates via callbacks for the dashboard.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import platform
import signal
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..backtest.config import BacktestConfig
from ..broker.base import Broker
from ..broker.live_order_manager import LiveOrderManager
from ..broker.paper import apply_fill
from ..features.online_engine import FeatureSnapshot, OnlineFeatureEngine
from .audit import AuditTrail
from .events import InMemoryEventBus
from .kill_switch import KillSwitch
from .kernel_adapter import KernelAdapter, MultiTFAdapter
from .price_feed import BarEvent, PriceFeedManager, TickEvent
from .risk import RiskManagedBroker, is_risk_reducing
from .runtime_slo import LiveRuntimeSLO, RuntimeMetrics
from .trade_journal import TradeJournal

logger = logging.getLogger(__name__)

_FUNDING_HOSTS = ("https://fapi.binance.com", "https://www.binance.com")


def _last_perp_funding_rate(symbol: str) -> Optional[float]:
    """Latest USDT-M funding rate from premiumIndex, or None if unreachable."""
    import json
    import urllib.request

    sym = symbol.upper()
    if not sym.endswith("USDT"):
        sym = f"{sym}USDT"
    for host in _FUNDING_HOSTS:
        url = f"{host}/fapi/v1/premiumIndex?symbol={sym}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "quant-framework/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode())
            return float(payload["lastFundingRate"])
        except Exception as e:
            logger.debug("funding rate fetch failed on %s: %s", host, e)
    return None


class TradingRunner:
    """Async event loop that drives paper/live trading.

    On each new bar from PriceFeedManager:
      1. Update the rolling window
      2. Generate signals via KernelAdapter(s) or BaseStrategy
      3. Submit orders via Broker (with risk checks)
      4. Record trades and equity to TradeJournal
      5. Invoke dashboard update callback

    Position sizing: each new position uses ``position_size_pct`` of account
    equity as margin, i.e. notional = equity * position_size_pct * leverage.
    When ``position_size_pct`` is None the fraction comes from the
    BacktestConfig exactly as the backtest kernels size it.

    Between bars, real-time tick updates drive:
      - Stoploss / take-profit monitoring (matching kernel behaviour)
      - Live PnL & equity tracking for the dashboard
    """

    def __init__(
        self,
        feed: PriceFeedManager,
        broker: Broker,
        journal: TradeJournal,
        strategies: Dict[str, Union[KernelAdapter, MultiTFAdapter]],
        *,
        bt_config: Optional[BacktestConfig] = None,
        symbol_configs: Optional[Dict[str, BacktestConfig]] = None,
        position_size_pct: Optional[float] = None,
        symbol_size_overrides: Optional[Dict[str, float]] = None,
        equity_snapshot_interval: float = 60.0,
        on_update: Optional[Callable[[], Any]] = None,
        order_manager: Optional[LiveOrderManager] = None,
        audit_trail: Optional[AuditTrail] = None,
        event_bus: Optional[InMemoryEventBus] = None,
        feature_engine: Optional[OnlineFeatureEngine] = None,
        slo: Optional[LiveRuntimeSLO] = None,
        alert_manager: Optional[Any] = None,
        reconciler: Optional[Any] = None,
    ):
        self._feed = feed
        self._broker = broker
        self._journal = journal
        self._strategies = strategies
        self._bt_config = bt_config
        self._symbol_configs = symbol_configs or {}
        self._pos_size_pct = position_size_pct
        self._symbol_size_overrides = symbol_size_overrides or {}
        self._eq_interval = equity_snapshot_interval
        self._on_update = on_update
        self._order_manager = order_manager or LiveOrderManager()
        self._audit = audit_trail
        self._event_bus = event_bus
        self._feature_engine = feature_engine or OnlineFeatureEngine()
        self._runtime_metrics = RuntimeMetrics(slo=slo)
        self._alert_manager = alert_manager  # AlertManager for Telegram/Discord/console alerts
        self._reconciler = reconciler  # PositionReconciler for exchange sync
        self._running = False
        self._last_eq_snapshot = 0.0
        self._bar_count = 0
        self._tick_count = 0
        self._entry_prices: Dict[str, tuple[float, float]] = {}
        self._entry_lock = asyncio.Lock()
        self._live_prices: Dict[str, float] = {}
        self._sl_triggered: Dict[str, bool] = {}
        self._state_cache: Optional[Dict[str, Any]] = None
        self._state_cache_ts: float = 0.0
        self._STATE_CACHE_TTL: float = 1.5
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._kill_switch_active = False
        self._kill_switch_reason = ""
        self._kill_switch_triggered_at = ""
        self._kill_switch_in_progress = False
        self._kill_switch_unflattened: Dict[str, float] = {}
        self._inflight_orders = 0
        self._shutdown_task: Optional[asyncio.Task] = None
        self._recent_trades: Deque[Dict[str, Any]] = deque(maxlen=5000)
        self._recent_signals: Deque[Dict[str, Any]] = deque(maxlen=5000)
        self._equity_points: Deque[Dict[str, Any]] = deque(maxlen=5000)
        self._daily_pnl: Dict[str, Dict[str, Any]] = {}
        self._feature_snapshots: Dict[str, Dict[str, Any]] = {}
        self._initial_cash = float(getattr(getattr(self._broker, "_broker", self._broker), "_initial_cash_stored", 100_000.0) or 100_000.0)
        self._last_daily_reset_date: Optional[str] = None
        self._last_funding_hour: int = -1  # Track last funding application (every 8h)
        self._background_tasks: set = set()
        cb = self._circuit_breaker()
        if cb is not None and hasattr(cb, "add_trip_listener"):
            cb.add_trip_listener(self._on_circuit_breaker_trip)

        # Backtest engine used for live risk validation (same cost model
        # and risk checks as backtesting — eliminates backtest/live divergence).
        self._backtest_engine = None
        if bt_config is not None:
            try:
                from ..backtest.backtest_engine import BacktestEngine
                self._backtest_engine = BacktestEngine(config=bt_config)
                logger.info("TradingRunner using BacktestEngine for risk validation")
            except ImportError:
                pass

        self._hydrate_read_models()

    async def run(self, lookback: int = 200) -> None:
        self._running = True
        loop = asyncio.get_running_loop()
        self._loop = loop

        # Wire live price provider into RiskManagedBroker for accurate NAV calculation
        if isinstance(self._broker, RiskManagedBroker):
            self._broker.set_price_provider(self._get_prices)
            logger.info("Price provider wired into RiskManagedBroker for NAV calculation")

        if self._event_bus is not None:
            await self._event_bus.start()
        if platform.system() != "Windows":
            for sig_name in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig_name, self._shutdown)
                except NotImplementedError:
                    pass
        else:
            atexit.register(self._shutdown)

        # Start position reconciler (polls exchange every 60s)
        self._reconciler_task = None
        if self._reconciler is not None:
            self._reconciler_task = asyncio.create_task(self._reconciler.run())
            self._reconciler_task.add_done_callback(
                lambda t: logger.critical("Reconciler task exited: %s", t.exception()) if t.exception() else None
            )
            logger.info("Position reconciler started (60s interval)")

        logger.info("Starting price feeds...")
        await self._feed.start_all(lookback=lookback)

        self._warmup_strategies()
        self._sync_strategy_positions_to_broker()

        self._feed.on_bar(self._on_bar)
        self._feed.on_tick(self._on_tick)
        halt_hook = getattr(self._feed, "on_halt", None)
        if callable(halt_hook):
            halt_hook(self._on_feed_halt)
        self._take_equity_snapshot()

        sl = self._bt_config.stop_loss_pct if self._bt_config else None
        tp = self._bt_config.take_profit_pct if self._bt_config else None
        logger.info(
            "Trading runner started. Tick monitoring: SL=%s TP=%s. Waiting for bars...",
            f"-{sl*100:.1f}%" if sl else "off",
            f"+{tp*100:.1f}%" if tp else "off",
        )
        try:
            await self._feed.run()
        except Exception as exc:
            # No more prices means no stops: flatten rather than hold blind.
            logger.critical("Price feed failed (%s); flattening all positions", exc)
            await self._activate_kill_switch(f"price_feed_dead: {exc}")
            raise
        if self._shutdown_task is not None:
            await self._shutdown_task

    def _hydrate_read_models(self) -> None:
        try:
            eq_curve = self._journal.get_equity_curve(limit=2000)
            for _, row in eq_curve.iterrows():
                self._equity_points.append(
                    {
                        "timestamp": pd.Timestamp(row["timestamp"]).isoformat() if "timestamp" in row else "",
                        "equity": float(row.get("equity", 0.0)),
                        "cash": float(row.get("cash", 0.0)),
                        "positions": row.get("positions", "{}"),
                    }
                )
        except Exception as exc:
            logger.warning("Failed to hydrate equity curve: %s", exc)
        try:
            trades = self._journal.get_trades(limit=2000)
            if not trades.empty:
                for _, row in trades.iloc[::-1].iterrows():
                    self._recent_trades.append(dict(row))
                    day = str(pd.Timestamp(row["timestamp"]).date()) if "timestamp" in row else ""
                    bucket = self._daily_pnl.setdefault(day, {"date": day, "daily_pnl": 0.0, "n_trades": 0})
                    bucket["daily_pnl"] += float(row.get("pnl", 0.0))
                    bucket["n_trades"] += 1
        except Exception as exc:
            logger.warning("Failed to hydrate trade history: %s", exc)
        try:
            signals = self._journal.get_signals(limit=2000)
            if not signals.empty:
                for _, row in signals.iloc[::-1].iterrows():
                    self._recent_signals.append(dict(row))
        except Exception as exc:
            logger.warning("Failed to hydrate signal history: %s", exc)

    def _publish_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish_nowait(event_type, payload)

    def _record_signal_read_model(
        self,
        *,
        symbol: str,
        signal_type: str,
        strategy: str,
        params: Dict[str, Any],
        timestamp: Optional[datetime] = None,
    ) -> None:
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        self._recent_signals.append(
            {
                "timestamp": ts,
                "symbol": symbol,
                "strategy": strategy,
                "signal_type": signal_type,
                "params": params,
            }
        )

    def _record_trade_read_model(
        self,
        *,
        symbol: str,
        side: str,
        shares: float,
        price: float,
        commission: float,
        pnl: float,
        strategy: str,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        row = {
            "timestamp": ts,
            "symbol": symbol,
            "side": side,
            "shares": shares,
            "price": price,
            "commission": commission,
            "pnl": pnl,
            "strategy": strategy,
            "metadata": metadata or {},
        }
        self._recent_trades.append(row)
        day = str(pd.Timestamp(ts).date())
        bucket = self._daily_pnl.setdefault(day, {"date": day, "daily_pnl": 0.0, "n_trades": 0})
        bucket["daily_pnl"] += float(pnl)
        bucket["n_trades"] += 1

    def _record_equity_read_model(
        self,
        *,
        equity: float,
        cash: float,
        positions: Dict[str, Any],
        timestamp: Optional[datetime] = None,
    ) -> None:
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        self._equity_points.append(
            {
                "timestamp": ts,
                "equity": float(equity),
                "cash": float(cash),
                "positions": dict(positions),
            }
        )

    async def _submit_signal(
        self,
        signal: Dict[str, Any],
        *,
        signal_ts: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if self._kill_switch_active:
            logger.warning("Order rejected: kill switch is active")
            return {"status": "rejected", "reason": "kill_switch_active"}
        # Block orders if position reconciler detected critical mismatch
        if self._reconciler is not None and self._reconciler.is_halted:
            logger.warning("Order rejected: position reconciler halted (%s)", self._reconciler.halt_reason)
            return {"status": "rejected", "reason": f"reconciler_halt: {self._reconciler.halt_reason}"}
        # Gap halt: stop opening risk; closes and stop-losses still go through.
        symbol = str(signal.get("symbol") or "")
        if self._feed_is_halted(symbol) and not is_risk_reducing(signal, self._broker.get_positions()):
            logger.warning("Order rejected: market-data feed halted for %s", symbol or "?")
            return {"status": "rejected", "reason": "feed_halt"}
        # One id per intent: a resubmission of this signal is recognised by
        # the exchange adapter instead of becoming a second order.
        signal.setdefault("client_order_id", f"qf-{uuid.uuid4().hex[:24]}")
        submit_started = time.perf_counter()
        self._publish_event("order.command", {"signal": dict(signal)})
        # In-flight orders are counted so the kill switch can wait for them
        # before flattening (otherwise a late fill re-opens the book).
        self._inflight_orders += 1
        try:
            result = await self._order_manager.submit(self._broker, signal)
            self._runtime_metrics.signal_to_submit.record_ms((time.perf_counter() - submit_started) * 1000.0)
            status = str(result.get("status", "")).lower()
            if status == "rejected":
                self._runtime_metrics.record_order_reject()
            elif status in ("error", "unknown"):
                self._runtime_metrics.record_order_error()
                if status == "unknown":
                    logger.critical(
                        "Order %s for %s has UNKNOWN state: %s",
                        signal.get("client_order_id"), signal.get("symbol", ""), result.get("message", ""),
                    )
                    if self._alert_manager is not None:
                        self._schedule(self._alert_manager.send(
                            "CRITICAL", "ORDER STATE UNKNOWN",
                            f"{signal.get('symbol', '')} {signal.get('action', '')} {signal.get('shares', '')}: "
                            f"{result.get('message', '')}",
                        ))
            elif status == "timeout":
                self._runtime_metrics.record_order_timeout()
                # CRITICAL: Cancel timed-out orders to prevent phantom fills
                order_id = result.get("order_id") or result.get("exchange_order_id")
                if order_id and not result.get("cancel_requested"):
                    try:
                        cancel_res = await self._broker.cancel_order_async(
                            str(order_id), signal.get("symbol"),
                        )
                        logger.warning(
                            "Cancelled timed-out order %s for %s: %s",
                            order_id, signal.get("symbol", ""), cancel_res.get("status", "?"),
                        )
                    except Exception as cancel_exc:
                        logger.error(
                            "Failed to cancel timed-out order %s: %s — MANUAL CHECK REQUIRED",
                            order_id, cancel_exc,
                        )
        finally:
            self._inflight_orders -= 1
        if self._audit is not None:
            try:
                fill_price = result.get("fill_price")
                signal_price = signal.get("price")
                slippage_bps = None
                if fill_price and signal_price:
                    signal_price = float(signal_price)
                    fill_price = float(fill_price)
                    if signal_price > 0:
                        slippage_bps = (fill_price - signal_price) / signal_price * 10000.0
                self._audit.record_order_lifecycle(
                    internal_id=str(result.get("order_id") or f"{signal.get('symbol','')}-{time.time_ns()}"),
                    exchange_order_id=str(result.get("exchange_order_id", "")),
                    signal_ts=signal_ts or datetime.now(timezone.utc),
                    submit_ts=signal_ts or datetime.now(timezone.utc),
                    ack_ts=datetime.now(timezone.utc),
                    fill_ts=datetime.now(timezone.utc) if status in {"filled", "partial"} else None,
                    fill_price=float(fill_price) if fill_price else None,
                    signal_price=float(signal_price) if signal_price else None,
                    latency_ms=float(result.get("latency_ms", 0.0) or 0.0),
                    slippage_bps=slippage_bps,
                )
            except Exception:
                logger.debug("audit record failure", exc_info=True)
        self._publish_event(f"order.{status or 'unknown'}", {"signal": dict(signal), "result": dict(result)})
        return result

    def _warmup_strategies(self) -> None:
        """Run kernels on loaded historical windows to initialise positions
        before the first live bar arrives."""
        for symbol, adapter in self._strategies.items():
            if isinstance(adapter, MultiTFAdapter):
                windows: Dict[str, pd.DataFrame] = {}
                for iv in adapter.intervals:
                    w = self._feed.get_window(symbol, iv)
                    if w is not None and not w.empty:
                        windows[iv] = w
                adapter.warmup(windows, symbol)
            else:
                w = self._feed.get_window(symbol)
                if w is not None and not w.empty:
                    adapter.generate_signal(w, symbol)
                    logger.info(
                        "Warmup [%s] %s position=%+d",
                        symbol, adapter.name, adapter.get_position(),
                    )

    def _maybe_reset_daily_circuit_breaker(self, bar_ts: datetime) -> None:
        today = bar_ts.strftime("%Y-%m-%d")
        if today != self._last_daily_reset_date:
            self._last_daily_reset_date = today
            broker = self._broker
            cb = getattr(broker, "_cb", None)
            if cb is not None:
                cb.reset_daily()
                logger.info("CircuitBreaker daily PnL reset for %s", today)
            # Memory cleanup: prune _daily_pnl older than 90 days
            cutoff_keys = [k for k in self._daily_pnl if k < (bar_ts - pd.Timedelta(days=90)).strftime("%Y-%m-%d")]
            for k in cutoff_keys:
                del self._daily_pnl[k]
            if cutoff_keys:
                logger.debug("Pruned %d old daily_pnl entries", len(cutoff_keys))

    def _maybe_apply_funding(self, bar_ts: datetime) -> None:
        """Apply funding rate every 8 hours (00:00, 08:00, 16:00 UTC) for paper trading.

        Crypto perpetuals charge funding 3x/day. Without this, paper trading
        overstates profitability for long positions in positive-funding regimes.
        """
        hour = bar_ts.hour
        funding_hour = (hour // 8) * 8  # 0, 8, or 16
        if funding_hour == self._last_funding_hour:
            return
        self._last_funding_hour = funding_hour

        # Only apply to paper broker (real broker handles it via exchange)
        inner = getattr(self._broker, "_broker", self._broker)
        apply_fn = getattr(inner, "apply_funding", None)
        if apply_fn is None:
            return

        prices = self._get_prices()
        total = 0.0
        applied = False
        for sym, px in prices.items():
            rate = _last_perp_funding_rate(sym)
            if rate is None:
                continue
            applied = True
            total += apply_fn({sym: px}, rate)
        if not applied:
            logger.warning("Paper funding skipped: no live USDT-M funding rate")
            return
        if abs(total) > 0.01:
            logger.info("Funding applied: $%.2f", total)

    def _update_entry_price(
        self,
        symbol: str,
        fill_price: float,
        fill_qty: float,
        side: str,
        prior_qty: Optional[float] = None,
    ) -> float:
        """Update entry price after a fill and return realized PnL.

        ``prior_qty`` is the position before the fill; when omitted it is
        taken from the entry book, or derived from the broker's position
        after the fill. Only the part of the fill that offsets the prior
        position realizes PnL; a reversal opens the remainder at the fill
        price, a partial close keeps the original entry.
        """
        sign = 1 if side == "buy" else -1
        prior = self._entry_prices.get(symbol)  # (entry_price, qty) or None
        if prior_qty is None:
            if prior is not None:
                prior_qty = float(prior[1])
            else:
                cur = float(self._broker.get_positions().get(symbol, 0.0))
                prior_qty = cur - sign * float(fill_qty)
        entry = float(prior[0]) if prior is not None else float(fill_price)
        new_qty, new_entry, _closed, pnl = apply_fill(
            float(prior_qty), entry, sign, float(fill_qty), float(fill_price),
        )
        if abs(new_qty) > 1e-12:
            self._entry_prices[symbol] = (new_entry, new_qty)
        else:
            self._entry_prices.pop(symbol, None)
        return pnl

    @staticmethod
    def _filled_qty(result: Dict[str, Any], requested: float) -> float:
        """Quantity actually executed for an order result (partial fills included)."""
        status = str(result.get("status", "")).lower()
        try:
            filled = float(result.get("filled_shares") or 0.0)
        except (TypeError, ValueError):
            filled = 0.0
        if status == "filled":
            return filled if filled > 0 else float(requested)
        if status in ("partial", "cancelled", "timeout", "expired"):
            return max(0.0, filled)
        return 0.0

    async def _book_fill(
        self,
        signal: Dict[str, Any],
        result: Dict[str, Any],
        filled: float,
        prior_qty: float,
        *,
        strategy: str,
        timestamp: Optional[datetime],
    ) -> float:
        """Record an executed quantity: entry book, PnL, journal and events."""
        symbol = signal["symbol"]
        side = signal["action"]
        fill_price = float(result.get("fill_price") or signal.get("price") or 0.0)
        commission = float(result.get("commission", 0.0) or 0.0)
        async with self._entry_lock:
            pnl = self._update_entry_price(symbol, fill_price, filled, side, prior_qty=prior_qty)
        pnl -= commission
        self._record_pnl_to_broker(pnl)

        realized = prior_qty * (1 if side == "buy" else -1) < 0
        position_after = prior_qty + (filled if side == "buy" else -filled)
        trade_metadata = {"realized": realized, "position_after": position_after}
        if str(result.get("status", "")).lower() != "filled":
            trade_metadata["order_status"] = str(result.get("status", ""))
        self._record_trade_read_model(
            symbol=symbol,
            side=side,
            shares=filled,
            price=fill_price,
            commission=commission,
            pnl=pnl,
            strategy=strategy,
            metadata=trade_metadata,
            timestamp=timestamp,
        )
        self._journal.record_trade(
            symbol=symbol,
            side=side,
            shares=filled,
            price=fill_price,
            commission=commission,
            pnl=pnl,
            strategy=strategy,
            metadata=trade_metadata,
            timestamp=timestamp,
        )
        self._publish_event(
            "order.fill",
            {
                "symbol": symbol,
                "side": side,
                "shares": filled,
                "price": fill_price,
                "commission": commission,
                "pnl": pnl,
                "strategy": strategy,
            },
        )
        return pnl

    def _plan_orders(self, sig: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Turn a target-direction signal into side-aware orders.

        The signal's action/intent give the target side (close -> flat). An
        opposite-side holding is closed with an exact reduce-only order; the
        new side is then opened with a fresh size. A holding already on the
        target side is left alone.
        """
        symbol = sig["symbol"]
        held = float(self._broker.get_positions().get(symbol, 0.0))
        intent = sig.get("intent") or "open"
        target = 0 if intent == "close" else (1 if sig["action"] == "buy" else -1)
        legs: List[Dict[str, Any]] = []
        if abs(held) > 1e-12 and (target == 0 or held * target < 0):
            legs.append({
                **sig,
                "action": "sell" if held > 0 else "buy",
                "intent": "close",
                "shares": abs(held),
                "reduce_only": True,
            })
        if target != 0 and not held * target > 1e-12:
            open_leg = {**sig, "intent": "open"}
            open_leg.pop("reduce_only", None)
            shares = self._calc_shares(open_leg)
            if shares > 0:
                open_leg["shares"] = shares
                legs.append(open_leg)
        elif target != 0:
            logger.info("Signal %s %s ignored: already holding %+.6f", sig["action"], symbol, held)
        return legs

    def _passes_backtest_risk_checks(self, order: Dict[str, Any]) -> bool:
        if self._backtest_engine is None or not self._backtest_engine._risk_checks:
            return True
        prices = self._get_prices()
        positions = self._broker.get_positions()
        cash = self._broker.get_cash()
        nav = self._broker.get_equity(prices)
        for rc in self._backtest_engine._risk_checks:
            result = rc.check(order, nav=nav, positions=positions, current_prices=prices, cash=cash)
            if not result.passed and result.severity == "CRITICAL":
                logger.info("Risk gate blocked: %s — %s", result.rule, result.details)
                return False
        return True

    async def _on_bar(self, bar: BarEvent) -> None:
        if not self._running:
            return

        self._maybe_reset_daily_circuit_breaker(bar.timestamp)
        self._maybe_apply_funding(bar.timestamp)
        self._bar_count += 1
        symbol = bar.symbol
        bar_started = time.perf_counter()

        adapter = self._strategies.get(symbol)
        if adapter is None:
            return

        if isinstance(adapter, MultiTFAdapter):
            window_df = self._feed.get_window(symbol, bar.interval)
            if window_df.empty:
                return
            arrs = self._feed.get_arrays(symbol, bar.interval)
            # Guard: reject bars with NaN/Inf in OHLC to prevent NaN signals
            for _col in ("close", "open", "high", "low"):
                _a = arrs.get(_col)
                if _a is not None and len(_a) > 0 and not np.isfinite(_a[-1]):
                    logger.warning("Skipping bar %s/%s: NaN/Inf in %s", symbol, bar.interval, _col)
                    return
            # Guard: reject negative prices (data corruption indicator)
            for _col in ("close", "open", "high", "low"):
                _a = arrs.get(_col)
                if _a is not None and len(_a) > 0 and _a[-1] <= 0:
                    logger.warning("Skipping bar %s/%s: non-positive price in %s (%.6f)", symbol, bar.interval, _col, _a[-1])
                    return
            # OHLC consistency check
            _c_arr = arrs.get("close"); _o_arr = arrs.get("open"); _h_arr = arrs.get("high"); _l_arr = arrs.get("low")
            if _c_arr is not None and _h_arr is not None and _l_arr is not None and len(_c_arr) > 0:
                _h_val, _l_val = _h_arr[-1], _l_arr[-1]
                _c_val = _c_arr[-1]
                _o_val = _o_arr[-1] if _o_arr is not None and len(_o_arr) > 0 else _c_val
                if _h_val < max(_c_val, _o_val):
                    logger.warning("OHLC inconsistency: high < max(open,close) for %s", symbol)
                    return
                if _l_val > min(_c_val, _o_val):
                    logger.warning("OHLC inconsistency: low > min(open,close) for %s", symbol)
                    return
                # Extreme bar check: high/low ratio > 10x signals data corruption
                if _l_val > 0 and _h_val / _l_val > 10.0:
                    logger.warning("Extreme bar rejected %s/%s: high/low=%.1f", symbol, bar.interval, _h_val / _l_val)
                    return
            feature_snap = self._feature_engine.update(symbol, bar.interval or "", arrs, event_time=bar.timestamp)
            self._feature_snapshots[f"{symbol}:{bar.interval or 'default'}"] = {
                "timestamp": feature_snap.timestamp,
                "feature_set_version": feature_snap.feature_set_version,
                "values": dict(feature_snap.values),
            }
            self._runtime_metrics.feature_freshness.record_ms(
                max(0.0, (time.time() - bar.timestamp.timestamp()) * 1000.0)
            )
            self._publish_event("feature.update", {"symbol": symbol, "interval": bar.interval, "snapshot": dict(feature_snap.values)})
            sig = adapter.on_bar(window_df, symbol, bar.interval, arrays=arrs)
        else:
            window_df = self._feed.get_window(symbol)
            if window_df.empty:
                return
            arrs = self._feed.get_arrays(symbol)
            # Guard: reject bars with NaN/Inf in OHLC
            for _col in ("close", "open", "high", "low"):
                _a = arrs.get(_col)
                if _a is not None and len(_a) > 0 and not np.isfinite(_a[-1]):
                    logger.warning("Skipping bar %s: NaN/Inf in %s", symbol, _col)
                    return
            # Guard: reject negative prices (data corruption indicator)
            for _col in ("close", "open", "high", "low"):
                _a = arrs.get(_col)
                if _a is not None and len(_a) > 0 and _a[-1] <= 0:
                    logger.warning("Skipping bar %s: non-positive price in %s (%.6f)", symbol, _col, _a[-1])
                    return
            # OHLC consistency check (matching multi-TF path)
            _c_arr = arrs.get("close"); _o_arr = arrs.get("open"); _h_arr = arrs.get("high"); _l_arr = arrs.get("low")
            if _c_arr is not None and _h_arr is not None and _l_arr is not None and len(_c_arr) > 0:
                _h_val, _l_val = _h_arr[-1], _l_arr[-1]
                _c_val = _c_arr[-1]
                _o_val = _o_arr[-1] if _o_arr is not None and len(_o_arr) > 0 else _c_val
                if _h_val < max(_c_val, _o_val):
                    logger.warning("OHLC inconsistency: high < max(open,close) for %s", symbol)
                    return
                if _l_val > min(_c_val, _o_val):
                    logger.warning("OHLC inconsistency: low > min(open,close) for %s", symbol)
                    return
                if _l_val > 0 and _h_val / _l_val > 10.0:
                    logger.warning("Extreme bar rejected %s: high/low=%.1f", symbol, _h_val / _l_val)
                    return
            cfg = self._get_config(symbol)
            feature_interval = bar.interval or (cfg.interval if cfg else "")
            feature_snap = self._feature_engine.update(symbol, feature_interval, arrs, event_time=bar.timestamp)
            self._feature_snapshots[f"{symbol}:{bar.interval or 'default'}"] = {
                "timestamp": feature_snap.timestamp,
                "feature_set_version": feature_snap.feature_set_version,
                "values": dict(feature_snap.values),
            }
            self._runtime_metrics.feature_freshness.record_ms(
                max(0.0, (time.time() - bar.timestamp.timestamp()) * 1000.0)
            )
            self._publish_event("feature.update", {"symbol": symbol, "interval": bar.interval, "snapshot": dict(feature_snap.values)})
            sig = adapter.generate_signal(window_df, symbol, arrays=arrs)

        self._runtime_metrics.bar_to_signal.record_ms((time.perf_counter() - bar_started) * 1000.0)

        legs: List[Dict[str, Any]] = []
        if sig is not None:
            sig["price"] = bar.close
            sig["feature_set_version"] = self._feature_engine.feature_set_version
            legs = self._plan_orders(sig)

        if not legs:
            now = time.time()
            if now - self._last_eq_snapshot >= self._eq_interval:
                self._take_equity_snapshot()
            return

        self._record_signal_read_model(
            symbol=symbol,
            signal_type=sig["action"],
            strategy=sig.get("strategy", ""),
            params={"price": bar.close},
            timestamp=bar.timestamp,
        )
        self._journal.record_signal(
            symbol=symbol,
            signal_type=sig["action"],
            strategy=sig.get("strategy", ""),
            params={"price": bar.close, "feature_set_version": self._feature_engine.feature_set_version},
            timestamp=bar.timestamp,
        )
        self._publish_event("signal.intent", {"signal": dict(sig), "timestamp": bar.timestamp.isoformat()})

        for leg in legs:
            if not self._passes_backtest_risk_checks(leg):
                break
            prior_qty = float(self._broker.get_positions().get(symbol, 0.0))
            result = await self._submit_signal(leg, signal_ts=bar.timestamp)
            filled = self._filled_qty(result, leg["shares"])
            if filled > 0:
                pnl = await self._book_fill(
                    leg, result, filled, prior_qty,
                    strategy=sig.get("strategy", ""), timestamp=bar.timestamp,
                )
                logger.info(
                    "%s %s %s @ %.4f (%.6f shares, pnl=%.2f)",
                    leg["action"].upper(), symbol, sig.get("strategy", ""),
                    float(result.get("fill_price") or bar.close), filled, pnl,
                )
            else:
                logger.debug("Order rejected for %s: %s", symbol, result.get("message", ""))
            if leg.get("intent") == "close" and filled + 1e-9 < float(leg["shares"]):
                logger.warning(
                    "Close of %s incomplete (%.6f of %.6f, status=%s) — not opening the new side",
                    symbol, filled, float(leg["shares"]), result.get("status"),
                )
                break

        self._take_equity_snapshot()
        self._invalidate_state_cache()
        await self._run_update_callback()

    async def _on_tick(self, tick: TickEvent) -> None:
        """Process real-time price updates between bar closes.

        Checks stoploss/take-profit using the bar's running low/high
        (matching the kernel's intra-bar O→H→L→C check) and updates
        live prices for the dashboard.
        """
        if not self._running:
            return

        self._tick_count += 1
        symbol = tick.symbol
        self._live_prices[symbol] = tick.price
        self._runtime_metrics.feed_lag.record_ms(max(0.0, (time.time() - tick.timestamp.timestamp()) * 1000.0))

        cfg = self._get_config(symbol)
        if cfg is None:
            return

        positions = self._broker.get_positions()
        qty = positions.get(symbol, 0)
        if abs(qty) < 1e-12:
            return

        async with self._entry_lock:
            entry_data = self._entry_prices.get(symbol)
        if entry_data is None:
            return
        entry_price = entry_data[0] if isinstance(entry_data, tuple) else entry_data

        if self._sl_triggered.get(symbol):
            return

        sl_pct = cfg.stop_loss_pct
        tp_pct = cfg.take_profit_pct
        action = None
        trigger_price = tick.price
        reason = ""

        if qty > 0:
            if sl_pct and tick.running_low <= entry_price * (1.0 - sl_pct):
                action = "sell"
                trigger_price = entry_price * (1.0 - sl_pct)
                reason = "STOPLOSS"
            elif tp_pct and tick.running_high >= entry_price * (1.0 + tp_pct):
                action = "sell"
                trigger_price = entry_price * (1.0 + tp_pct)
                reason = "TAKE_PROFIT"
        elif qty < 0:
            if sl_pct and tick.running_high >= entry_price * (1.0 + sl_pct):
                action = "buy"
                trigger_price = entry_price * (1.0 + sl_pct)
                reason = "STOPLOSS"
            elif tp_pct and tick.running_low <= entry_price * (1.0 - tp_pct):
                action = "buy"
                trigger_price = entry_price * (1.0 - tp_pct)
                reason = "TAKE_PROFIT"

        if action is None:
            return

        self._sl_triggered[symbol] = True

        order_sig = {
            "action": action,
            "symbol": symbol,
            "shares": abs(qty),
            "price": trigger_price,
            "intent": "close",
            "reduce_only": True,
            "strategy": f"tick_{reason}",
            "feature_set_version": self._feature_engine.feature_set_version,
        }
        self._record_signal_read_model(
            symbol=symbol,
            signal_type=action,
            strategy=f"tick_{reason}",
            params={"price": trigger_price, "reason": reason},
            timestamp=tick.timestamp,
        )
        self._journal.record_signal(
            symbol=symbol,
            signal_type=action,
            strategy=f"tick_{reason}",
            params={"price": trigger_price, "reason": reason, "feature_set_version": self._feature_engine.feature_set_version},
            timestamp=tick.timestamp,
        )
        result = await self._submit_signal(order_sig, signal_ts=tick.timestamp)
        filled = self._filled_qty(result, abs(qty))
        self._sl_triggered.pop(symbol, None)
        if filled > 0:
            pnl = await self._book_fill(
                order_sig, result, filled, float(qty),
                strategy=f"tick_{reason}", timestamp=tick.timestamp,
            )
            logger.info(
                "[TICK %s] %s %s @ %.4f (%.4f shares, pnl=%.2f, entry=%.4f)",
                reason, action.upper(), symbol, float(result.get("fill_price") or trigger_price),
                filled, pnl, entry_price,
            )
            self._take_equity_snapshot()
            self._invalidate_state_cache()
            await self._run_update_callback()

    def _circuit_breaker(self) -> Optional[Any]:
        if isinstance(self._broker, RiskManagedBroker):
            return self._broker._cb
        return None

    def _record_pnl_to_broker(self, pnl: float) -> None:
        """Forward realized PnL to RiskManagedBroker's circuit breaker if available."""
        cb = self._circuit_breaker()
        if cb is not None:
            cb.record_pnl(pnl)

    def _schedule(self, coro: Any) -> None:
        """Run ``coro`` on the runner's loop from loop callbacks or other threads."""
        loop = self._loop
        if loop is None or loop.is_closed():
            coro.close()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            task = loop.create_task(coro)
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        elif loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, loop)
        else:
            coro.close()

    def _feed_is_halted(self, symbol: Optional[str] = None) -> bool:
        checker = getattr(self._feed, "is_halted", None)
        if callable(checker):
            try:
                return bool(checker(symbol) if symbol else checker())
            except TypeError:
                return bool(checker())
        health = self._safe_feed_health()
        if health.get("halted"):
            if not symbol:
                return True
            feeds = health.get("feeds") or {}
            for key, info in feeds.items():
                if not info.get("halted"):
                    continue
                if key == symbol or str(key).startswith(f"{symbol}:"):
                    return True
            return False
        return False

    def _on_feed_halt(self, key: str, reason: str) -> None:
        logger.critical("Market-data halt on %s: %s", key, reason)
        if self._alert_manager is not None:
            self._schedule(self._alert_manager.send(
                "CRITICAL",
                "MARKET DATA HALT",
                f"{key}: {reason}\nNew opens blocked; closes and stop-losses still allowed. "
                "Resume after the gap is filled or an operator confirms.",
            ))

    def _on_circuit_breaker_trip(self, reason: str) -> None:
        cb = self._circuit_breaker()
        flatten = bool(getattr(getattr(cb, "config", None), "flatten_on_trip", False))
        if self._alert_manager is not None:
            action = (
                "Flattening all positions."
                if flatten else
                "New exposure blocked; stop-losses and closes still allowed. Manual reset required."
            )
            self._schedule(self._alert_manager.send("CRITICAL", "CIRCUIT BREAKER TRIPPED", f"Reason: {reason}\n{action}"))
        if flatten and not (self._kill_switch_active or self._kill_switch_in_progress):
            self._schedule(self._activate_kill_switch(f"Circuit breaker: {reason}"))

    def _get_config(self, symbol: str) -> Optional[BacktestConfig]:
        """Per-symbol config with fallback to the global bt_config."""
        return self._symbol_configs.get(symbol, self._bt_config)

    def _exec_broker(self) -> Broker:
        """The broker that executes orders (unwraps RiskManagedBroker)."""
        return getattr(self._broker, "_broker", self._broker)

    def _position_fraction(self, symbol: str) -> float:
        """Fraction of equity committed as margin to one new position."""
        override = self._symbol_size_overrides.get(symbol)
        if override is not None:
            return float(override)
        if self._pos_size_pct is not None:
            return float(self._pos_size_pct)
        cfg = self._get_config(symbol)
        if cfg is None:
            return 0.05
        if cfg.auto_position_sizing:
            return float(cfg.default_position_fraction)
        from ..backtest.kernel_common import config_to_kernel_costs
        return float(config_to_kernel_costs(cfg)["pfrac"])

    def _calc_shares(self, sig: Dict[str, Any]) -> float:
        """Position sizing — uses BacktestConfig parameters for backtest/live parity.

        close -> the held quantity. open/reverse -> the size of the new
        position on the target side (a reversal closes the held quantity in
        a separate reduce-only order):
          shares = equity * position_fraction * leverage / price
        equity is the broker's account equity (wallet + unrealized PnL).
        """
        price = float(sig.get("price", 0))
        # NaN/Inf/negative guard — prevents NaN shares propagating to order submission
        if not np.isfinite(price) or price <= 0:
            logger.warning("_calc_shares: invalid price %.6f for %s — returning 0", price, sig.get("symbol", ""))
            return 0.0

        symbol = sig.get("symbol", "")
        intent = sig.get("intent", "open")
        positions = self._broker.get_positions()
        held_qty = float(positions.get(symbol, 0))

        if intent == "close":
            return abs(held_qty) if abs(held_qty) > 1e-12 else 0.0

        cfg = self._get_config(symbol)
        leverage = cfg.leverage if cfg else 1.0
        allow_frac = getattr(self._exec_broker(), "_allow_fractional", None)
        if allow_frac is None:
            allow_frac = bool(cfg.allow_fractional_shares) if cfg else False
        position_fraction = self._position_fraction(symbol)

        equity = float(self._broker.get_equity(self._get_prices()))
        if not np.isfinite(equity) or equity <= 0:
            logger.warning("_calc_shares: invalid equity %.2f — returning 0", equity)
            return 0.0

        new_open_notional = equity * position_fraction * leverage
        total = new_open_notional / price
        if not np.isfinite(total):
            logger.warning("_calc_shares: NaN shares computed for %s — returning 0", sig.get("symbol", ""))
            return 0.0

        if not allow_frac:
            shares = int(total)
            # Don't force minimum 1 share — for a $60K BTC, 1 share could be 6% of $1M
            # which far exceeds the intended position_size_pct
            if shares <= 0:
                return 0.0
            return float(shares)
        return max(1e-8, total)

    def _get_prices(self) -> Dict[str, float]:
        """Merge live tick prices with feed bar prices (tick takes priority)."""
        prices = self._feed.get_latest_prices()
        prices.update(self._live_prices)
        return prices

    def _take_equity_snapshot(self) -> None:
        prices = self._get_prices()
        positions = self._broker.get_positions()
        for sym, shares in positions.items():
            px = prices.get(sym, 0.0)
            if abs(float(shares)) > 1e-12 and (px <= 0 or not np.isfinite(px)):
                logger.warning("Equity snapshot: no price for %s (qty=%.4f) — using last mark", sym, shares)
        cash = self._broker.get_cash()
        equity = float(self._broker.get_equity(prices))
        self._record_equity_read_model(equity=equity, cash=cash, positions=positions)
        self._journal.record_equity(equity=equity, cash=cash, positions=positions)
        export_state = getattr(self._exec_broker(), "export_state", None)
        if callable(export_state):
            try:
                self._journal.save_state("broker", export_state())
            except Exception:
                logger.warning("Failed to persist broker state", exc_info=True)
        self._publish_event("journal.equity_snapshot", {"equity": equity, "cash": cash, "positions": positions})
        self._last_eq_snapshot = time.time()
        self._runtime_metrics.set_queue_depth(int(self._journal.get_write_metrics().get("pending_rows", 0)))

    def _sync_strategy_positions_to_broker(self) -> None:
        """Align adapter runtime states to the recovered broker book."""
        positions = self._broker.get_positions()
        for symbol, adapter in self._strategies.items():
            qty = float(positions.get(symbol, 0.0))
            direction = 1 if qty > 0 else (-1 if qty < 0 else 0)
            if isinstance(adapter, MultiTFAdapter):
                adapter.set_fused_position(direction)
            else:
                adapter.set_position(direction)

    def restore_from_journal(self) -> Dict[str, Any]:
        """Restore broker/account state from the persistent journal."""
        fallback_initial = 100_000.0
        inner = getattr(self._broker, "_broker", None)
        if inner is not None:
            fallback_initial = float(getattr(inner, "_initial_cash_stored", fallback_initial) or fallback_initial)
        else:
            fallback_initial = float(getattr(self._broker, "_initial_cash_stored", fallback_initial) or fallback_initial)

        restore_target = inner if inner is not None else self._broker
        leverage = float(getattr(restore_target, "leverage", 1.0) or 1.0)
        restored = self._journal.get_latest_account_state(fallback_initial_cash=fallback_initial, leverage=leverage)
        if not restored.get("has_recovery_data"):
            return restored

        restore_fn = getattr(restore_target, "restore_state", None)
        broker_state = restored.get("broker_state")
        if callable(restore_fn) and broker_state:
            restore_fn(
                wallet=float(broker_state["wallet"]),
                positions=broker_state.get("positions", {}),
                entry_prices=broker_state.get("entry_prices", {}),
                marks=broker_state.get("marks", {}),
                initial_cash=float(broker_state.get("initial_cash", restored.get("initial_cash", fallback_initial))),
            )
            restored["positions"] = dict(broker_state.get("positions", {}))
            restored["entry_prices"] = dict(broker_state.get("entry_prices", {}))
            restored["cash"] = float(restore_target.get_cash())
        elif callable(restore_fn):
            kwargs: Dict[str, Any] = {}
            if restored.get("wallet") is not None:
                kwargs["wallet"] = float(restored["wallet"])
            restore_fn(
                cash=float(restored.get("cash", fallback_initial)),
                positions=restored.get("positions", {}),
                entry_prices=restored.get("entry_prices", {}),
                initial_cash=float(restored.get("initial_cash", fallback_initial)),
                **kwargs,
            )

        self._entry_prices = {
            sym: (float(price), float(restored["positions"][sym]))
            for sym, price in restored.get("entry_prices", {}).items()
            if sym in restored.get("positions", {})
        }
        self._initial_cash = float(restored.get("initial_cash", self._initial_cash))
        self._sync_strategy_positions_to_broker()
        self._invalidate_state_cache()
        logger.info(
            "Recovered account state: cash=%.2f positions=%d snapshot=%s",
            float(restored.get("cash", 0.0)),
            len(restored.get("positions", {})),
            restored.get("snapshot_timestamp", "") or "n/a",
        )
        return restored

    def _shutdown(self) -> None:
        """SIGINT/SIGTERM handler: schedule the graceful shutdown and return.

        Signal handlers run on the event loop thread, so this must never
        block on work that needs the loop (flattening does).
        """
        logger.info("Shutdown signal received — closing all positions before exit")
        self._running = False
        loop = self._loop
        if loop is None or loop.is_closed() or not loop.is_running():
            self._close_journals()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._start_shutdown_task()
        else:
            loop.call_soon_threadsafe(self._start_shutdown_task)

    def _start_shutdown_task(self) -> None:
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.get_running_loop().create_task(self._graceful_shutdown())
        else:
            logger.info("Shutdown already in progress")

    async def _graceful_shutdown(self) -> None:
        """Flatten positions (booked to the journal), then close journals and stop feeds."""
        try:
            positions = self._broker.get_positions()
            open_pos = {s: q for s, q in positions.items() if abs(float(q)) > 1e-10}
            if open_pos:
                logger.warning("Shutdown: closing %d open position(s): %s", len(open_pos), list(open_pos.keys()))
                res = await asyncio.wait_for(self._activate_kill_switch("graceful_shutdown"), timeout=30.0)
                if res.get("status") == "triggered":
                    logger.info("Shutdown: closed %d position(s)", res.get("closed_positions", 0))
                else:
                    logger.critical("Shutdown: flatten incomplete — POSITIONS MAY BE OPEN: %s", res.get("message", res))
            else:
                logger.info("Shutdown: no open positions")
        except asyncio.TimeoutError:
            logger.critical("Shutdown: position flattening TIMED OUT after 30s — POSITIONS MAY BE OPEN")
        except Exception as e:
            logger.critical("Shutdown: error closing positions: %s", e)
        finally:
            if self._event_bus is not None:
                try:
                    await self._event_bus.stop()
                except Exception as e:
                    logger.error("Shutdown: event bus stop failed: %s", e)
            self._close_journals()
            await self._feed.stop_all()

    def _close_journals(self) -> None:
        try:
            self._journal.close()
        except Exception:
            pass
        try:
            if self._audit is not None:
                self._audit.close()
        except Exception:
            pass

    def _invalidate_state_cache(self) -> None:
        self._state_cache = None
        self._state_cache_ts = 0.0

    async def _run_update_callback(self) -> None:
        if not self._on_update:
            return
        try:
            loop = asyncio.get_running_loop()
            result = self._on_update()
            if asyncio.iscoroutine(result):
                await result
            elif callable(result):
                await loop.run_in_executor(None, result)
        except Exception as e:
            logger.debug("Update callback error: %s", e)

    async def _wait_for_inflight_orders(self, timeout: float) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while self._inflight_orders > 0 and loop.time() < deadline:
            await asyncio.sleep(0.02)
        return self._inflight_orders <= 0

    async def _book_kill_switch_fills(self, closed: List[Dict[str, Any]], strategy: str = "kill_switch") -> None:
        for item in closed:
            result = item.get("result", {}) or {}
            filled = self._filled_qty(result, float(item.get("requested_shares", 0.0) or 0.0))
            if filled <= 0:
                continue
            order = {"symbol": str(item.get("symbol", "")), "action": str(item.get("side", "")),
                     "price": result.get("fill_price")}
            await self._book_fill(order, result, filled, float(item.get("position_before", 0.0) or 0.0),
                                  strategy=strategy, timestamp=None)
            self._sl_triggered.pop(order["symbol"], None)

    async def _activate_kill_switch(self, reason: str) -> Dict[str, Any]:
        """Halt trading and flatten every position.

        New orders are rejected immediately; orders already in flight are
        given up to 10 s to finish so their fills are flattened too. Can be
        re-run while positions remain open (a failed or partial flatten).
        """
        if self._kill_switch_in_progress:
            return {"status": "busy", "message": "kill switch already running"}
        open_positions = {
            sym: qty for sym, qty in self._broker.get_positions().items()
            if abs(float(qty)) > 1e-10
        }
        if self._kill_switch_active and not open_positions and not self._kill_switch_unflattened:
            return {"status": "already_triggered", "message": self._kill_switch_reason}

        retry = self._kill_switch_active
        self._kill_switch_in_progress = True
        self._running = False
        self._kill_switch_active = True
        if not retry:
            self._kill_switch_reason = reason
            self._kill_switch_triggered_at = datetime.now(timezone.utc).isoformat()
        self._invalidate_state_cache()

        try:
            if not await self._wait_for_inflight_orders(10.0):
                logger.critical("Kill switch: %d order(s) still in flight after 10s — flattening anyway",
                                self._inflight_orders)
            ks = KillSwitch(self._broker, alert_manager=self._alert_manager, price_provider=self._get_prices)
            error: Optional[Exception] = None
            try:
                closed = await ks.flatten_all(reason)
            except RuntimeError as e:
                error = e
                closed = list(getattr(e, "closed", []))
            await self._book_kill_switch_fills(closed)
            self._kill_switch_unflattened = ks.unflattened_positions

            cb = self._circuit_breaker()
            if cb is not None:
                cb.trip(f"Manual kill switch: {reason}")

            self._take_equity_snapshot()
            self._invalidate_state_cache()
            await self._run_update_callback()
            if error is not None:
                self._kill_switch_reason = f"{reason} (incomplete: {error})"
                self._invalidate_state_cache()
                return {
                    "status": "error",
                    "message": str(error),
                    "unflattened": dict(self._kill_switch_unflattened),
                }
            logger.critical("KILL SWITCH ACTIVATED: %s", reason)
            return {
                "status": "triggered",
                "message": reason,
                "closed_positions": len({c["symbol"] for c in closed}),
            }
        except Exception as e:
            logger.exception("Kill switch activation failed: %s", e)
            self._kill_switch_reason = f"{reason} (error: {e})"
            self._invalidate_state_cache()
            return {"status": "error", "message": str(e)}
        finally:
            self._kill_switch_in_progress = False

    def activate_kill_switch(self, reason: str = "Manual dashboard activation") -> Dict[str, Any]:
        """Thread-safe kill switch entrypoint for the dashboard/UI layer.

        Uses a short poll loop so the calling thread (Dash callback) is not
        blocked for up to 15 s — it checks every 0.25 s and returns as soon
        as the coroutine finishes.
        """
        if self._loop is not None and self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._activate_kill_switch(reason), self._loop)
            try:
                return fut.result(timeout=15)
            except TimeoutError:
                return {"status": "timeout", "message": "kill switch timed out after 15s"}
        return asyncio.run(self._activate_kill_switch(reason))

    async def stop(self) -> None:
        self._running = False
        await self._feed.stop_all()
        if self._event_bus is not None:
            await self._event_bus.stop()
        self._journal.close()
        if self._audit is not None:
            self._audit.close()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def bar_count(self) -> int:
        return self._bar_count

    def get_equity_curve(self, limit: int = 1000) -> pd.DataFrame:
        rows = list(self._equity_points)[-limit:]
        if not rows:
            return pd.DataFrame(columns=["timestamp", "equity", "cash", "positions"])
        df = pd.DataFrame(rows)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def get_recent_trades(self, limit: int = 100) -> pd.DataFrame:
        rows = list(self._recent_trades)[-limit:]
        if not rows:
            return pd.DataFrame(columns=["timestamp", "symbol", "side", "shares", "price", "commission", "pnl", "strategy"])
        df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)
        if "metadata" in df.columns:
            df = df.drop(columns=["metadata"])
        return df

    def get_daily_pnl(self, days: int = 30) -> pd.DataFrame:
        rows = sorted(self._daily_pnl.values(), key=lambda x: x["date"], reverse=True)[:days]
        return pd.DataFrame(rows)

    def _compute_trade_stats(self) -> Dict[str, Any]:
        pnls: List[float] = []
        commissions: List[float] = []
        for row in self._recent_trades:
            metadata = row.get("metadata", {}) if isinstance(row, dict) else {}
            realized = metadata.get("realized", abs(float(row.get("pnl", 0.0) or 0.0)) > 1e-12)
            if realized:
                pnls.append(float(row.get("pnl", 0.0) or 0.0))
                commissions.append(float(row.get("commission", 0.0) or 0.0))
        if not pnls:
            return {
                "total_trades": 0, "winning_trades": 0, "losing_trades": 0,
                "breakeven_trades": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                "largest_win": 0.0, "largest_loss": 0.0, "profit_factor": 0.0,
                "profit_factor_unbounded": False, "profit_factor_capped": False,
                "total_pnl": 0.0, "total_commission": 0.0, "expectancy": 0.0,
                "win_streak": 0, "loss_streak": 0,
            }
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        breakeven = [p for p in pnls if abs(p) <= 1e-12]
        total_win = sum(wins) if wins else 0.0
        total_loss = abs(sum(losses)) if losses else 0.0
        pf_unbounded = total_loss <= 1e-12 and total_win > 0
        if total_loss > 1e-12:
            pf_raw = total_win / total_loss
            profit_factor = min(pf_raw, 99.99)
            pf_capped = pf_raw > 99.99
        else:
            profit_factor = 99.99 if total_win > 0 else 0.0
            pf_capped = pf_unbounded
        max_w_streak = max_l_streak = cur_w = cur_l = 0
        for p in pnls:
            if p > 0:
                cur_w += 1
                cur_l = 0
                max_w_streak = max(max_w_streak, cur_w)
            elif p < 0:
                cur_l += 1
                cur_w = 0
                max_l_streak = max(max_l_streak, cur_l)
            else:
                cur_w = cur_l = 0
        return {
            "total_trades": len(pnls),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "breakeven_trades": len(breakeven),
            "win_rate": len(wins) / (len(wins) + len(losses)) * 100 if (len(wins) + len(losses)) else 0.0,
            "avg_win": total_win / len(wins) if wins else 0.0,
            "avg_loss": -(total_loss / len(losses)) if losses else 0.0,
            "largest_win": max(wins) if wins else 0.0,
            "largest_loss": min(losses) if losses else 0.0,
            "profit_factor": profit_factor,
            "profit_factor_unbounded": pf_unbounded,
            "profit_factor_capped": pf_capped,
            "total_pnl": float(sum(pnls)),
            "total_commission": float(sum(commissions)),
            "expectancy": float(sum(pnls) / len(pnls)),
            "win_streak": max_w_streak,
            "loss_streak": max_l_streak,
        }

    def _compute_strategy_trade_stats(self) -> List[Dict[str, Any]]:
        if not self._recent_trades:
            return []
        rows = []
        df = pd.DataFrame(list(self._recent_trades))
        if df.empty:
            return rows
        if "metadata" in df.columns:
            df["metadata"] = df["metadata"].apply(lambda x: x if isinstance(x, dict) else {})
            df["realized"] = df["metadata"].apply(lambda x: bool(x.get("realized", False)))
            df = df[df["realized"]]
        if df.empty:
            return rows
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        for (symbol, strategy), grp in df.groupby(["symbol", "strategy"], dropna=False):
            pnl_series = grp["pnl"].astype(float)
            wins = pnl_series[pnl_series > 0]
            losses = pnl_series[pnl_series < 0]
            total_win = float(wins.sum()) if not wins.empty else 0.0
            total_loss = abs(float(losses.sum())) if not losses.empty else 0.0
            pf = 99.99 if total_loss <= 1e-12 and total_win > 0 else (total_win / total_loss if total_loss > 1e-12 else 0.0)
            cum = pnl_series.cumsum()
            peak = cum.cummax()
            dd = float((peak - cum).max()) if not cum.empty else 0.0
            std = float(pnl_series.std(ddof=1)) if len(pnl_series) > 1 else 0.0
            expectancy = float(pnl_series.mean()) if len(pnl_series) else 0.0
            sharpe_proxy = expectancy / std if std > 1e-12 else 0.0
            rows.append({
                "symbol": symbol,
                "strategy": strategy,
                "trades": int(len(grp)),
                "win_rate": float((pnl_series > 0).mean() * 100.0) if len(pnl_series) else 0.0,
                "profit_factor": float(min(pf, 99.99)),
                "total_pnl": float(pnl_series.sum()),
                "expectancy": expectancy,
                "sharpe_proxy": sharpe_proxy,
                "max_dd_abs": dd,
                "last_timestamp": grp["timestamp"].max().isoformat() if grp["timestamp"].notna().any() else "",
            })
        return rows

    def get_health(self) -> Dict[str, Any]:
        feed_health = self._safe_feed_health()
        broker_summary = self._broker.get_account_summary()
        positions = self._broker.get_positions()
        metrics_health = self._runtime_metrics.health()
        feed_halted = bool(feed_health.get("halted")) or any(
            bool(info.get("halted")) for info in (feed_health.get("feeds") or {}).values()
        )
        reconciler_halted = bool(self._reconciler is not None and self._reconciler.is_halted)
        feed_healthy = bool(feed_health.get("feed_healthy", False)) and not feed_halted
        return {
            "feed_healthy": feed_healthy,
            "halted": feed_halted or reconciler_halted,
            "feed_halted": feed_halted,
            "reconciler_halted": reconciler_halted,
            "broker_connected": True,
            "open_positions": len([qty for qty in positions.values() if abs(float(qty)) > 1e-12]),
            "margin_ratio": float(getattr(self._broker, "get_margin_ratio", lambda: 1.0)()),
            "kill_switch_active": self._kill_switch_active,
            "queue_depth": int(self._journal.get_write_metrics().get("pending_rows", 0)),
            "feed": feed_health.get("feeds", {}),
            "runtime_slo": metrics_health,
            "broker": broker_summary,
        }

    def get_metrics(self) -> Dict[str, Any]:
        broker_summary = self._broker.get_account_summary()
        feed_health = self._safe_feed_health()
        feed_metrics = self._safe_feed_metrics().get("feed", {})
        feed_halted = bool(feed_health.get("halted")) or any(
            bool(info.get("halted")) for info in feed_metrics.values()
        ) or any(
            bool(info.get("halted")) for info in (feed_health.get("feeds") or {}).values()
        )
        reconciler_halted = bool(self._reconciler is not None and self._reconciler.is_halted)
        return {
            **self._runtime_metrics.summary(),
            "journal": self._journal.get_write_metrics(),
            "halted": feed_halted or reconciler_halted,
            "feed_halted": feed_halted,
            "reconciler_halted": reconciler_halted,
            "feed": feed_metrics,
            "event_bus": self._event_bus.summary() if self._event_bus is not None else {},
            "feature_set_version": self._feature_engine.feature_set_version,
            "feature_snapshots": self._feature_snapshots,
            "broker_latency": broker_summary.get("latency", {}),
        }

    def get_state(self) -> Dict[str, Any]:
        now = time.time()
        if self._state_cache is not None and (now - self._state_cache_ts) < self._STATE_CACHE_TTL:
            return self._state_cache

        try:
            state = self._build_state()
        except Exception as e:
            logger.debug("get_state error: %s", e)
            if self._state_cache is not None:
                return self._state_cache
            state = self._build_state_minimal()

        self._state_cache = state
        self._state_cache_ts = now
        return state

    def _build_multi_tf_info(self) -> Dict[str, Any]:
        """Collect per-symbol multi-TF position states and strategy names."""
        tf_info: Dict[str, Any] = {}
        fusion_mode = ""
        for sym, adapter in self._strategies.items():
            if isinstance(adapter, MultiTFAdapter):
                tf_info[sym] = {
                    "positions": adapter.tf_positions,
                    "strategies": adapter.tf_strategies,
                    "intervals": adapter.intervals,
                    "fused_position": adapter.fused_position,
                }
                fusion_mode = adapter.mode
        return {"tf_positions": tf_info, "fusion_mode": fusion_mode}

    def _safe_feed_health(self) -> Dict[str, Any]:
        getter = getattr(self._feed, "get_health", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                logger.debug("feed health provider failed", exc_info=True)
        return {"feed_healthy": True, "halted": False, "feeds": {}}

    def _safe_feed_metrics(self) -> Dict[str, Any]:
        getter = getattr(self._feed, "get_metrics", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                logger.debug("feed metrics provider failed", exc_info=True)
        return {"feed": {}}

    def _build_strategy_performance(
        self,
        initial_cash: float,
        total_return_pct: float,
        max_dd_pct: float,
        trade_stats: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Build strategy-centric rows for leaderboard/scorecard/compare panels."""
        rows: List[Dict[str, Any]] = []

        # Baseline strategy rows from active adapters (always available).
        for sym, adapter in self._strategies.items():
            if isinstance(adapter, MultiTFAdapter):
                rows.append({
                    "strategy": f"Fusion[{adapter.mode}]",
                    "symbol": sym,
                    "kind": "fusion",
                    "return_pct": float(total_return_pct),
                    "max_drawdown_pct": float(max_dd_pct),
                    "win_rate": float(trade_stats.get("win_rate", 0.0)),
                    "profit_factor": float(trade_stats.get("profit_factor", 0.0)),
                    "trades": int(trade_stats.get("total_trades", 0)),
                    "sharpe": 0.0,
                    "calmar": float(total_return_pct / max(max_dd_pct, 1e-9)) if max_dd_pct > 0 else 0.0,
                    "stability": 0.0,
                    "score": 0.0,
                    "last_signal": "",
                    "direction": "MIXED",
                })
                for iv in adapter.intervals:
                    pos = int(adapter.tf_positions.get(iv, 0))
                    rows.append({
                        "strategy": f"{iv}:{adapter.tf_strategies.get(iv, 'Unknown')}",
                        "symbol": sym,
                        "kind": "component",
                        "return_pct": 0.0,
                        "max_drawdown_pct": 0.0,
                        "win_rate": 0.0,
                        "profit_factor": 0.0,
                        "trades": 0,
                        "sharpe": 0.0,
                        "calmar": 0.0,
                        "stability": 0.0,
                        "score": 0.0,
                        "last_signal": "",
                        "direction": "LONG" if pos > 0 else ("SHORT" if pos < 0 else "FLAT"),
                    })
            else:
                pos = int(adapter.get_position())
                rows.append({
                    "strategy": adapter.name,
                    "symbol": sym,
                    "kind": "single",
                    "return_pct": float(total_return_pct),
                    "max_drawdown_pct": float(max_dd_pct),
                    "win_rate": float(trade_stats.get("win_rate", 0.0)),
                    "profit_factor": float(trade_stats.get("profit_factor", 0.0)),
                    "trades": int(trade_stats.get("total_trades", 0)),
                    "sharpe": 0.0,
                    "calmar": float(total_return_pct / max(max_dd_pct, 1e-9)) if max_dd_pct > 0 else 0.0,
                    "stability": 0.0,
                    "score": 0.0,
                    "last_signal": "",
                    "direction": "LONG" if pos > 0 else ("SHORT" if pos < 0 else "FLAT"),
                })

        # Enrich with realized strategy stats from the in-memory read model.
        strategy_stats = self._compute_strategy_trade_stats()
        by_symbol_name: Dict[tuple, Dict[str, Any]] = {}
        for r in rows:
            by_symbol_name[(r["symbol"], r["strategy"])] = r

        for st in strategy_stats:
            symbol = st.get("symbol", "")
            raw_name = st.get("strategy", "")
            # Map runtime strategy labels to UI rows:
            # - MultiTF[...] -> Fusion[mode]
            # - otherwise use raw strategy label.
            mapped = raw_name
            if raw_name.startswith("MultiTF["):
                end = raw_name.find("]")
                mode = raw_name[8:end] if end > 8 else "fusion"
                mapped = f"Fusion[{mode}]"
            key = (symbol, mapped)
            if key not in by_symbol_name:
                by_symbol_name[key] = {
                    "strategy": mapped,
                    "symbol": symbol,
                    "kind": "realized",
                    "direction": "FLAT",
                }

            row = by_symbol_name[key]
            pnl = float(st.get("total_pnl", 0.0))
            ret_pct = (pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0
            dd_abs = float(st.get("max_dd_abs", 0.0))
            dd_pct = (dd_abs / initial_cash * 100.0) if initial_cash > 0 else 0.0
            sharpe = float(st.get("sharpe_proxy", 0.0))
            calmar = float(ret_pct / max(dd_pct, 1e-9)) if dd_pct > 0 else 0.0
            win_rate = float(st.get("win_rate", 0.0))
            pf = float(st.get("profit_factor", 0.0))
            trades = int(st.get("trades", 0))

            # A bounded composite score for quick ranking.
            score = (
                40.0 * np.tanh(sharpe / 3.0)
                + 25.0 * np.tanh(ret_pct / 30.0)
                + 20.0 * np.tanh((win_rate - 50.0) / 20.0)
                + 15.0 * np.tanh((pf - 1.0) / 1.2)
            )
            stability = max(0.0, 100.0 - dd_pct * 4.0)

            row.update({
                "return_pct": ret_pct,
                "max_drawdown_pct": dd_pct,
                "win_rate": win_rate,
                "profit_factor": pf,
                "trades": trades,
                "sharpe": sharpe,
                "calmar": calmar,
                "stability": stability,
                "score": float(score),
                "last_signal": st.get("last_timestamp", ""),
            })

        return list(by_symbol_name.values())

    def _build_state_minimal(self) -> Dict[str, Any]:
        """Fallback state with no DB queries."""
        prices = self._get_prices()
        positions = self._broker.get_positions()
        cash = self._broker.get_cash()
        equity = float(self._broker.get_equity(prices))
        state = {
            "running": self._running, "bar_count": self._bar_count,
            "tick_count": self._tick_count, "cash": cash, "equity": equity,
            "initial_cash": self._initial_cash, "total_return_pct": ((equity - self._initial_cash) / self._initial_cash * 100.0) if self._initial_cash else 0.0,
            "max_drawdown_pct": 0.0, "positions": positions,
            "position_details": [], "prices": prices,
            "symbols": self._feed.symbols, "trade_stats": {},
            "sl_tp_levels": {},
            "leverage": self._bt_config.leverage if self._bt_config else 1.0,
            "stop_loss_pct": self._bt_config.stop_loss_pct if self._bt_config else None,
            "take_profit_pct": self._bt_config.take_profit_pct if self._bt_config else None,
            "strategy_name": next(iter(self._strategies.values())).name if self._strategies else "",
            "strategy_performance": [],
            "kill_switch_active": self._kill_switch_active,
            "kill_switch_reason": self._kill_switch_reason,
            "kill_switch_triggered_at": self._kill_switch_triggered_at,
            "kill_switch_unflattened": dict(self._kill_switch_unflattened),
            "runtime_metrics": self.get_metrics(),
            "feed_health": self._safe_feed_health(),
            "feature_set_version": self._feature_engine.feature_set_version,
        }
        state.update(self._build_multi_tf_info())
        return state

    def _build_state(self) -> Dict[str, Any]:
        prices = self._get_prices()
        positions = self._broker.get_positions()
        cash = self._broker.get_cash()
        equity = float(self._broker.get_equity(prices))

        initial_cash = getattr(self._broker, "_initial_cash_stored", None)
        if initial_cash is None:
            inner = getattr(self._broker, "_broker", None)
            if inner is not None:
                initial_cash = getattr(inner, "_initial_cash_stored", None)
        initial_cash = float(initial_cash or self._initial_cash or 100_000.0)

        total_return_pct = ((equity - initial_cash) / initial_cash) * 100 if initial_cash else 0.0

        eq_curve = self.get_equity_curve(limit=500)
        max_dd_pct = 0.0
        if not eq_curve.empty and "equity" in eq_curve.columns:
            eq_vals = eq_curve["equity"].values
            peak = eq_vals[0]
            for v in eq_vals:
                if v > peak:
                    peak = v
                dd = (peak - v) / peak * 100 if peak > 0 else 0
                if dd > max_dd_pct:
                    max_dd_pct = dd

        position_details: List[Dict[str, Any]] = []
        for sym, qty in sorted(positions.items()):
            px = prices.get(sym, 0.0)
            mkt_val = qty * px
            entry_data = self._entry_prices.get(sym)
            entry_px = entry_data[0] if isinstance(entry_data, tuple) else (entry_data or 0.0)
            if qty > 0:
                unrealized = (px - entry_px) * qty
            elif qty < 0:
                unrealized = (entry_px - px) * abs(qty)
            else:
                unrealized = 0.0
            pnl_pct = ((px / entry_px - 1) * 100) if entry_px and px and qty > 0 else (
                ((entry_px / px - 1) * 100) if entry_px and px and qty < 0 else 0.0
            )
            weight = (mkt_val / equity * 100) if equity else 0.0
            position_details.append({
                "symbol": sym, "qty": qty, "entry_price": entry_px,
                "current_price": px, "market_value": mkt_val,
                "unrealized_pnl": unrealized, "pnl_pct": pnl_pct,
                "weight": weight, "side": "LONG" if qty > 0 else "SHORT",
            })

        trade_stats = self._compute_trade_stats()

        sl_pct = self._bt_config.stop_loss_pct if self._bt_config else None
        tp_pct = self._bt_config.take_profit_pct if self._bt_config else None
        sl_tp_levels: Dict[str, Dict[str, Optional[float]]] = {}
        for sym, qty in positions.items():
            entry_data = self._entry_prices.get(sym)
            if entry_data is None or abs(qty) < 1e-12:
                continue
            entry_px = entry_data[0] if isinstance(entry_data, tuple) else entry_data
            levels: Dict[str, Optional[float]] = {"entry": entry_px, "sl": None, "tp": None}
            if qty > 0:
                if sl_pct:
                    levels["sl"] = entry_px * (1.0 - sl_pct)
                if tp_pct:
                    levels["tp"] = entry_px * (1.0 + tp_pct)
            elif qty < 0:
                if sl_pct:
                    levels["sl"] = entry_px * (1.0 + sl_pct)
                if tp_pct:
                    levels["tp"] = entry_px * (1.0 - tp_pct)
            sl_tp_levels[sym] = levels

        state = {
            "running": self._running,
            "bar_count": self._bar_count,
            "tick_count": self._tick_count,
            "cash": cash,
            "equity": equity,
            "initial_cash": initial_cash,
            "total_return_pct": total_return_pct,
            "max_drawdown_pct": max_dd_pct,
            "positions": positions,
            "position_details": position_details,
            "prices": prices,
            "symbols": self._feed.symbols,
            "trade_stats": trade_stats,
            "sl_tp_levels": sl_tp_levels,
            "leverage": self._bt_config.leverage if self._bt_config else 1.0,
            "stop_loss_pct": self._bt_config.stop_loss_pct if self._bt_config else None,
            "take_profit_pct": self._bt_config.take_profit_pct if self._bt_config else None,
            "strategy_name": next(iter(self._strategies.values())).name if self._strategies else "",
            "kill_switch_active": self._kill_switch_active,
            "kill_switch_reason": self._kill_switch_reason,
            "kill_switch_triggered_at": self._kill_switch_triggered_at,
            "kill_switch_unflattened": dict(self._kill_switch_unflattened),
            "runtime_metrics": self.get_metrics(),
            "feed_health": self._safe_feed_health(),
            "feature_set_version": self._feature_engine.feature_set_version,
        }
        state.update(self._build_multi_tf_info())
        state["strategy_performance"] = self._build_strategy_performance(
            initial_cash=initial_cash,
            total_return_pct=total_return_pct,
            max_dd_pct=max_dd_pct,
            trade_stats=trade_stats,
        )
        return state

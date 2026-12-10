"""
Live risk gateway with circuit breaker — pre-trade validation and kill switch.

Components:
  - RiskConfig: static risk limits (per-order, per-position)
  - CircuitBreaker: dynamic kill switch triggered by cumulative loss or
    error rate thresholds. Once tripped, every order that would open or
    increase exposure is rejected until manual reset; orders that only
    reduce a position (stop-losses, closes) still go through. This prevents
    runaway losses from bugs, bad data feeds, or flash crash scenarios.
  - RiskGate: signal-level pre-trade validation
  - RiskManagedBroker: wraps any Broker with risk checks + latency tracking

Why a circuit breaker:
  In live trading, a strategy bug or data feed corruption can generate
  hundreds of erroneous orders in seconds. Without a kill switch, losses
  compound faster than any human can react. The circuit breaker provides
  an automatic safety net with configurable thresholds.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from ..broker.base import Broker
from ..broker.rate_limiter import RateLimiter
from ..risk.checks import PreTradeRiskManager, RiskCheckResult
from .latency import LatencyTracker

import math as _math

logger = logging.getLogger(__name__)


def _is_finite(x: float) -> bool:
    """Check if a float is finite (not NaN, not Inf)."""
    try:
        return _math.isfinite(x)
    except (TypeError, ValueError):
        return False


def split_order(signal: Dict[str, Any], positions: Dict[str, Union[int, float]]) -> tuple:
    """Return ``(closing_qty, opening_qty)`` of an order against the held position."""
    action = str(signal.get("action") or "").lower()
    try:
        shares = abs(float(signal.get("shares") or 0))
        pos = float(positions.get(str(signal.get("symbol") or ""), 0) or 0)
    except (TypeError, ValueError):
        return 0.0, 0.0
    side = 1 if action == "buy" else (-1 if action == "sell" else 0)
    closing = min(shares, abs(pos)) if side and pos * side < 0 else 0.0
    return closing, max(0.0, shares - closing)


def is_risk_reducing(signal: Dict[str, Any], positions: Dict[str, Union[int, float]]) -> bool:
    """True when the order only reduces (or closes) an existing position."""
    closing, opening = split_order(signal, positions)
    return closing > 0 and (opening <= 1e-12 or bool(signal.get("reduce_only")))


@dataclass(frozen=True)
class RiskConfig:
    """Static risk limits for pre-trade validation."""

    max_order_notional: float = 1_000_000.0
    max_order_shares: float = 1_000_000.0
    max_position_shares: float = 5_000_000.0
    allow_short: bool = False
    max_daily_loss_pct: float = 0.05
    max_consecutive_errors: int = 5
    cooldown_seconds: float = 60.0
    # Flatten all positions (TradingRunner kill switch) when the breaker trips.
    flatten_on_trip: bool = False


class CircuitBreaker:
    """Dynamic kill switch for live trading safety.

    Tracks cumulative P&L and error counts. Trips when either:
      1. Daily loss exceeds max_daily_loss_pct of initial capital
      2. Consecutive order errors exceed max_consecutive_errors

    Once tripped, orders that open or increase exposure are rejected until
    reset() is called; risk-reducing orders are still accepted by
    RiskManagedBroker. This is a deliberate manual-reset design — automatic
    reset would defeat the purpose of human oversight during anomalous
    conditions. Listeners added with add_trip_listener() run on each trip.
    """

    def __init__(self, config: RiskConfig, initial_capital: float = 1_000_000.0) -> None:
        self._config = config
        self._initial_capital = initial_capital
        self._tripped = False
        self._trip_reason: str = ""
        self._daily_pnl: float = 0.0
        self._consecutive_errors: int = 0
        self._trip_time: float = 0.0
        self._order_count: int = 0
        self._reject_count: int = 0
        self._last_reset_date: str = ""
        self._trip_listeners: List[Callable[[str], Any]] = []

    @property
    def config(self) -> RiskConfig:
        return self._config

    @property
    def is_tripped(self) -> bool:
        return self._tripped

    @property
    def trip_reason(self) -> str:
        return self._trip_reason

    def check(self) -> Optional[str]:
        """Check if circuit breaker should block trading. Returns reason or None."""
        if self._tripped:
            return f"CIRCUIT_BREAKER_TRIPPED: {self._trip_reason}"
        return None

    def record_pnl(self, pnl: float) -> None:
        """Record a P&L change and check loss threshold.

        Auto-resets daily PnL on UTC day boundary to prevent stale
        accumulation from missed reset_daily() calls.
        """
        import datetime
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        if today != self._last_reset_date:
            self._daily_pnl = 0.0
            self._last_reset_date = today

        self._daily_pnl += pnl
        max_loss = self._initial_capital * self._config.max_daily_loss_pct
        if self._daily_pnl < -max_loss:
            self._trip(
                f"Daily loss ${abs(self._daily_pnl):,.2f} exceeds "
                f"limit ${max_loss:,.2f} ({self._config.max_daily_loss_pct:.1%})"
            )

    def record_error(self) -> None:
        """Record an order error and check consecutive error threshold."""
        self._consecutive_errors += 1
        if self._consecutive_errors >= self._config.max_consecutive_errors:
            self._trip(
                f"{self._consecutive_errors} consecutive errors — "
                "possible data feed or connectivity issue"
            )

    def record_success(self) -> None:
        """Reset consecutive error counter on successful order."""
        self._consecutive_errors = 0
        self._order_count += 1

    def add_trip_listener(self, listener: Callable[[str], Any]) -> None:
        """Call ``listener(reason)`` whenever the breaker goes from armed to tripped."""
        self._trip_listeners.append(listener)

    def _trip(self, reason: str) -> None:
        was_tripped = self._tripped
        self._tripped = True
        self._trip_reason = reason
        self._trip_time = time.time()
        logger.critical("CIRCUIT BREAKER TRIPPED: %s", reason)
        if was_tripped:
            return
        for listener in list(self._trip_listeners):
            try:
                listener(reason)
            except Exception:
                logger.exception("Circuit breaker trip listener failed")

    def trip(self, reason: str) -> None:
        """Manually trip the breaker from an operator action."""
        self._trip(reason)

    def reset(self) -> None:
        """Manual reset — requires human decision to resume trading.

        IMPORTANT: Does NOT reset daily_pnl. If you lost 5% and reset the breaker,
        the daily PnL still counts. Otherwise a reset + continued loss = double the
        intended daily loss limit. Use reset_daily() explicitly at day boundaries.
        """
        logger.warning("Circuit breaker manually reset (daily_pnl preserved at %.2f)", self._daily_pnl)
        self._tripped = False
        self._trip_reason = ""
        self._consecutive_errors = 0

    def record_rejection(self) -> None:
        """Increment rejection counter (called by RiskManagedBroker on risk-reject)."""
        self._reject_count += 1

    def reset_daily(self) -> None:
        """Reset daily P&L counter (call at start of each trading day)."""
        self._daily_pnl = 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "tripped": self._tripped,
            "trip_reason": self._trip_reason,
            "daily_pnl": self._daily_pnl,
            "consecutive_errors": self._consecutive_errors,
            "total_orders": self._order_count,
            "total_rejects": self._reject_count,
        }


class RiskGate:
    """信号级风险检查。"""

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()

    def validate(
        self,
        signal: Dict[str, Any],
        *,
        cash: float,
        positions: Dict[str, Union[int, float]],
        current_prices: Optional[Dict[str, float]] = None,
        leverage: float = 1.0,
    ) -> Optional[str]:
        """Return a rejection reason, or None.

        ``cash`` is the collateral available for new exposure. Orders that
        only reduce a position skip the size, notional and cash limits;
        the opening part of any other order needs notional / leverage of it.
        """
        action = str(signal.get("action") or "").lower()
        symbol = str(signal.get("symbol") or "")
        shares = float(signal.get("shares") or 0)
        if action not in ("buy", "sell"):
            return "invalid action"
        if not symbol or shares <= 0:
            return "invalid symbol/shares"

        # Always convert to float first to handle numpy.float64 and other numeric types
        pos = float(positions.get(symbol, 0))
        closing, opening = split_order(signal, positions)
        if signal.get("reduce_only"):
            # The broker clips a reduce-only order to the held quantity.
            return None if closing > 0 else "reduce_only order would increase position"
        if opening <= 1e-12:
            return None
        if opening > self.config.max_order_shares:
            return "shares exceed max_order_shares"

        price = float(signal.get("price") or signal.get("fill_price") or 0.0)
        if price <= 0 and current_prices and symbol in current_prices:
            price = float(current_prices[symbol])
        if price > 0:
            if opening * price > self.config.max_order_notional:
                return "notional exceed max_order_notional"
            lev = max(1.0, float(leverage or 1.0))
            if opening * price / lev > float(cash) + closing * price / lev + 1e-9:
                return "insufficient cash/margin"

        if action == "sell" and not self.config.allow_short and shares > pos:
            return "insufficient position"
        new_pos = pos + (shares if action == "buy" else -shares)
        if abs(new_pos) > self.config.max_position_shares:
            return "position exceed max_position_shares"
        return None


class RiskManagedBroker(Broker):
    """Wraps any Broker with risk validation, circuit breaker, and latency tracking.

    Order flow:
      1. Circuit breaker check (if tripped, reject anything that is not
         risk-reducing)
      2. RiskGate pre-trade validation (limits, margin, position checks)
      3. PreTradeRiskManager checks, if configured
      4. Forward to underlying broker
      5. Record latency and update circuit breaker state
    """

    def __init__(
        self,
        broker: Broker,
        risk_gate: Optional[RiskGate] = None,
        latency_tracker: Optional[LatencyTracker] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
        pre_trade_risk: Optional[PreTradeRiskManager] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self._broker = broker
        self._risk_gate = risk_gate or RiskGate()
        self._lat = latency_tracker or LatencyTracker()
        self._cb = circuit_breaker
        self._ptm = pre_trade_risk
        self._rate_limiter = rate_limiter
        self._price_provider = None  # Set via set_price_provider() from TradingRunner
        # Async lock prevents two concurrent orders from both passing risk checks
        # before either modifies positions (TOCTOU race condition).
        # Lazily created on first use (asyncio.Lock() needs a running event loop in 3.9).
        self._order_lock = None
        self._lock_init_guard = __import__("threading").Lock()  # Protects lazy lock creation

    def _build_price_map(self, signal: Dict[str, Any]) -> Dict[str, float]:
        """Build complete price map for all positions + signal symbol.

        Uses the live price provider if available, falls back to signal price
        for the signal's symbol only. NEVER returns 0 for a known position —
        that would make NAV collapse and trigger false kill switches.
        """
        prices: Dict[str, float] = {}
        # 1. Pull all live prices from the price provider (if set)
        if self._price_provider is not None:
            prices.update(self._price_provider())
        # 2. Overlay signal price (latest tick for this symbol)
        sym = signal.get("symbol", "")
        px = float(signal.get("price", 0.0) or 0.0)
        if sym and px > 0:
            prices[sym] = px
        return prices

    def _pre_trade_check(self, signal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Circuit breaker, RiskGate and PreTradeRiskManager; returns a rejection or None."""
        positions = self._broker.get_positions()
        if self._cb is not None and not is_risk_reducing(signal, positions):
            cb_reason = self._cb.check()
            if cb_reason is not None:
                self._cb.record_rejection()
                return {"status": "rejected", "message": cb_reason}

        prices = self._build_price_map(signal)
        cash = self._broker.get_available_margin()
        reason = self._risk_gate.validate(
            signal,
            cash=cash,
            positions=positions,
            current_prices=prices,
            leverage=self._broker.get_leverage(str(signal.get("symbol") or "")),
        )
        if reason is not None:
            if self._cb is not None:
                self._cb.record_rejection()
            return {"status": "rejected", "message": f"risk_reject: {reason}"}

        # PreTradeRiskManager — 22 checks (fat finger, leverage, concentration, etc.)
        if self._ptm is not None:
            nav = self._broker.get_equity(prices)
            ptm_result = self._ptm.validate(
                signal, nav=nav, cash=cash, positions=positions,
                current_prices=prices,
                date=datetime.now(timezone.utc).date().isoformat(),
            )
            if not ptm_result.passed and ptm_result.severity == "CRITICAL":
                if self._cb is not None:
                    self._cb.record_rejection()
                return {"status": "rejected", "message": f"risk_check: {ptm_result.rule} — {ptm_result.details}"}
        return None

    def set_price_provider(self, provider) -> None:
        """Register a callable that returns Dict[str, float] of all live prices.

        This is called by TradingRunner after construction to wire up live prices.
        Without this, NAV calculation only uses the signal's own price, which is
        WRONG for multi-position portfolios.
        """
        self._price_provider = provider

    def submit_order(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        # NaN guard — reject orders with non-finite price or shares
        sig_price = signal.get("price")
        sig_shares = signal.get("shares")
        try:
            if sig_price is not None and not _is_finite(float(sig_price)):
                logger.error("NaN/Inf price rejected for %s", signal.get("symbol", ""))
                return {"status": "rejected", "message": "risk_reject: NaN/Inf price"}
            if sig_shares is not None and not _is_finite(float(sig_shares)):
                logger.error("NaN/Inf shares rejected for %s", signal.get("symbol", ""))
                return {"status": "rejected", "message": "risk_reject: NaN/Inf shares"}
        except (ValueError, TypeError) as e:
            logger.error("Invalid price/shares type for %s: %s", signal.get("symbol", ""), e)
            return {"status": "rejected", "message": f"risk_reject: invalid price/shares type: {e}"}

        # Rate limiter — prevent exchange API throttling
        if self._rate_limiter is not None:
            if not self._rate_limiter.check(weight=1):
                logger.warning("Rate limited — order deferred for %s", signal.get("symbol", ""))
                return {"status": "queued", "message": "rate_limited", "retry_after_ms": 1000}

        rejection = self._pre_trade_check(signal)
        if rejection is not None:
            return rejection

        t0 = time.perf_counter()
        try:
            res = self._broker.submit_order(signal)
        except Exception as exc:
            if self._cb is not None:
                self._cb.record_error()
            logger.error("Order submission failed: %s", exc)
            return {"status": "error", "message": str(exc)}

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._lat.record_ms(dt_ms)

        if self._cb is not None:
            if isinstance(res, dict) and res.get("status") == "error":
                self._cb.record_error()
            else:
                self._cb.record_success()

        if isinstance(res, dict):
            res.setdefault("latency_ms", dt_ms)
        return res

    async def submit_order_async(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        # NaN guard (outside lock — cheap check)
        sig_price = signal.get("price")
        sig_shares = signal.get("shares")
        try:
            if sig_price is not None and not _is_finite(float(sig_price)):
                return {"status": "rejected", "message": "risk_reject: NaN/Inf price"}
            if sig_shares is not None and not _is_finite(float(sig_shares)):
                return {"status": "rejected", "message": "risk_reject: NaN/Inf shares"}
        except (ValueError, TypeError) as e:
            return {"status": "rejected", "message": f"risk_reject: invalid type: {e}"}

        # Serialize order submission to prevent TOCTOU: two orders both pass
        # risk checks (checking the SAME position state) before either executes.
        # Thread-safe lazy init: asyncio.Lock() requires running loop in Python 3.9
        if self._order_lock is None:
            with self._lock_init_guard:
                if self._order_lock is None:  # Double-checked locking
                    import asyncio
                    self._order_lock = asyncio.Lock()
        async with self._order_lock:
            return await self._submit_order_async_locked(signal)

    async def _submit_order_async_locked(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        rejection = self._pre_trade_check(signal)
        if rejection is not None:
            return rejection

        t0 = time.perf_counter()
        try:
            res = await self._broker.submit_order_async(signal)
        except Exception as exc:
            if self._cb is not None:
                self._cb.record_error()
            logger.error("Async order submission failed: %s", exc)
            return {"status": "error", "message": str(exc)}

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._lat.record_ms(dt_ms)
        if self._cb is not None:
            if isinstance(res, dict) and res.get("status") == "error":
                self._cb.record_error()
            else:
                self._cb.record_success()
        if isinstance(res, dict):
            res.setdefault("latency_ms", dt_ms)
        return res

    def get_positions(self) -> Dict[str, Union[int, float]]:
        return self._broker.get_positions()

    def get_cash(self) -> float:
        return self._broker.get_cash()

    def get_equity(self, prices: Optional[Dict[str, float]] = None) -> float:
        return self._broker.get_equity(prices)

    def get_available_margin(self) -> float:
        return self._broker.get_available_margin()

    def get_margin_ratio(self) -> float:
        return self._broker.get_margin_ratio()

    def get_leverage(self, symbol: str = "") -> float:
        return self._broker.get_leverage(symbol)

    def get_account_summary(self) -> Dict[str, Any]:
        out = dict(self._broker.get_account_summary())
        out["latency"] = self._lat.summary()
        if self._cb is not None:
            out["circuit_breaker"] = self._cb.summary()
        return out

    async def cancel_order_async(self, order_id: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        return await self._broker.cancel_order_async(order_id, symbol)

    async def get_order_status_async(self, order_id: str, symbol: Optional[str] = None) -> Dict[str, Any]:
        return await self._broker.get_order_status_async(order_id, symbol)

    async def get_open_orders_async(self, symbol: str = "") -> List[Dict[str, Any]]:
        return await self._broker.get_open_orders_async(symbol)

    async def sync_positions(self) -> Dict[str, Union[int, float]]:
        return await self._broker.sync_positions()

    async def sync_balance(self) -> Dict[str, Any]:
        return await self._broker.sync_balance()


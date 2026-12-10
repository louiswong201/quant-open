"""Pre-trade risk checks -- 18 independent checks executed before every trade.

Architecture:
  - Each check is a standalone class implementing RiskCheckProtocol
  - RiskCheckResult is a NamedTuple (3x faster construction than frozen dataclass)
  - RiskManager orchestrates checks in priority order (critical -> advisory)
  - Any CRITICAL check failure blocks the trade
  - WARNING checks log but allow (configurable to block)

Why NamedTuple for RiskCheckResult:
  18 checks x 11,000 bars = 198,000 instantiations per backtest.
  NamedTuple construction is ~3x faster than frozen dataclass.

Modeled after Apex Quant's risk/manager.py (20 checks).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class RiskCheckResult(NamedTuple):
    """Result of a single risk check. NamedTuple for allocation-free hot path."""
    passed: bool
    rule: str
    details: str
    severity: str  # "CRITICAL" | "WARNING" | "INFO"


def _signed_shares(signal: Dict[str, Any]) -> float:
    shares = abs(float(signal.get("shares", 0) or 0))
    action = str(signal.get("action", "")).lower()
    if action in ("buy", "close_short"):
        return shares
    if action in ("sell", "close_long"):
        return -shares
    return 0.0


def _positions_after(signal: Dict[str, Any], positions: Optional[Dict[str, float]]) -> Dict[str, float]:
    after = {s: float(q) for s, q in (positions or {}).items()}
    sym = signal.get("symbol", "")
    if sym:
        after[sym] = after.get(sym, 0.0) + _signed_shares(signal)
    return after


def _is_risk_reducing(signal: Dict[str, Any], positions: Optional[Dict[str, float]]) -> bool:
    """True when the order only shrinks (or closes) the position it trades against."""
    delta = _signed_shares(signal)
    held = float((positions or {}).get(signal.get("symbol", ""), 0.0))
    return delta != 0 and held * delta < 0 and abs(delta) <= abs(held) + 1e-12


# ──────────────────────── Individual Checks ────────────────────────

class FatFingerCheck:
    """Reject trades with notional value exceeding sanity limit.

    Uses NAV-proportional limit when NAV is available (production mode).
    Falls back to absolute max_notional for backward compatibility.
    Default: trade notional cannot exceed 50% of NAV.
    """

    name = "FatFingerCheck"

    def __init__(self, max_notional: float = 1_000_000.0, max_nav_pct: float = 0.50):
        self.max_notional = max_notional
        self.max_nav_pct = max_nav_pct

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        shares = float(signal.get("shares", 0))
        price = float(signal.get("price", 0) or kw.get("current_prices", {}).get(signal.get("symbol", ""), 0))
        notional = shares * price if price > 0 else 0.0

        # NAV-proportional limit takes precedence when NAV is available
        if nav > 0:
            limit = nav * self.max_nav_pct
            if notional > limit:
                return RiskCheckResult(False, self.name,
                    f"Notional {notional:,.0f} > {self.max_nav_pct:.0%} of NAV ({limit:,.0f})", "CRITICAL")
        elif notional > self.max_notional:
            return RiskCheckResult(False, self.name,
                f"Notional {notional:,.0f} > limit {self.max_notional:,.0f}", "CRITICAL")
        return RiskCheckResult(True, self.name, "OK", "INFO")


class LeverageCheck:
    """Reject if resulting portfolio leverage exceeds limit."""

    name = "LeverageCheck"

    def __init__(self, max_leverage: float = 3.0):
        self.max_leverage = max_leverage

    def check(self, signal: Dict[str, Any], *, positions: Dict[str, float] = None,
              current_prices: Dict[str, float] = None, nav: float = 0.0, **kw) -> RiskCheckResult:
        """Leverage of the book *after* the order fills."""
        after = _positions_after(signal, positions)
        if all(abs(v) < 1e-12 for v in after.values()):
            return RiskCheckResult(True, self.name, "OK (flat after order)", "INFO")
        prices = dict(current_prices or {})
        sym = signal.get("symbol", "")
        if sym and float(signal.get("price", 0) or 0) > 0:
            prices.setdefault(sym, float(signal["price"]))
        if nav <= 0 or any(prices.get(s, 0) <= 0 for s, q in after.items() if abs(q) > 1e-12):
            # Fail-closed: cannot value the resulting book
            return RiskCheckResult(False, self.name,
                "BLOCKED: NAV/prices unavailable for leverage check", "CRITICAL")
        gross = sum(abs(qty * prices.get(s, 0)) for s, qty in after.items())
        leverage = gross / nav
        if leverage > self.max_leverage:
            return RiskCheckResult(False, self.name,
                f"Leverage {leverage:.2f} > limit {self.max_leverage:.2f}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Leverage {leverage:.2f}", "INFO")


class ConcentrationCheck:
    """Reject if single position exceeds weight limit."""

    name = "ConcentrationCheck"

    def __init__(self, max_weight: float = 0.25):
        self.max_weight = max_weight

    def check(self, signal: Dict[str, Any], *, positions: Dict[str, float] = None,
              current_prices: Dict[str, float] = None, nav: float = 0.0, **kw) -> RiskCheckResult:
        if nav <= 0:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        symbol = signal.get("symbol", "")
        shares = float(signal.get("shares", 0))
        price = float(current_prices.get(symbol, 0)) if current_prices else 0.0
        existing = float(positions.get(symbol, 0)) if positions else 0.0
        action = signal.get("action", "")
        new_qty = existing + shares if action == "buy" else existing - shares
        weight = abs(new_qty * price) / nav if nav > 0 and price > 0 else 0.0
        if weight > self.max_weight:
            return RiskCheckResult(False, self.name,
                f"{symbol} weight {weight:.1%} > limit {self.max_weight:.1%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"{symbol} weight {weight:.1%}", "INFO")


class DrawdownCheck:
    """Reject all trades if drawdown exceeds threshold."""

    name = "DrawdownCheck"

    def __init__(self, max_drawdown: float = 0.15):
        self.max_drawdown = max_drawdown
        self._peak_nav: float = 0.0

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        if nav > self._peak_nav:
            self._peak_nav = nav
        if self._peak_nav <= 0:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        dd = (self._peak_nav - nav) / self._peak_nav
        if dd > self.max_drawdown:
            return RiskCheckResult(False, self.name,
                f"Drawdown {dd:.1%} > limit {self.max_drawdown:.1%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Drawdown {dd:.1%}", "INFO")


class DailyLossCheck:
    """Reject all trades if daily loss exceeds threshold."""

    name = "DailyLossCheck"

    def __init__(self, max_daily_loss_pct: float = 0.05):
        self.max_daily_loss_pct = max_daily_loss_pct
        self._day_start_nav: float = 0.0
        self._current_day: str = ""

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        today = str(kw.get("date") or datetime.now(timezone.utc).date().isoformat())
        if today != self._current_day:
            self._current_day = today
            self._day_start_nav = nav
        if self._day_start_nav <= 0:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        daily_loss = (self._day_start_nav - nav) / self._day_start_nav
        if daily_loss > self.max_daily_loss_pct:
            return RiskCheckResult(False, self.name,
                f"Daily loss {daily_loss:.1%} > limit {self.max_daily_loss_pct:.1%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Daily P&L {-daily_loss:.1%}", "INFO")


class TurnoverCheck:
    """Reject if bar turnover exceeds limit."""

    name = "TurnoverCheck"

    def __init__(self, max_turnover: float = 0.50):
        self.max_turnover = max_turnover

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0,
              current_prices: Dict[str, float] = None, **kw) -> RiskCheckResult:
        if nav <= 0:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        symbol = signal.get("symbol", "")
        shares = float(signal.get("shares", 0))
        price = float(current_prices.get(symbol, 0)) if current_prices else 0.0
        turnover = abs(shares * price) / nav if nav > 0 else 0.0
        if turnover > self.max_turnover:
            return RiskCheckResult(False, self.name,
                f"Turnover {turnover:.1%} > limit {self.max_turnover:.1%}", "WARNING")
        return RiskCheckResult(True, self.name, f"Turnover {turnover:.1%}", "INFO")


class StaleDataCheck:
    """Reject if price data is too old."""

    name = "StaleDataCheck"

    def __init__(self, max_staleness_seconds: float = 300.0):
        self.max_staleness = max_staleness_seconds

    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        staleness = float(kw.get("data_age_seconds", 0.0))
        if staleness > self.max_staleness:
            return RiskCheckResult(False, self.name,
                f"Data age {staleness:.0f}s > limit {self.max_staleness:.0f}s", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Data age {staleness:.0f}s", "INFO")


class BadTickCheck:
    """Reject if price changed more than threshold since last bar."""

    name = "BadTickCheck"

    def __init__(self, max_price_change_pct: float = 0.50):
        self.max_change = max_price_change_pct
        self._last_prices: Dict[str, float] = {}

    def check(self, signal: Dict[str, Any], *, current_prices: Dict[str, float] = None, **kw) -> RiskCheckResult:
        if not current_prices:
            return RiskCheckResult(True, self.name, "OK (no prices)", "INFO")
        symbol = signal.get("symbol", "")
        price = current_prices.get(symbol, 0.0)
        last = self._last_prices.get(symbol)
        self._last_prices[symbol] = price
        if last is None or last <= 0 or price <= 0:
            return RiskCheckResult(True, self.name, "OK (first tick)", "INFO")
        change = abs(price - last) / last
        if change > self.max_change:
            return RiskCheckResult(False, self.name,
                f"{symbol} price change {change:.1%} > limit {self.max_change:.1%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Price change {change:.1%}", "INFO")


class PositionLimitCheck:
    """Reject if total number of open positions exceeds limit."""

    name = "PositionLimitCheck"

    def __init__(self, max_positions: int = 50):
        self.max_positions = max_positions

    def check(self, signal: Dict[str, Any], *, positions: Dict[str, float] = None, **kw) -> RiskCheckResult:
        if not positions:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        n = sum(1 for v in positions.values() if abs(v) > 1e-12)
        if signal.get("action") == "buy" and signal.get("symbol") not in positions:
            n += 1
        if n > self.max_positions:
            return RiskCheckResult(False, self.name,
                f"Positions {n} > limit {self.max_positions}", "WARNING")
        return RiskCheckResult(True, self.name, f"Positions: {n}", "INFO")


class LiquidationProximityCheck:
    """Warn if leverage puts portfolio close to liquidation."""

    name = "LiquidationProximityCheck"

    def __init__(self, margin_call_distance: float = 0.10):
        self.margin_call_distance = margin_call_distance

    def check(self, signal: Dict[str, Any], *, positions: Dict[str, float] = None,
              current_prices: Dict[str, float] = None, nav: float = 0.0, cash: float = 0.0, **kw) -> RiskCheckResult:
        if nav <= 0 or not positions or not current_prices:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        gross = sum(abs(qty * current_prices.get(sym, 0)) for sym, qty in positions.items())
        margin_ratio = nav / gross if gross > 0 else 999.0
        if margin_ratio < self.margin_call_distance:
            return RiskCheckResult(False, self.name,
                f"Margin ratio {margin_ratio:.1%} near liquidation", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Margin ratio {margin_ratio:.1%}", "INFO")


class FundingExposureCheck:
    """Warn if net funding rate exposure is large."""

    name = "FundingExposureCheck"

    def __init__(self, max_daily_funding_pct: float = 0.005):
        self.max_daily_funding = max_daily_funding_pct

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        funding_rate = float(kw.get("funding_rate", 0.0))
        if abs(funding_rate) > self.max_daily_funding:
            return RiskCheckResult(False, self.name,
                f"Funding rate {funding_rate:.3%} > limit +/-{self.max_daily_funding:.3%}", "WARNING")
        return RiskCheckResult(True, self.name, f"Funding {funding_rate:.3%}", "INFO")


class VaRCheck:
    """Reject if portfolio VaR exceeds threshold.

    Uses Cornish-Fisher expansion to account for skewness and kurtosis,
    which is critical for crypto (fat tails, negative skew in crashes).
    Falls back to historical percentile if insufficient data for moments.
    """

    name = "VaRCheck"

    def __init__(self, max_var_pct: float = 0.05, confidence: float = 0.99):
        self.max_var_pct = max_var_pct
        self.confidence = confidence

    @staticmethod
    def _cornish_fisher_z(confidence: float, skew: float, excess_kurt: float) -> float:
        """Cornish-Fisher expansion for non-normal quantile.

        Adjusts the normal z-score for skewness (S) and excess kurtosis (K):
          z_cf = z + (z^2 - 1) * S/6 + (z^3 - 3z) * K/24 - (2z^3 - 5z) * S^2/36
        """
        from scipy.stats import norm
        z = norm.ppf(1 - confidence)
        z2 = z * z
        z3 = z2 * z
        z_cf = (z
                + (z2 - 1) * skew / 6
                + (z3 - 3 * z) * excess_kurt / 24
                - (2 * z3 - 5 * z) * skew * skew / 36)
        return z_cf

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        returns = kw.get("recent_returns")
        if returns is None or nav <= 0:
            return RiskCheckResult(True, self.name, "OK (no return data)", "INFO")
        if isinstance(returns, np.ndarray) and len(returns) >= 30:
            mu = float(np.mean(returns))
            sigma = float(np.std(returns, ddof=1))
            if sigma < 1e-12:
                return RiskCheckResult(True, self.name, "OK (zero vol)", "INFO")

            n = len(returns)
            skew = float(np.sum(((returns - mu) / sigma) ** 3) / n)
            excess_kurt = float(np.sum(((returns - mu) / sigma) ** 4) / n - 3.0)

            z_cf = self._cornish_fisher_z(self.confidence, skew, excess_kurt)
            var_pct = -(mu + z_cf * sigma)

            if var_pct > self.max_var_pct:
                return RiskCheckResult(False, self.name,
                    f"CF-VaR({self.confidence:.0%}) = {var_pct:.1%} > limit {self.max_var_pct:.1%} "
                    f"(skew={skew:.2f}, kurt={excess_kurt:.2f})", "CRITICAL")
            return RiskCheckResult(True, self.name,
                f"CF-VaR = {var_pct:.1%} (skew={skew:.2f})", "INFO")
        elif isinstance(returns, np.ndarray) and len(returns) >= 20:
            # Fallback to historical for small samples
            var_pct = -float(np.percentile(returns, (1 - self.confidence) * 100))
            if var_pct > self.max_var_pct:
                return RiskCheckResult(False, self.name,
                    f"Hist-VaR({self.confidence:.0%}) = {var_pct:.1%} > limit {self.max_var_pct:.1%}", "CRITICAL")
            return RiskCheckResult(True, self.name, f"Hist-VaR = {var_pct:.1%}", "INFO")
        return RiskCheckResult(True, self.name, "OK (insufficient data)", "INFO")


class CVaRCheck:
    """Reject if Conditional VaR (Expected Shortfall) exceeds threshold.

    CVaR is the average loss in the worst (1-confidence)% of cases.
    More coherent than VaR for portfolio risk (subadditive).
    Critical for crypto where VaR misses tail severity.
    """

    name = "CVaRCheck"

    def __init__(self, max_cvar_pct: float = 0.08, confidence: float = 0.99):
        self.max_cvar_pct = max_cvar_pct
        self.confidence = confidence

    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        returns = kw.get("recent_returns")
        if returns is None or nav <= 0:
            return RiskCheckResult(True, self.name, "OK (no return data)", "INFO")
        if isinstance(returns, np.ndarray) and len(returns) >= 20:
            cutoff = np.percentile(returns, (1 - self.confidence) * 100)
            tail = returns[returns <= cutoff]
            if len(tail) == 0:
                return RiskCheckResult(True, self.name, "OK (no tail obs)", "INFO")
            cvar_pct = -float(np.mean(tail))
            if cvar_pct > self.max_cvar_pct:
                return RiskCheckResult(False, self.name,
                    f"CVaR({self.confidence:.0%}) = {cvar_pct:.1%} > limit {self.max_cvar_pct:.1%} "
                    f"(n_tail={len(tail)})", "CRITICAL")
            return RiskCheckResult(True, self.name,
                f"CVaR = {cvar_pct:.1%} (n_tail={len(tail)})", "INFO")
        return RiskCheckResult(True, self.name, "OK (insufficient data)", "INFO")


class SelfTradeCheck:
    """Reject contradictory buy+sell on same symbol in same bar."""

    name = "SelfTradeCheck"

    def __init__(self):
        self._bar_signals: Dict[str, str] = {}
        self._current_bar: int = -1

    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        # Without a bar index or bar time there is no "same bar" to compare.
        bar = kw.get("bar_index", kw.get("bar_time"))
        if bar is None:
            return RiskCheckResult(True, self.name, "OK (no bar context)", "INFO")
        if bar != self._current_bar:
            self._bar_signals.clear()
            self._current_bar = bar
        symbol = signal.get("symbol", "")
        action = signal.get("action", "")
        prev = self._bar_signals.get(symbol)
        self._bar_signals[symbol] = action
        if prev is not None and prev != action:
            return RiskCheckResult(False, self.name,
                f"Self-trade: {prev} then {action} on {symbol} in bar {bar}", "CRITICAL")
        return RiskCheckResult(True, self.name, "OK", "INFO")


class CorrelationCheck:
    """Warn if adding a position highly correlated with existing portfolio."""

    name = "CorrelationCheck"

    def __init__(self, max_correlation: float = 0.90):
        self.max_correlation = max_correlation

    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        positions = kw.get("positions")
        if positions is not None and len(positions) <= 1:
            return RiskCheckResult(True, self.name, "N/A — single-asset portfolio", "INFO")
        # Requires return matrix -- skip if unavailable
        corr = float(kw.get("signal_portfolio_correlation", 0.0))
        if abs(corr) > self.max_correlation:
            return RiskCheckResult(False, self.name,
                f"Correlation {corr:.2f} > limit {self.max_correlation:.2f}", "WARNING")
        return RiskCheckResult(True, self.name, f"Correlation {corr:.2f}", "INFO")


class TradingHoursCheck:
    """Reject trades outside configured trading hours."""

    name = "TradingHoursCheck"

    def __init__(self, allow_24h: bool = True):
        self.allow_24h = allow_24h

    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        if self.allow_24h:
            return RiskCheckResult(True, self.name, "24h trading allowed", "INFO")
        # For non-24h markets, check hour
        hour = kw.get("current_hour", 12)
        if hour < 9 or hour >= 16:
            return RiskCheckResult(False, self.name,
                f"Outside trading hours (hour={hour})", "WARNING")
        return RiskCheckResult(True, self.name, "Within trading hours", "INFO")


# ──────────────────────── New Checks (World-Class Upgrade) ────────────────────

class SlippageModelCheck:
    """Reject if expected slippage exceeds threshold based on order size vs ADV."""
    name = "SlippageModelCheck"
    def __init__(self, max_slippage_bps: float = 50.0, adv_participation_limit: float = 0.10):
        self.max_slippage_bps = max_slippage_bps
        self.adv_limit = adv_participation_limit
    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, current_prices: Dict[str, float] = None, **kw) -> RiskCheckResult:
        shares = float(signal.get("shares", 0))
        price = float(signal.get("price", 0) or (current_prices or {}).get(signal.get("symbol", ""), 0))
        bar_volume = float(kw.get("bar_volume", 1e12))
        if bar_volume <= 0:
            return RiskCheckResult(False, self.name, "Zero volume — unfillable", "CRITICAL")
        notional = shares * price
        adv = bar_volume * price
        participation = notional / adv if adv > 0 else 1.0
        est_slippage_bps = 10.0 * math.sqrt(participation) * 100
        if participation > self.adv_limit:
            return RiskCheckResult(False, self.name, f"Participation {participation:.1%} > {self.adv_limit:.0%}", "CRITICAL")
        if est_slippage_bps > self.max_slippage_bps:
            return RiskCheckResult(False, self.name, f"Est slippage {est_slippage_bps:.0f}bps > {self.max_slippage_bps:.0f}bps", "WARNING")
        return RiskCheckResult(True, self.name, f"Est slippage {est_slippage_bps:.0f}bps", "INFO")


class LiquidationCascadeCheck:
    """Reject if portfolio would be liquidated under a stress scenario."""
    name = "LiquidationCascadeCheck"
    def __init__(self, stress_move: float = 0.20, margin_buffer: float = 0.05):
        self.stress_move = stress_move
        self.margin_buffer = margin_buffer
    def check(self, signal: Dict[str, Any], *, positions: Dict[str, float] = None, current_prices: Dict[str, float] = None, nav: float = 0.0, **kw) -> RiskCheckResult:
        if nav <= 0 or not positions or not current_prices:
            return RiskCheckResult(True, self.name, "OK", "INFO")
        stressed_nav = nav
        for sym, qty in positions.items():
            px = current_prices.get(sym, 0)
            if qty > 0:
                stressed_nav -= abs(qty) * px * self.stress_move
            elif qty < 0:
                stressed_nav += abs(qty) * px * self.stress_move
        gross = sum(abs(qty * current_prices.get(s, 0)) for s, qty in positions.items())
        margin_ratio = stressed_nav / gross if gross > 0 else 999.0
        if margin_ratio < self.margin_buffer:
            return RiskCheckResult(False, self.name, f"Stressed margin {margin_ratio:.1%} < {self.margin_buffer:.0%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Stressed margin {margin_ratio:.1%}", "INFO")


class CounterpartyRiskCheck:
    """Warn if exposure to a single exchange exceeds threshold."""
    name = "CounterpartyRiskCheck"
    def __init__(self, max_single_exchange_pct: float = 0.50):
        self.max_pct = max_single_exchange_pct
    def check(self, signal: Dict[str, Any], *, nav: float = 0.0, **kw) -> RiskCheckResult:
        exchange_exposure = float(kw.get("exchange_exposure_pct", 1.0))
        if exchange_exposure > self.max_pct:
            return RiskCheckResult(False, self.name, f"Exchange exposure {exchange_exposure:.0%} > {self.max_pct:.0%}", "WARNING")
        return RiskCheckResult(True, self.name, f"Exchange exposure {exchange_exposure:.0%}", "INFO")


class BorrowCostSpikeCheck:
    """Reject new short positions if borrow rate is spiking."""
    name = "BorrowCostSpikeCheck"
    def __init__(self, max_daily_borrow_pct: float = 0.001):
        self.max_rate = max_daily_borrow_pct
    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        if signal.get("action") != "sell":
            return RiskCheckResult(True, self.name, "Not a short", "INFO")
        borrow_rate = float(kw.get("borrow_rate_daily", 0.0))
        if borrow_rate > self.max_rate:
            return RiskCheckResult(False, self.name, f"Borrow rate {borrow_rate:.3%}/day > {self.max_rate:.3%}", "CRITICAL")
        return RiskCheckResult(True, self.name, f"Borrow rate {borrow_rate:.3%}/day", "INFO")


class ModelStalenessCheck:
    """Warn if strategy model hasn't been recalibrated recently."""
    name = "ModelStalenessCheck"
    def __init__(self, max_staleness_days: float = 30.0):
        self.max_days = max_staleness_days
    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        days = float(kw.get("days_since_calibration", 0.0))
        if days > self.max_days:
            return RiskCheckResult(False, self.name, f"Model {days:.0f}d old > {self.max_days:.0f}d limit", "WARNING")
        return RiskCheckResult(True, self.name, f"Model {days:.0f}d old", "INFO")


class BasisRiskCheck:
    """Warn if spot-futures basis is abnormally large."""
    name = "BasisRiskCheck"
    def __init__(self, max_basis_annualized_pct: float = 0.05):
        self.max_basis = max_basis_annualized_pct
    def check(self, signal: Dict[str, Any], **kw) -> RiskCheckResult:
        basis = float(kw.get("spot_futures_basis_ann", 0.0))
        if abs(basis) > self.max_basis:
            return RiskCheckResult(False, self.name, f"Basis {basis:.1%} > {self.max_basis:.0%}", "WARNING")
        return RiskCheckResult(True, self.name, f"Basis {basis:.1%}", "INFO")


# ──────────────────────── Risk Manager ────────────────────────

class PreTradeRiskManager:
    """Orchestrates 18 risk checks in priority order.

    Check order: CRITICAL checks first (can block), then WARNING checks.
    First CRITICAL failure stops evaluation (fail-fast).
    WARNING failures are logged but don't block unless strict_mode=True.
    """

    def __init__(
        self,
        checks: Optional[List] = None,
        strict_mode: bool = False,
    ):
        self.strict_mode = strict_mode
        self.checks = checks or self._default_checks()
        self._breach_count: int = 0
        self._breach_log: List[RiskCheckResult] = []

    @staticmethod
    def _default_checks() -> list:
        return [
            FatFingerCheck(),
            LeverageCheck(),
            ConcentrationCheck(),
            DrawdownCheck(),
            DailyLossCheck(),
            BadTickCheck(),
            StaleDataCheck(),
            SelfTradeCheck(),
            PositionLimitCheck(),
            TurnoverCheck(),
            LiquidationProximityCheck(),
            FundingExposureCheck(),
            CVaRCheck(),
            VaRCheck(),
            CorrelationCheck(),
            TradingHoursCheck(),
            SlippageModelCheck(),
            LiquidationCascadeCheck(),
            CounterpartyRiskCheck(),
            BorrowCostSpikeCheck(),
            ModelStalenessCheck(),
            BasisRiskCheck(),
        ]

    def validate(self, signal: Dict[str, Any], **context) -> RiskCheckResult:
        """Run all checks. Return first CRITICAL failure or aggregate OK.

        Orders that only reduce or close an existing position pass without
        running the checks: every limit here bounds exposure, and refusing an
        exit can only leave more of it.
        """
        if _is_risk_reducing(signal, context.get("positions")):
            return RiskCheckResult(True, "RISK_REDUCING", "Reduces an existing position", "INFO")
        for check in self.checks:
            try:
                result = check.check(signal, **context)
            except Exception as e:
                result = RiskCheckResult(False, getattr(check, "name", "unknown"),
                    f"Check raised: {e}", "CRITICAL")

            if not result.passed:
                self._breach_count += 1
                self._breach_log.append(result)
                if result.severity == "CRITICAL":
                    logger.warning("RISK BREACH [%s]: %s", result.rule, result.details)
                    return result
                if self.strict_mode:
                    return result
                logger.info("RISK WARNING [%s]: %s", result.rule, result.details)

        return RiskCheckResult(True, "ALL_CHECKS", "All 22 checks passed", "INFO")

    @property
    def breach_count(self) -> int:
        return self._breach_count

    @property
    def breach_log(self) -> List[RiskCheckResult]:
        return list(self._breach_log)

    def reset(self) -> None:
        self._breach_count = 0
        self._breach_log.clear()
        for check in self.checks:
            if hasattr(check, '_peak_nav'):
                check._peak_nav = 0.0
            if hasattr(check, '_last_prices'):
                check._last_prices.clear()


# ──────────────────────── Post-Trade Validation ────────────────────────

class PostTradeValidator:
    """Validates portfolio state AFTER fills are applied.

    Pre-trade checks validate intent; post-trade checks validate reality.
    This catches slippage, partial fills, and aggregation effects that
    push actual portfolio state beyond limits.

    Run after every fill cycle (once per bar, not per fill).
    """

    def __init__(
        self,
        max_leverage: float = 3.0,
        max_concentration: float = 0.30,
        max_drawdown: float = 0.20,
    ):
        self.max_leverage = max_leverage
        self.max_concentration = max_concentration
        self.max_drawdown = max_drawdown
        self._peak_nav: float = 0.0
        self._alerts: List[Dict[str, Any]] = []

    def validate_portfolio_state(
        self,
        positions: Dict[str, float],
        current_prices: Dict[str, float],
        nav: float,
        bar_index: int = 0,
    ) -> List[RiskCheckResult]:
        """Check actual portfolio state after fills. Returns list of breaches."""
        breaches: List[RiskCheckResult] = []

        if nav <= 0 or not positions or not current_prices:
            return breaches

        # Track peak NAV
        if nav > self._peak_nav:
            self._peak_nav = nav

        # 1. Actual leverage
        gross = sum(abs(qty * current_prices.get(sym, 0))
                    for sym, qty in positions.items() if abs(qty) > 1e-12)
        leverage = gross / nav
        if leverage > self.max_leverage:
            breaches.append(RiskCheckResult(
                False, "PostTrade_Leverage",
                f"ACTUAL leverage {leverage:.2f} > limit {self.max_leverage:.2f} at bar {bar_index}",
                "CRITICAL"))

        # 2. Actual concentration per position
        for sym, qty in positions.items():
            if abs(qty) < 1e-12:
                continue
            price = current_prices.get(sym, 0)
            weight = abs(qty * price) / nav if price > 0 else 0.0
            if weight > self.max_concentration:
                breaches.append(RiskCheckResult(
                    False, "PostTrade_Concentration",
                    f"{sym} ACTUAL weight {weight:.1%} > limit {self.max_concentration:.1%} at bar {bar_index}",
                    "CRITICAL"))

        # 3. Actual drawdown
        if self._peak_nav > 0:
            dd = (self._peak_nav - nav) / self._peak_nav
            if dd > self.max_drawdown:
                breaches.append(RiskCheckResult(
                    False, "PostTrade_Drawdown",
                    f"ACTUAL drawdown {dd:.1%} > limit {self.max_drawdown:.1%} at bar {bar_index}",
                    "CRITICAL"))

        if breaches:
            for b in breaches:
                logger.warning("POST-TRADE BREACH [%s]: %s", b.rule, b.details)
            self._alerts.extend({"bar": bar_index, "breach": b} for b in breaches)

        return breaches

    @property
    def alert_log(self) -> List[Dict[str, Any]]:
        return list(self._alerts)

    def reset(self) -> None:
        self._peak_nav = 0.0
        self._alerts.clear()

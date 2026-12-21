"""Periodic position reconciliation: exchange vs internal state."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union

import numpy as np

from .base import Broker

if TYPE_CHECKING:
    from ..live.trade_journal import TradeJournal

logger = logging.getLogger(__name__)


class PositionReconciler:
    def __init__(
        self,
        broker: Broker,
        journal: Optional["TradeJournal"] = None,
        alert_manager: Optional[Callable[..., Union[Any, Awaitable[Any]]]] = None,
        interval_seconds: float = 60.0,
    ) -> None:
        self._broker = broker
        self._journal = journal
        self._alert = alert_manager
        self._interval = interval_seconds
        self._halted = False
        self._halt_reason = ""
        self._halt_internal_snapshot: Dict[str, float] = {}
        self._history: List[Dict] = []

    @property
    def is_halted(self) -> bool:
        """True if reconciliation found critical mismatch. Manual review needed."""
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    def clear_halt(self) -> None:
        """Operator manually clears halt after investigating mismatch."""
        self._halted = False
        self._halt_reason = ""
        self._halt_internal_snapshot = {}

    def _critical_position_mismatch(
        self,
        internal_positions: Dict[str, Any],
        exchange_positions: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        critical: List[Dict[str, Any]] = []
        all_symbols = set(exchange_positions) | set(internal_positions)
        for sym in all_symbols:
            ex_qty = float(exchange_positions.get(sym, 0.0) or 0.0)
            in_qty = float(internal_positions.get(sym, 0.0) or 0.0)
            if abs(ex_qty - in_qty) <= 1e-8:
                continue
            ref = max(abs(ex_qty), abs(in_qty), 1e-12)
            if abs(ex_qty - in_qty) / ref >= 0.05:
                critical.append({
                    "symbol": sym,
                    "exchange": ex_qty,
                    "internal": in_qty,
                    "diff": ex_qty - in_qty,
                })
        return critical

    async def recover_if_aligned(self) -> bool:
        """Explicit recovery after the books match.

        ``reconcile()`` never clears a latched halt on its own. Call this
        after investigating, or ``clear_halt()`` for an operator override.
        Brokers that overwrite the local book on ``sync_positions()`` are
        compared against the snapshot taken when the halt latched.
        """
        if not self._halted:
            return True
        internal_positions = dict(self._halt_internal_snapshot) or self._broker.get_positions()
        exchange_positions = await self._broker.sync_positions()
        if self._critical_position_mismatch(internal_positions, exchange_positions):
            logger.warning("Reconciler recovery refused: books still mismatched")
            return False
        logger.warning("Reconciler recovered: discrepancy cleared after explicit check")
        self.clear_halt()
        return True

    async def run(self) -> None:
        consecutive_errors = 0
        while True:
            await asyncio.sleep(self._interval)
            try:
                await self.reconcile()
                consecutive_errors = 0
            except Exception as e:
                consecutive_errors += 1
                logger.error("Reconciliation failed (%d consecutive): %s", consecutive_errors, e)
                if consecutive_errors >= 5:
                    self._halted = True
                    self._halt_reason = f"Reconciler crashed {consecutive_errors}x: {e}"
                    logger.critical("Reconciler halting after %d consecutive failures", consecutive_errors)
                    if self._alert:
                        try:
                            send = getattr(self._alert, "send", self._alert)
                            result = send("CRITICAL", "Reconciler Failed", self._halt_reason)
                            if asyncio.iscoroutine(result):
                                await result
                        except Exception:
                            pass

    async def reconcile(self) -> None:
        # Halt stays latched until clear_halt() or recover_if_aligned().
        # Do not auto-clear at the start of the next pass.
        # CRITICAL: Snapshot internal positions BEFORE sync_positions() overwrites them.
        # Previous bug: sync_positions() updates _positions in-place, so reading
        # get_positions() after sync always returns exchange data → reconciler was a no-op.
        internal_positions = self._broker.get_positions()
        exchange_positions = await self._broker.sync_positions()
        await self._broker.sync_balance()
        discrepancies = []
        all_symbols = set(exchange_positions) | set(internal_positions)
        for sym in all_symbols:
            ex_qty = exchange_positions.get(sym, 0.0)
            in_qty = internal_positions.get(sym, 0.0)
            if abs(ex_qty - in_qty) > 1e-8:
                discrepancies.append({
                    "symbol": sym,
                    "exchange": ex_qty,
                    "internal": in_qty,
                    "diff": ex_qty - in_qty,
                })
        if discrepancies:
            # Classify severity: small drift (<5% of position) = auto-sync,
            # large drift (>=5%) = halt + manual review
            critical = []
            minor = []
            for d in discrepancies:
                ex, in_ = abs(d["exchange"]), abs(d["internal"])
                ref = max(ex, in_, 1e-12)
                drift_pct = abs(d["diff"]) / ref
                if drift_pct >= 0.05:  # 5% or more
                    critical.append(d)
                else:
                    minor.append(d)

            if critical:
                logger.critical(
                    "LARGE position mismatch (>5%%) — HALTING new orders: %s",
                    critical,
                )
                self._halted = True
                self._halt_reason = f"Position mismatch: {critical}"
                self._halt_time = time.time()
                self._halt_internal_snapshot = {
                    str(sym): float(qty) for sym, qty in internal_positions.items()
                }
                if self._alert:
                    msg = f"CRITICAL position mismatch — manual review required: {critical}"
                    if hasattr(self._alert, "send"):
                        result = self._alert.send("CRITICAL", "Position mismatch", msg)
                        if asyncio.iscoroutine(result):
                            await result
                    else:
                        result = self._alert("CRITICAL", "Position mismatch", msg)
                        if asyncio.iscoroutine(result):
                            await result
                # Do NOT auto-sync critical mismatches
            else:
                logger.warning("Minor position drift auto-synced: %s", minor)

            # Log reconciliation events for audit trail
            for d in discrepancies:
                ex, in_ = abs(d["exchange"]), abs(d["internal"])
                ref = max(ex, in_, 1e-12)
                drift_pct = abs(d["diff"]) / ref
                cause = self._classify_drift(
                    d["symbol"], d["internal"], d["exchange"], 0.0, 0.0
                )
                action = "halt" if d in critical else "auto_sync"
                self._log_reconciliation(
                    d["symbol"], d["internal"], d["exchange"],
                    drift_pct, cause, action,
                )

            # Auto-sync only for minor discrepancies
            if not critical and hasattr(self._broker, "_positions"):
                # IMPORTANT: Snapshot BEFORE modifying to get accurate delta
                old_positions = dict(self._broker._positions)
                # Log the delta BEFORE mutation for audit accuracy
                for sym in set(old_positions) | set(exchange_positions):
                    old_qty = old_positions.get(sym, 0.0)
                    new_qty = exchange_positions.get(sym, 0.0)
                    if abs(old_qty - new_qty) > 1e-10:
                        logger.warning(
                            "Reconciler auto-sync: %s %.6f → %.6f (delta=%.6f)",
                            sym, old_qty, new_qty, new_qty - old_qty,
                        )
                # Now apply the sync
                self._broker._positions = dict(exchange_positions)

    def _classify_drift(self, symbol, local_qty, exchange_qty, local_cash, exchange_cash):
        """Classify the root cause of position drift."""
        delta_qty = abs(exchange_qty - local_qty)
        if delta_qty < 1e-10:
            return "none"
        if exchange_qty == 0 and local_qty != 0:
            return "missed_fill"  # Order filled on exchange but not recorded locally
        if local_qty == 0 and exchange_qty != 0:
            return "phantom_position"  # Position exists on exchange but not in local state
        if abs(delta_qty) < abs(local_qty) * 0.01:
            return "funding_adjustment"  # Small rounding from funding settlements
        return "unknown"

    def _log_reconciliation(self, symbol, local_qty, exchange_qty, drift_pct, cause, action):
        """Record reconciliation event for audit trail."""
        self._history.append({
            "timestamp": time.time(),
            "symbol": symbol,
            "local_qty": local_qty,
            "exchange_qty": exchange_qty,
            "drift_pct": drift_pct,
            "cause": cause,
            "action": action,
        })

    @property
    def reconciliation_history(self) -> List[Dict]:
        """Return the full reconciliation audit trail."""
        return list(self._history)

    # ------------------------------------------------------------------
    # Enhanced: Balance reconciliation
    # ------------------------------------------------------------------

    async def reconcile_balance(self) -> Optional[Dict]:
        """Reconcile cash/margin balance between local and exchange.

        Returns dict with drift info if mismatch found, None if clean.
        sync_balance() returns Dict[str, Any] with "cash" key (e.g., {"cash": 50000.0, "balances": {...}}).
        """
        try:
            exchange_balance = await self._broker.sync_balance()
            local_balance = getattr(self._broker, '_cash', None)
            if local_balance is None or exchange_balance is None:
                return None

            # sync_balance() returns a dict — extract the cash value
            if isinstance(exchange_balance, dict):
                ex_val = float(exchange_balance.get("cash", 0.0))
            elif isinstance(exchange_balance, (int, float)):
                ex_val = float(exchange_balance)
            else:
                logger.warning("Unexpected sync_balance return type: %s", type(exchange_balance))
                return None
            lo_val = float(local_balance) if isinstance(local_balance, (int, float)) else 0.0
            if ex_val <= 0:
                return None

            drift = abs(ex_val - lo_val) / ex_val
            if drift > 0.02:  # 2% threshold
                result = {
                    "type": "balance",
                    "exchange": ex_val,
                    "local": lo_val,
                    "drift_pct": drift,
                    "severity": "CRITICAL" if drift > 0.10 else "WARNING",
                    "timestamp": time.time(),
                }
                logger.warning("Balance mismatch: exchange=%.2f local=%.2f drift=%.1f%%",
                              ex_val, lo_val, drift * 100)
                if drift > 0.10:
                    self._halted = True
                    self._halt_reason = f"Balance mismatch: {drift:.1%}"
                return result
        except Exception as e:
            logger.warning("Balance reconciliation failed: %s", e)
        return None

    # ------------------------------------------------------------------
    # Enhanced: Drift metrics for monitoring
    # ------------------------------------------------------------------

    def drift_metrics(self, lookback: int = 100) -> Dict:
        """Aggregate drift metrics for monitoring dashboard."""
        recent = self._history[-lookback:]
        if not recent:
            return {"n_reconciles": 0, "clean_pct": 100.0}

        drifts = [r.get("drift_pct", 0.0) for r in recent]
        halts = sum(1 for r in recent if r.get("action") == "halt")
        auto_syncs = sum(1 for r in recent if r.get("action") == "auto_sync")

        return {
            "n_reconciles": len(recent),
            "clean_pct": round((1 - len([d for d in drifts if d > 0]) / max(len(recent), 1)) * 100, 1),
            "avg_drift_pct": round(float(np.mean(drifts)) * 100, 4) if drifts else 0.0,
            "max_drift_pct": round(float(max(drifts)) * 100, 4) if drifts else 0.0,
            "total_halts": halts,
            "total_auto_syncs": auto_syncs,
            "causes": {
                cause: sum(1 for r in recent if r.get("cause") == cause)
                for cause in set(r.get("cause", "unknown") for r in recent)
            },
        }

    # ------------------------------------------------------------------
    # Enhanced: Full reconciliation (positions + balance)
    # ------------------------------------------------------------------

    async def full_reconcile(self) -> Dict:
        """Run full reconciliation: positions + balance. Returns summary."""
        await self.reconcile()
        balance_result = await self.reconcile_balance()
        return {
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "balance_mismatch": balance_result,
            "metrics": self.drift_metrics(lookback=50),
        }

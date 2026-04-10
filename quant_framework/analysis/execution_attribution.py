"""Execution attribution: decompose trading costs into timing, execution, opportunity.

decision_price -> arrival_price -> execution_price

Cost = timing_cost + execution_cost + opportunity_cost
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class TradeAttribution:
    symbol: str
    side: str                  # "buy" or "sell"
    decision_price: float      # Price when signal generated
    arrival_price: float       # Price when order placed
    execution_price: float     # Actual fill price
    shares: float
    notional: float
    timing_cost_bps: float     # (arrival - decision) / decision * 10000
    execution_cost_bps: float  # (execution - arrival) / arrival * 10000
    total_cost_bps: float
    opportunity_cost_bps: float # Cost of unfilled portion

@dataclass
class ExecutionReport:
    n_trades: int
    total_timing_bps: float
    total_execution_bps: float
    total_opportunity_bps: float
    avg_cost_bps: float
    trades: List[TradeAttribution] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Execution Attribution ({self.n_trades} trades):",
            f"  Avg total cost: {self.avg_cost_bps:.1f} bps",
            f"  Timing cost:    {self.total_timing_bps:.1f} bps",
            f"  Execution cost: {self.total_execution_bps:.1f} bps",
            f"  Opportunity:    {self.total_opportunity_bps:.1f} bps",
        ]
        return "\n".join(lines)

def attribute_execution(
    trades: List[Dict],
) -> ExecutionReport:
    """Compute execution attribution for a list of trades."""
    results = []
    for t in trades:
        dp = t.get("decision_price", t.get("signal_price", 0))
        ap = t.get("arrival_price", t.get("order_price", dp))
        ep = t.get("execution_price", t.get("fill_price", ap))
        shares = t.get("shares", 0)
        side = t.get("side", "buy")

        if dp <= 0:
            continue

        sign = 1.0 if side == "buy" else -1.0
        timing_bps = sign * (ap - dp) / dp * 10000
        exec_bps = sign * (ep - ap) / max(ap, 1e-10) * 10000
        total_bps = timing_bps + exec_bps

        fill_ratio = t.get("fill_ratio", 1.0)
        opp_bps = 0.0
        if fill_ratio < 1.0:
            post_price = t.get("post_price", ep)
            missed_move = sign * (post_price - ep) / max(ep, 1e-10) * 10000
            opp_bps = missed_move * (1.0 - fill_ratio)

        results.append(TradeAttribution(
            symbol=t.get("symbol", ""), side=side,
            decision_price=dp, arrival_price=ap, execution_price=ep,
            shares=shares, notional=shares * ep,
            timing_cost_bps=timing_bps, execution_cost_bps=exec_bps,
            total_cost_bps=total_bps, opportunity_cost_bps=opp_bps,
        ))

    if not results:
        return ExecutionReport(0, 0, 0, 0, 0)

    n = len(results)
    avg_timing = np.mean([r.timing_cost_bps for r in results])
    avg_exec = np.mean([r.execution_cost_bps for r in results])
    avg_opp = np.mean([r.opportunity_cost_bps for r in results])
    avg_total = np.mean([r.total_cost_bps for r in results])

    return ExecutionReport(
        n_trades=n, total_timing_bps=avg_timing,
        total_execution_bps=avg_exec, total_opportunity_bps=avg_opp,
        avg_cost_bps=avg_total, trades=results,
    )

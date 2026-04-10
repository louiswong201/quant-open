"""Stress testing: historical scenarios and parametric shocks.

Answers: "What happens to my portfolio in a crisis?"
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ScenarioResult:
    name: str
    description: str
    portfolio_pnl_pct: float
    max_drawdown_pct: float
    worst_asset: str
    worst_asset_pnl_pct: float
    var_breach: bool
    margin_call: bool

@dataclass
class StressTestReport:
    scenarios: List[ScenarioResult]
    portfolio_weights: np.ndarray

    def summary(self) -> str:
        lines = ["Stress Test Report:"]
        for s in self.scenarios:
            flag = " ⚠️" if s.var_breach or s.margin_call else ""
            lines.append(f"  {s.name}: PnL={s.portfolio_pnl_pct:+.2f}% DD={s.max_drawdown_pct:.1f}%{flag}")
        return "\n".join(lines)

    @property
    def worst_scenario(self) -> ScenarioResult:
        return min(self.scenarios, key=lambda s: s.portfolio_pnl_pct)


# Pre-defined crypto stress scenarios
CRYPTO_SCENARIOS = {
    "flash_crash_20pct": {"description": "20% market crash in 1 bar", "market_shock": -0.20},
    "flash_crash_40pct": {"description": "40% crash (FTX-level)", "market_shock": -0.40},
    "vol_spike_3x": {"description": "Volatility triples", "vol_multiplier": 3.0},
    "funding_spike": {"description": "Funding rate 10x normal", "funding_multiplier": 10.0},
    "liquidity_drought": {"description": "90% volume drop", "volume_multiplier": 0.1},
    "correlation_one": {"description": "All assets correlate perfectly", "correlation_override": 1.0},
    "bull_reversal": {"description": "+30% then -50%", "path": [0.30, -0.50]},
}


def run_stress_test(
    weights: np.ndarray,
    asset_returns: np.ndarray,
    covariance: np.ndarray,
    asset_names: Optional[List[str]] = None,
    scenarios: Optional[Dict] = None,
    leverage: float = 1.0,
    var_limit_pct: float = 5.0,
    margin_pct: float = 10.0,
) -> StressTestReport:
    """Run stress scenarios on a portfolio."""
    N = len(weights)
    if asset_names is None:
        asset_names = [f"asset_{i}" for i in range(N)]
    if scenarios is None:
        scenarios = CRYPTO_SCENARIOS

    results = []
    for name, params in scenarios.items():
        desc = params.get("description", name)

        # Apply scenario
        if "market_shock" in params:
            shock = params["market_shock"]
            asset_pnl = np.full(N, shock)
        elif "vol_multiplier" in params:
            mult = params["vol_multiplier"]
            vols = np.sqrt(np.diag(covariance))
            asset_pnl = -mult * vols * 2.0  # 2-sigma shock at multiplied vol
        elif "path" in params:
            cumulative = 1.0
            for step in params["path"]:
                cumulative *= (1 + step)
            asset_pnl = np.full(N, cumulative - 1.0)
        elif "correlation_override" in params:
            port_vol = np.sqrt(weights @ covariance @ weights)
            asset_pnl = np.full(N, -2.0 * port_vol)
        else:
            asset_pnl = np.zeros(N)

        port_pnl = float(np.sum(weights * asset_pnl) * leverage)
        worst_idx = int(np.argmin(asset_pnl))

        results.append(ScenarioResult(
            name=name, description=desc,
            portfolio_pnl_pct=port_pnl * 100,
            max_drawdown_pct=abs(port_pnl) * 100,
            worst_asset=asset_names[worst_idx],
            worst_asset_pnl_pct=float(asset_pnl[worst_idx]) * 100,
            var_breach=abs(port_pnl * 100) > var_limit_pct,
            margin_call=abs(port_pnl * 100) > margin_pct,
        ))

    return StressTestReport(scenarios=results, portfolio_weights=weights)

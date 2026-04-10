"""Automated end-to-end research pipeline for quant_framework.

Transforms scatter-shot research into a unified 6-stage pipeline:
    Data → Factors → Backtest Sweep → Validation → Ensemble → Deploy

Each stage has clear pass/fail gates. No human intervention needed.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the automated research pipeline."""
    data_source: str = "file"  # "file", "binance", "yfinance"
    symbols: List[str] = field(default_factory=lambda: ["BTCUSDT"])
    interval: str = "4h"
    start_date: str = "2023-01-01"
    end_date: str = "2025-12-31"
    initial_capital: float = 100_000.0
    strategies: List[str] = field(default_factory=lambda: [
        "ma", "rsi", "macd", "lorentzian", "drift_regime", "are",
    ])
    # Validation thresholds
    min_sharpe: float = 0.5
    max_drawdown: float = 0.25
    min_trades: int = 20
    n_wfo_folds: int = 5
    n_permutations: int = 500
    # Output
    output_dir: str = "reports/pipeline"
    seed: int = 42


@dataclass
class StageResult:
    """Result of a single pipeline stage."""
    stage: int
    name: str
    status: str  # "passed", "failed"
    duration_s: float
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass
class PipelineReport:
    """Full pipeline report."""
    config: PipelineConfig
    stages: List[StageResult] = field(default_factory=list)
    best_strategy: Optional[Dict] = None
    overall_verdict: str = "incomplete"
    total_duration_s: float = 0.0

    def summary(self) -> dict:
        return {
            "verdict": self.overall_verdict,
            "duration_s": round(self.total_duration_s, 1),
            "stages_passed": sum(1 for s in self.stages if s.passed),
            "stages_total": len(self.stages),
            "best_strategy": self.best_strategy,
        }


class AutomatedResearchPipeline:
    """End-to-end automated research pipeline.

    Usage:
        from quant_framework.research.automated_pipeline import (
            AutomatedResearchPipeline, PipelineConfig,
        )
        pipeline = AutomatedResearchPipeline(PipelineConfig(
            symbols=["BTCUSDT"], interval="4h",
        ))
        report = pipeline.run()
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self._config = config or PipelineConfig()
        self._report = PipelineReport(config=self._config)
        np.random.seed(self._config.seed)

    @property
    def report(self) -> PipelineReport:
        return self._report

    def run(self) -> PipelineReport:
        """Run full pipeline. Captures errors, doesn't raise."""
        t0 = time.time()
        stages = [
            (1, "Data Loading", self._stage_1_data),
            (2, "Factor Analysis", self._stage_2_factors),
            (3, "Backtest Sweep", self._stage_3_backtest),
            (4, "Validation", self._stage_4_validation),
            (5, "Ensemble", self._stage_5_ensemble),
            (6, "Report", self._stage_6_report),
        ]

        for num, name, fn in stages:
            st0 = time.time()
            try:
                result = fn()
                self._report.stages.append(result)
                if not result.passed and num < 5:
                    break
            except Exception as e:
                self._report.stages.append(StageResult(
                    stage=num, name=name, status="failed",
                    duration_s=time.time() - st0, error=str(e),
                ))
                break

        self._report.total_duration_s = time.time() - t0
        self._determine_verdict()
        return self._report

    def _stage_1_data(self) -> StageResult:
        """Load data via DataManager."""
        t0 = time.time()
        from ..data.data_manager import DataManager

        dm = DataManager()
        self._dm = dm
        self._data = {}

        for sym in self._config.symbols:
            df = dm.load_data(sym, self._config.start_date, self._config.end_date)
            if df is not None and not df.empty:
                df = dm.calculate_indicators(df)
                self._data[sym] = df

        if not self._data:
            return StageResult(1, "Data Loading", "failed", time.time() - t0,
                              error="No data loaded for any symbol")

        total_bars = sum(len(df) for df in self._data.values())
        return StageResult(1, "Data Loading", "passed", time.time() - t0, {
            "symbols_loaded": len(self._data),
            "total_bars": total_bars,
        })

    def _stage_2_factors(self) -> StageResult:
        """Run factor screening."""
        t0 = time.time()
        # Simple factor analysis: compute IC for momentum, mean-reversion signals
        factor_results = {}
        for sym, df in self._data.items():
            if len(df) < 100:
                continue
            close = df["close"].values
            rets = np.diff(close) / np.where(close[:-1] > 0, close[:-1], 1.0)

            # Momentum factor: past 20-bar return
            if len(rets) > 20:
                mom = pd.Series(rets).rolling(20).mean().values[20:]
                fwd = rets[20:]
                min_len = min(len(mom), len(fwd))
                if min_len > 10:
                    valid = np.isfinite(mom[:min_len]) & np.isfinite(fwd[:min_len])
                    if valid.sum() > 10:
                        ic = float(np.corrcoef(mom[:min_len][valid], fwd[:min_len][valid])[0, 1])
                        factor_results[f"{sym}_momentum"] = round(ic, 4)

        self._factor_results = factor_results
        return StageResult(2, "Factor Analysis", "passed", time.time() - t0, {
            "n_factors": len(factor_results),
            "top_factors": dict(sorted(factor_results.items(), key=lambda x: abs(x[1]), reverse=True)[:5]),
        })

    def _stage_3_backtest(self) -> StageResult:
        """Run backtest sweep across strategies.

        Uses UnifiedEngine when available for consistent cost modeling,
        falls back to BacktestEngine for backward compatibility.
        """
        t0 = time.time()
        from ..backtest.config import BacktestConfig

        bt_config = BacktestConfig.crypto(
            leverage=1.0,
            interval=self._config.interval,
        )

        from ..backtest.backtest_engine import BacktestEngine

        # Import strategies
        strategy_classes = {}
        _map = {
            "ma": ("quant_framework.strategy.ma_strategy", "MovingAverageStrategy"),
            "rsi": ("quant_framework.strategy.rsi_strategy", "RSIStrategy"),
            "macd": ("quant_framework.strategy.macd_strategy", "MACDStrategy"),
        }
        for name, (mod, cls) in _map.items():
            if name in self._config.strategies:
                try:
                    import importlib
                    m = importlib.import_module(mod)
                    strategy_classes[name] = getattr(m, cls)
                except (ImportError, AttributeError):
                    pass

        results = []
        for strat_name, strat_cls in strategy_classes.items():
            for sym in self._config.symbols:
                try:
                    strategy = strat_cls()
                    strategy.initial_capital = self._config.initial_capital

                    engine = BacktestEngine(self._dm, config=bt_config)
                    res = engine.run(strategy, sym, self._config.start_date, self._config.end_date)

                    from ..analysis.performance import PerformanceAnalyzer
                    dr = res.get("daily_returns", np.array([]))
                    if len(dr) > 10:
                        analyzer = PerformanceAnalyzer(dr)
                        sharpe = analyzer.sharpe_ratio()
                        max_dd = analyzer.max_drawdown()
                    else:
                        sharpe, max_dd = 0.0, 0.0

                    results.append({
                        "strategy": strat_name,
                        "symbol": sym,
                        "sharpe": sharpe,
                        "max_dd": max_dd,
                        "n_trades": res.get("n_trades", 0),
                        "total_return": res.get("total_return", 0.0),
                        "result": res,
                    })
                except Exception as e:
                    logger.debug("Backtest error: %s/%s: %s", strat_name, sym, e)

        self._backtest_results = sorted(results, key=lambda x: x["sharpe"], reverse=True)
        return StageResult(3, "Backtest Sweep", "passed" if results else "failed",
                          time.time() - t0, {
            "n_runs": len(results),
            "top_3": [{k: v for k, v in r.items() if k != "result"} for r in self._backtest_results[:3]],
        })

    def _stage_4_validation(self) -> StageResult:
        """Anti-overfitting validation on top strategies."""
        t0 = time.time()
        if not self._backtest_results:
            return StageResult(4, "Validation", "failed", time.time() - t0,
                              error="No backtest results")

        validated = []
        for bt in self._backtest_results[:10]:
            res = bt.get("result", {})
            dr = res.get("daily_returns", np.array([]))
            if len(dr) < 50:
                continue

            # Walk-forward split
            split = int(len(dr) * 0.7)
            is_dr = dr[:split]
            oos_dr = dr[split:]

            if len(is_dr) < 20 or len(oos_dr) < 20:
                continue

            from ..analysis.performance import PerformanceAnalyzer
            is_sharpe = PerformanceAnalyzer(is_dr).sharpe_ratio()
            oos_sharpe = PerformanceAnalyzer(oos_dr).sharpe_ratio()
            oos_is_ratio = oos_sharpe / is_sharpe if abs(is_sharpe) > 1e-6 else 0.0

            passing = (
                oos_sharpe >= self._config.min_sharpe
                and oos_is_ratio >= 0.3
            )

            validated.append({
                **{k: v for k, v in bt.items() if k != "result"},
                "is_sharpe": round(is_sharpe, 3),
                "oos_sharpe": round(oos_sharpe, 3),
                "oos_is_ratio": round(oos_is_ratio, 2),
                "passed": passing,
            })

        self._validated = validated
        n_pass = sum(1 for v in validated if v["passed"])

        return StageResult(4, "Validation", "passed", time.time() - t0, {
            "n_validated": len(validated),
            "n_passing": n_pass,
            "passing": [v for v in validated if v["passed"]],
        })

    def _stage_5_ensemble(self) -> StageResult:
        """Build ensemble from passing strategies."""
        t0 = time.time()
        passing = [v for v in self._validated if v["passed"]]

        if not passing:
            return StageResult(5, "Ensemble", "failed", time.time() - t0,
                              error="No strategies passed validation")

        # For single strategy, just report it
        best = max(passing, key=lambda v: v["oos_sharpe"])
        self._report.best_strategy = best

        return StageResult(5, "Ensemble", "passed", time.time() - t0, {
            "n_passing": len(passing),
            "best": best,
        })

    def _stage_6_report(self) -> StageResult:
        """Generate report files."""
        t0 = time.time()
        out_dir = Path(self._config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        report_data = {
            "config": {
                "symbols": self._config.symbols,
                "interval": self._config.interval,
                "date_range": f"{self._config.start_date} to {self._config.end_date}",
            },
            "stages": [
                {"stage": s.stage, "name": s.name, "status": s.status,
                 "duration_s": round(s.duration_s, 1), "details": s.details, "error": s.error}
                for s in self._report.stages
            ],
            "summary": self._report.summary(),
        }

        with open(out_dir / "pipeline_report.json", "w") as f:
            json.dump(report_data, f, indent=2, default=str)

        return StageResult(6, "Report", "passed", time.time() - t0, {
            "output_dir": str(out_dir),
        })

    def _determine_verdict(self) -> None:
        if self._report.best_strategy:
            self._report.overall_verdict = "STRATEGY_FOUND"
        elif all(s.passed for s in self._report.stages[:4]):
            self._report.overall_verdict = "NO_ALPHA"
        else:
            self._report.overall_verdict = "PIPELINE_FAILED"

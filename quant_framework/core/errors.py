"""Structured exception hierarchy for quant_framework.

All framework-specific exceptions inherit from QuantFrameworkError so
callers can catch a single base class or target specific failure modes.
"""

from __future__ import annotations


class QuantFrameworkError(Exception):
    """Root exception for the quant framework."""


class ConfigError(QuantFrameworkError):
    """Invalid or inconsistent configuration (missing fields, bad ranges)."""


class DataError(QuantFrameworkError):
    """Data integrity problems: gaps, NaN, stale, frequency mismatch."""


class RiskBreachError(QuantFrameworkError):
    """A risk check blocked the trade.

    Attributes:
        rule:     Name of the risk check that fired.
        details:  Human-readable explanation.
        severity: "CRITICAL" | "WARNING".
    """

    def __init__(self, rule: str, details: str, severity: str = "CRITICAL") -> None:
        self.rule = rule
        self.details = details
        self.severity = severity
        super().__init__(f"[{severity}] {rule}: {details}")


class OrderError(QuantFrameworkError):
    """Order submission / fill / cancel failure."""


class CalibrationError(QuantFrameworkError):
    """Numerical calibration failed (covariance ill-conditioned, optimizer diverged)."""


class BacktestError(QuantFrameworkError):
    """Backtest engine error (kernel mismatch, missing data columns)."""


class LiveTradingError(QuantFrameworkError):
    """Live trading loop failure (connection lost, reconciliation mismatch)."""

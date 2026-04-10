"""Structured JSON logging for production quant systems.

Provides a JSON formatter that outputs machine-parseable log records
with trace IDs for correlating trades -> fills -> P&L.

Usage:
    from quant_framework.core.structured_logging import setup_structured_logging
    setup_structured_logging(level="INFO")

    logger = logging.getLogger("my_module")
    logger.info("order_submitted", extra={"symbol": "BTC", "qty": 1.5, "trace_id": "abc123"})
"""

from __future__ import annotations
import json
import logging
import time
import uuid
from typing import Optional


class JSONFormatter(logging.Formatter):
    """Format log records as single-line JSON for machine parsing."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Include extra fields (trace_id, symbol, qty, etc.)
        for key in ("trace_id", "symbol", "qty", "price", "side", "order_id",
                     "nav", "pnl", "sharpe", "drawdown", "latency_ms",
                     "bar_index", "strategy", "reason", "error"):
            val = getattr(record, key, None)
            if val is not None:
                log_data[key] = val

        if record.exc_info and record.exc_info[1]:
            log_data["exception"] = str(record.exc_info[1])

        return json.dumps(log_data, default=str)


def setup_structured_logging(
    level: str = "INFO",
    json_output: bool = True,
    log_file: Optional[str] = None,
):
    """Configure root logger for structured JSON output.

    Parameters
    ----------
    level : str
        Logging level.
    json_output : bool
        If True, use JSON formatter. If False, use standard format.
    log_file : str, optional
        If provided, also write logs to this file.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root.handlers.clear()

    formatter = JSONFormatter() if json_output else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    # File handler
    if log_file:
        from pathlib import Path
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        root.addHandler(fh)


def generate_trace_id() -> str:
    """Generate a short trace ID for correlating related log entries."""
    return uuid.uuid4().hex[:12]

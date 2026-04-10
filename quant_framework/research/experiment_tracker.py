"""Lightweight experiment tracking for quant research (SQLite-based).

Tracks every backtest/validation run with strategy, params, metrics,
enabling comparison across experiments without external MLflow dependency.
"""

from __future__ import annotations
import json
import logging
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

class ExperimentTracker:
    """SQLite-based experiment tracker for reproducible research."""

    def __init__(self, db_path: str = "reports/experiments.db"):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                run_id TEXT PRIMARY KEY,
                timestamp REAL NOT NULL,
                strategy TEXT NOT NULL,
                symbol TEXT,
                params TEXT,
                metrics TEXT,
                tags TEXT,
                notes TEXT,
                data_hash TEXT,
                interval TEXT,
                data_start TEXT,
                data_end TEXT,
                n_bars INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_exp_strategy ON experiments(strategy);
            CREATE INDEX IF NOT EXISTS idx_exp_symbol ON experiments(symbol);
            CREATE INDEX IF NOT EXISTS idx_exp_ts ON experiments(timestamp);
            CREATE INDEX IF NOT EXISTS idx_exp_data_hash ON experiments(data_hash);
        """)
        self._conn.commit()

    def log_run(
        self,
        strategy: str,
        params: dict,
        metrics: dict,
        symbol: str = "",
        tags: Optional[List[str]] = None,
        notes: str = "",
        data_hash: str = "",
        interval: str = "",
        data_start: str = "",
        data_end: str = "",
        n_bars: int = 0,
    ) -> str:
        """Log a single experiment run. Returns run_id.

        Args:
            data_hash: SHA256 hash of input data for reproducibility tracking.
                Same params + different data_hash = different experiment.
            interval: Bar interval (e.g. '1h', '4h', '1d').
            data_start/data_end: Date range of input data.
            n_bars: Number of bars in the dataset.
        """
        run_id = str(uuid.uuid4())[:12]
        self._conn.execute(
            "INSERT INTO experiments "
            "(run_id, timestamp, strategy, symbol, params, metrics, tags, notes, "
            " data_hash, interval, data_start, data_end, n_bars) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, time.time(), strategy, symbol,
                json.dumps(params, default=str),
                json.dumps(metrics, default=str),
                json.dumps(tags or []),
                notes,
                data_hash, interval, data_start, data_end, n_bars,
            ),
        )
        self._conn.commit()
        logger.debug("Logged experiment %s: %s/%s (data_hash=%s)", run_id, strategy, symbol, data_hash[:8] if data_hash else "none")
        return run_id

    @staticmethod
    def compute_data_hash(data) -> str:
        """Compute a SHA256 hash of input data for reproducibility.

        Accepts numpy array, pandas DataFrame, or bytes.
        """
        import hashlib
        import numpy as np
        if hasattr(data, 'values'):
            # pandas DataFrame/Series
            raw = data.values.tobytes()
        elif isinstance(data, np.ndarray):
            raw = data.tobytes()
        elif isinstance(data, bytes):
            raw = data
        else:
            raw = str(data).encode()
        return hashlib.sha256(raw).hexdigest()

    def get_run(self, run_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM experiments WHERE run_id = ?", (run_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def compare_runs(self, run_ids: List[str]) -> List[dict]:
        placeholders = ",".join("?" * len(run_ids))
        rows = self._conn.execute(
            f"SELECT * FROM experiments WHERE run_id IN ({placeholders})", run_ids
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def best_by_metric(self, metric_key: str, top_k: int = 10, strategy: str = "") -> List[dict]:
        """Find runs with highest value for a metric key."""
        if strategy:
            rows = self._conn.execute(
                "SELECT * FROM experiments WHERE strategy = ? ORDER BY timestamp DESC LIMIT 1000",
                (strategy,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM experiments ORDER BY timestamp DESC LIMIT 1000"
            ).fetchall()

        results = []
        for r in rows:
            d = self._row_to_dict(r)
            metrics = d.get("metrics", {})
            if metric_key in metrics:
                d["_sort_val"] = float(metrics[metric_key])
                results.append(d)

        results.sort(key=lambda x: x["_sort_val"], reverse=True)
        return results[:top_k]

    def list_runs(self, strategy: str = "", symbol: str = "", limit: int = 50) -> List[dict]:
        query = "SELECT * FROM experiments WHERE 1=1"
        params = []
        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _row_to_dict(self, row) -> dict:
        d = {
            "run_id": row[0],
            "timestamp": row[1],
            "strategy": row[2],
            "symbol": row[3],
            "params": json.loads(row[4]) if row[4] else {},
            "metrics": json.loads(row[5]) if row[5] else {},
            "tags": json.loads(row[6]) if row[6] else [],
            "notes": row[7] or "",
        }
        # New fields (may not exist in old DB schema)
        if len(row) > 8:
            d["data_hash"] = row[8] or ""
            d["interval"] = row[9] or ""
            d["data_start"] = row[10] or ""
            d["data_end"] = row[11] or ""
            d["n_bars"] = row[12] or 0
        return d

    def close(self):
        self._conn.close()

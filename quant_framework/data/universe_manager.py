"""Universe management: time-varying asset membership.

Prevents survivorship bias by tracking which assets were tradeable at each date.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
import pandas as pd

logger = logging.getLogger(__name__)


def naive_utc(ts) -> pd.Timestamp:
    """Timestamp as naive UTC, so tz-aware bar dates compare with naive event dates."""
    ts = pd.Timestamp(ts)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tz is not None else ts


@dataclass
class UniverseEvent:
    date: pd.Timestamp
    symbol: str
    event_type: str  # "add", "remove", "delist", "halt"
    reason: str = ""

    def __post_init__(self):
        self.date = naive_utc(self.date)

class UniverseManager:
    """Track which assets are in the tradeable universe at any point in time."""

    def __init__(self):
        self._events: List[UniverseEvent] = []
        self._initial_members: Set[str] = set()

    def set_initial_universe(self, symbols: List[str], as_of: pd.Timestamp) -> None:
        self._initial_members = set(symbols)
        for sym in symbols:
            self._events.append(UniverseEvent(as_of, sym, "add", "initial"))

    def add_symbol(self, symbol: str, date: pd.Timestamp, reason: str = "") -> None:
        self._events.append(UniverseEvent(date, symbol, "add", reason))

    def remove_symbol(self, symbol: str, date: pd.Timestamp, reason: str = "") -> None:
        self._events.append(UniverseEvent(date, symbol, "remove", reason))

    def delist_symbol(self, symbol: str, date: pd.Timestamp, reason: str = "") -> None:
        self._events.append(UniverseEvent(date, symbol, "delist", reason))

    def get_universe(self, as_of: pd.Timestamp) -> List[str]:
        """Get tradeable symbols as of a specific date."""
        as_of = naive_utc(as_of)
        members = set()
        sorted_events = sorted(self._events, key=lambda e: e.date)
        for event in sorted_events:
            if event.date > as_of:
                break
            if event.event_type == "add":
                members.add(event.symbol)
            elif event.event_type in ("remove", "delist"):
                members.discard(event.symbol)
        return sorted(members)

    def get_delistings(self, start: pd.Timestamp, end: pd.Timestamp) -> List[UniverseEvent]:
        start, end = naive_utc(start), naive_utc(end)
        return [e for e in self._events if e.event_type == "delist" and start <= e.date <= end]

    def survivorship_check(self, symbols: List[str], backtest_end: pd.Timestamp) -> List[str]:
        """Flag symbols that were delisted before backtest end."""
        backtest_end = naive_utc(backtest_end)
        flagged = []
        for sym in symbols:
            delistings = [e for e in self._events if e.symbol == sym and e.event_type == "delist"]
            for d in delistings:
                if d.date <= backtest_end:
                    flagged.append(sym)
        return flagged

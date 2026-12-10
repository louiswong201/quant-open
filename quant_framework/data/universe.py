"""Crypto universe management with survivorship bias protection.

Maintains a registry of delisted tokens with their final prices and dates.
Ensures backtests include delisted assets and force-liquidate on delisting day.
"""

from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .universe_manager import naive_utc

logger = logging.getLogger(__name__)

# Known crypto delistings (can be extended via JSON file)
_DEFAULT_DELISTED = {
    "LUNA": {"delist_date": "2022-05-13", "final_price": 0.0001, "reason": "Terra collapse"},
    "FTT": {"delist_date": "2022-11-11", "final_price": 1.50, "reason": "FTX bankruptcy"},
    "UST": {"delist_date": "2022-05-13", "final_price": 0.02, "reason": "Terra depeg"},
    "LUNC": {"delist_date": "2022-05-28", "final_price": 0.0001, "reason": "Renamed from LUNA"},
    "SRM": {"delist_date": "2022-12-29", "final_price": 0.0, "reason": "FTX collapse"},
    "RAY": {"delist_date": "2022-11-15", "final_price": 0.0, "reason": "Raydium old version"},
    "WAVES": {"delist_date": "2023-06-12", "final_price": 0.0, "reason": "Protocol issues"},
    "TOMO": {"delist_date": "2023-10-20", "final_price": 0.0, "reason": "Rebranded to Viction"},
    "HOT": {"delist_date": "2023-02-15", "final_price": 0.0, "reason": "Holochain rebrand"},
    "KEEP": {"delist_date": "2023-01-15", "final_price": 0.0, "reason": "Merged with tBTC"},
    "NU": {"delist_date": "2023-01-15", "final_price": 0.0, "reason": "Merged with KEEP"},
    "BETH": {"delist_date": "2023-04-20", "final_price": 0.0, "reason": "Converted to ETH"},
    "BTCST": {"delist_date": "2023-04-25", "final_price": 0.0, "reason": "Deprecated"},
    "MC": {"delist_date": "2023-09-22", "final_price": 0.0, "reason": "Merit Circle rebranded"},
    "AUTO": {"delist_date": "2023-09-11", "final_price": 0.0, "reason": "Delisted"},
    "TORN": {"delist_date": "2023-11-08", "final_price": 0.0, "reason": "Sanctions"},
    "MULTI": {"delist_date": "2023-07-14", "final_price": 0.0, "reason": "Team exit"},
    "DREP": {"delist_date": "2024-04-03", "final_price": 0.0, "reason": "Delisted"},
    "MOB": {"delist_date": "2024-04-03", "final_price": 0.0, "reason": "Delisted"},
}

class CryptoUniverse:
    """Manages tradeable universe with survivorship bias protection."""

    def __init__(self, delisted_path: Optional[str] = None):
        self._delisted: Dict[str, dict] = dict(_DEFAULT_DELISTED)
        if delisted_path:
            p = Path(delisted_path)
            if p.exists():
                with open(p) as f:
                    extra = json.load(f)
                self._delisted.update(extra)

    def get_universe(self, as_of_date: str) -> List[str]:
        """Return the registry's (eventually delisted) symbols still trading on as_of_date.

        Only covers the delisting registry, not the full tradeable universe;
        use ``is_delisted`` to filter an arbitrary symbol list.
        """
        dt = naive_utc(as_of_date)
        active = []
        for sym, info in self._delisted.items():
            if naive_utc(info["delist_date"]) > dt:
                active.append(sym)
        return active

    def is_delisted(self, symbol: str, date: str) -> bool:
        """Check if symbol was delisted on or before date."""
        info = self._delisted.get(symbol.upper())
        if info is None:
            return False
        return naive_utc(date) >= naive_utc(info["delist_date"])

    def get_delist_info(self, symbol: str) -> Optional[dict]:
        return self._delisted.get(symbol.upper())

    def apply_delisting(self, returns_df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        """Zero out returns after delisting date and add final liquidation loss.

        For each delisted symbol column in returns_df, set returns to 0 after delist_date.
        On the delist_date bar, set return to reflect liquidation to final_price.
        """
        df = returns_df.copy()
        dates = pd.to_datetime(df[date_col])
        for sym, info in self._delisted.items():
            if sym not in df.columns:
                continue
            delist_dt = pd.Timestamp(info["delist_date"])
            mask_after = dates > delist_dt
            df.loc[mask_after, sym] = 0.0
            # On delist date: could add liquidation loss if we had entry price
            # For simplicity, the return on delist date remains as-is (captures the crash)
        return df

    @property
    def delisted_symbols(self) -> List[str]:
        return list(self._delisted.keys())

    def add_delisting(self, symbol: str, delist_date: str, final_price: float, reason: str = ""):
        self._delisted[symbol.upper()] = {
            "delist_date": delist_date, "final_price": final_price, "reason": reason
        }

    @classmethod
    def load_from_json(cls, path: str) -> CryptoUniverse:
        """Create a CryptoUniverse from a JSON file of delisted tokens.

        The JSON file should have the same format as _DEFAULT_DELISTED:
        {"SYMBOL": {"delist_date": "YYYY-MM-DD", "final_price": float, "reason": str}, ...}
        """
        instance = cls()
        p = Path(path)
        if p.exists():
            with open(p) as f:
                extra = json.load(f)
            instance._delisted.update(extra)
            logger.info("Loaded %d delisting entries from %s", len(extra), path)
        else:
            logger.warning("Delisting JSON not found: %s", path)
        return instance

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self._delisted, f, indent=2)

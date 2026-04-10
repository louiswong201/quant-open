"""Cost models for accurate P&L simulation.

CRITICAL: Cost model accuracy directly determines backtest fidelity.
Understating costs by even 1-2bps annualizes to 3-6% drag at daily freq.

Sources:
  - Binance fee schedule: https://www.binance.com/en/fee/trading
  - IBKR fee schedule: https://www.interactivebrokers.com/en/pricing/commissions-stocks.php
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional


class CostModel(ABC):
    """Base cost model — all concrete models must implement commission + holding_cost."""

    @abstractmethod
    def commission(
        self,
        side: str,
        notional: float,
        is_maker: bool = False,
        shares: float = 0.0,
    ) -> float:
        """Transaction cost for a single trade (always positive)."""
        ...

    @abstractmethod
    def holding_cost(
        self,
        position_notional: float,
        funding_rate: float = 0.0,
        direction: str = "long",
    ) -> float:
        """Per-period holding cost (funding for crypto, margin interest for equities).

        Returns SIGNED value: positive = cost to holder, negative = payment to holder.
        For crypto shorts when funding_rate > 0, shorts RECEIVE funding.
        """
        ...

    def total_round_trip_cost(
        self,
        notional: float,
        holding_periods: int = 1,
        funding_rate: float = 0.0,
        direction: str = "long",
        is_maker: bool = False,
        shares: float = 0.0,
    ) -> float:
        """Total cost for a complete round-trip trade (open + hold + close).

        Useful for break-even analysis: strategy must generate alpha > this cost.
        """
        open_cost = self.commission("buy" if direction == "long" else "sell",
                                     notional, is_maker, shares)
        close_cost = self.commission("sell" if direction == "long" else "buy",
                                      notional, is_maker, shares)
        hold_cost = sum(
            self.holding_cost(notional, funding_rate, direction)
            for _ in range(holding_periods)
        )
        return open_cost + close_cost + hold_cost


class CryptoFuturesCost(CostModel):
    """Binance USDT-M Futures cost model.

    Fee schedule (as of 2024, VIP0):
      - Maker: 0.0200% (2.0 bps)
      - Taker: 0.0500% (5.0 bps)  ← NOTE: NOT 4bps. 5bps is correct for VIP0.
      - With BNB discount (10% off): Maker 0.018%, Taker 0.045%

    Funding: settled every 8 hours (00:00, 08:00, 16:00 UTC).
      - Long pays short when rate > 0 (contango / bullish market)
      - Short pays long when rate < 0 (backwardation)
      - Typical range: -0.03% to +0.03% per 8h settlement
      - Extreme: up to 0.75% per settlement in euphoria/panic
    """

    # Binance VIP0 rates (2024) — conservative, no BNB discount
    MAKER_RATE: float = 0.0002    # 2.0 bps
    TAKER_RATE: float = 0.0005    # 5.0 bps (CORRECTED from 4bps)

    FUNDING_SETTLEMENTS_PER_DAY: int = 3  # Every 8 hours

    def __init__(
        self,
        maker_rate: Optional[float] = None,
        taker_rate: Optional[float] = None,
        bnb_discount: bool = False,
    ):
        base_maker = maker_rate if maker_rate is not None else self.MAKER_RATE
        base_taker = taker_rate if taker_rate is not None else self.TAKER_RATE
        self._maker_rate = base_maker * (0.90 if bnb_discount else 1.0)
        self._taker_rate = base_taker * (0.90 if bnb_discount else 1.0)

    def commission(
        self,
        side: str,
        notional: float,
        is_maker: bool = False,
        shares: float = 0.0,
    ) -> float:
        rate = self._maker_rate if is_maker else self._taker_rate
        return abs(notional) * rate

    def holding_cost(
        self,
        position_notional: float,
        funding_rate: float = 0.0,
        direction: str = "long",
    ) -> float:
        """Funding cost per settlement period.

        SIGNED: positive = cost to holder, negative = payment to holder.
        Long pays when rate > 0; short receives when rate > 0.
        """
        if direction == "long":
            return abs(position_notional) * funding_rate
        return -abs(position_notional) * funding_rate

    def daily_funding_cost(
        self,
        position_notional: float,
        funding_rate_per_settlement: float,
        direction: str = "long",
    ) -> float:
        """Total daily funding cost (3 settlements per day)."""
        per_settlement = self.holding_cost(position_notional,
                                            funding_rate_per_settlement,
                                            direction)
        return per_settlement * self.FUNDING_SETTLEMENTS_PER_DAY


class CryptoSpotCost(CostModel):
    """Binance Spot cost model. No funding, no leverage."""

    MAKER_RATE: float = 0.0010   # 10 bps (spot is more expensive)
    TAKER_RATE: float = 0.0010

    def __init__(
        self,
        maker_rate: Optional[float] = None,
        taker_rate: Optional[float] = None,
    ):
        self._maker_rate = maker_rate if maker_rate is not None else self.MAKER_RATE
        self._taker_rate = taker_rate if taker_rate is not None else self.TAKER_RATE

    def commission(
        self,
        side: str,
        notional: float,
        is_maker: bool = False,
        shares: float = 0.0,
    ) -> float:
        rate = self._maker_rate if is_maker else self._taker_rate
        return abs(notional) * rate

    def holding_cost(
        self,
        position_notional: float,
        funding_rate: float = 0.0,
        direction: str = "long",
    ) -> float:
        # Spot has no funding cost
        return 0.0


class USEquityCost(CostModel):
    """IBKR Fixed pricing: $0.005/share, min $1, max 1% of trade value.

    Margin interest: Fed Funds + 1.5% (benchmark rate).
    Short borrow: varies by availability (general collateral ~1-3%, hard-to-borrow up to 100%+).
    """

    PER_SHARE: float = 0.005
    MIN_COMMISSION: float = 1.0
    MAX_COMMISSION_PCT: float = 0.01  # 1% of trade value cap

    def __init__(
        self,
        margin_interest_rate: float = 0.0583,
        default_borrow_rate: float = 0.05,
        leverage: float = 1.0,
    ):
        self._margin_rate = margin_interest_rate
        self._borrow_rate = default_borrow_rate
        self._leverage = leverage

    def commission(
        self,
        side: str,
        notional: float,
        is_maker: bool = False,
        shares: float = 0.0,
    ) -> float:
        raw = max(self.MIN_COMMISSION, shares * self.PER_SHARE)
        # IBKR caps commission at 1% of trade value
        cap = abs(notional) * self.MAX_COMMISSION_PCT
        return min(raw, cap) if cap > 0 else raw

    def holding_cost(
        self,
        position_notional: float,
        funding_rate: float = 0.0,
        direction: str = "long",
        borrowed_amount: Optional[float] = None,
        borrow_rate: Optional[float] = None,
    ) -> float:
        """Daily holding cost.

        Long: margin interest ONLY on borrowed portion (notional - equity).
              With leverage=1 (no margin), borrowed_amount=0, cost=0.
        Short: borrow cost on full market value of short position.
        """
        if direction == "long":
            # Only pay interest on the BORROWED portion
            if borrowed_amount is not None:
                amt = borrowed_amount
            elif self._leverage > 1.0:
                # Borrowed = notional - (notional / leverage) = notional * (1 - 1/leverage)
                amt = abs(position_notional) * (1.0 - 1.0 / self._leverage)
            else:
                amt = 0.0  # No leverage = no borrowing = no interest
            return self.holding_cost_long(amt)
        return self.holding_cost_short(abs(position_notional), borrow_rate)

    def holding_cost_long(
        self, borrowed_amount: float, annual_rate: Optional[float] = None
    ) -> float:
        rate = annual_rate if annual_rate is not None else self._margin_rate
        return borrowed_amount * rate / 365

    def holding_cost_short(
        self, market_value: float, borrow_rate: Optional[float] = None
    ) -> float:
        rate = borrow_rate if borrow_rate is not None else self._borrow_rate
        return market_value * rate / 365

    def settlement_delay_days(self) -> int:
        return 1  # T+1 for US equities (changed from T+2 in May 2024)

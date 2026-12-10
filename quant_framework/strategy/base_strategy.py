"""
策略基类
所有交易策略都应该继承这个基类
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
import pandas as pd

if TYPE_CHECKING:
    from ..data.rag_context import RagContextProvider

DEFAULT_CAPITAL_FRACTION = 0.95


class BaseStrategy(ABC):
    """策略基类。

    职责：根据市场数据生成交易信号（buy/sell/hold）。
    不负责：仓位管理、资金管理、下单执行——这些由引擎处理。

    positions/cash/portfolio_value 由引擎在每个bar同步过来，策略可以读取
    （比如判断当前是否持仓），但不应该直接修改。
    """

    def __init__(
        self,
        name: str,
        initial_capital: float = 1000000,
        rag_provider: Optional["RagContextProvider"] = None,
        capital_fraction: float = DEFAULT_CAPITAL_FRACTION,
    ):
        self.name = name
        self.initial_capital = initial_capital
        self.rag_provider = rag_provider
        self._capital_fraction = capital_fraction

        # 以下字段由引擎同步，策略只读。不要直接修改。
        self.positions: Dict[str, Union[int, float]] = {}
        self.cash: float = initial_capital
        self.portfolio_value: float = initial_capital

    @property
    def min_lookback(self) -> int:
        return getattr(self, "_min_lookback", 1)

    @property
    def fast_columns(self) -> Tuple[str, ...]:
        return ()

    @abstractmethod
    def on_bar(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Union[Dict, List[Dict]]:
        """生成交易信号。

        返回: {"action": "buy"|"sell"|"hold", "symbol": str}
        不需要返回shares——引擎负责position sizing。
        如果返回了shares，引擎会使用（向后兼容）。
        """
        pass

    def on_bar_fast(
        self,
        data_arrays: Dict[str, Any],
        i: int,
        current_date: pd.Timestamp,
        current_prices: Optional[Dict[str, float]] = None,
    ) -> Optional[Union[Dict, List[Dict]]]:
        return None

    def on_bar_fast_multi(
        self,
        data_arrays_by_symbol: Dict[str, Dict[str, Any]],
        i: int,
        current_date: pd.Timestamp,
        current_prices: Dict[str, float],
    ) -> Optional[Union[Dict, List[Dict]]]:
        return None

    def get_rag_context(
        self,
        query: str,
        symbol: Optional[str] = None,
        top_k: int = 5,
        max_chars: int = 4000,
        as_of_date: Optional[pd.Timestamp] = None,
    ) -> str:
        """RAG 上下文：只返回 as_of_date 之前发布的文档。

        传入当前 bar 的 current_date。若本次调用和 provider（bind_as_of）都没有
        as-of 日期则抛出 ValueError——不加过滤的检索在回测里会读到未来的文档。
        """
        if self.rag_provider is None:
            return ""
        if as_of_date is None and getattr(self.rag_provider, "as_of_date", None) is None:
            raise ValueError(
                "get_rag_context needs as_of_date (the current bar date) or a provider "
                "bound with bind_as_of(); an unfiltered search leaks future documents"
            )
        dt = as_of_date.to_pydatetime() if hasattr(as_of_date, "to_pydatetime") else as_of_date
        return self.rag_provider.get_context(
            query=query, symbol=symbol, top_k=top_k,
            max_chars=max_chars, as_of_date=dt,
        )

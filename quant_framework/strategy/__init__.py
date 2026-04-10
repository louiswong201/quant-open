"""Strategy module (策略模块)."""

from .adaptive_regime_ensemble import AdaptiveRegimeEnsemble
from .base_strategy import BaseStrategy
from .drift_regime_strategy import DriftRegimeStrategy
from .kama_strategy import KAMAStrategy
from .lorentzian_strategy import LorentzianClassificationStrategy
from .ma_strategy import MovingAverageStrategy
from .macd_strategy import MACDStrategy
from .mesa_strategy import MESAStrategy
from .microstructure_momentum import MicrostructureMomentum
from .momentum_breakout_strategy import MomentumBreakoutStrategy
from .rsi_strategy import RSIStrategy
from .zscore_reversion_strategy import ZScoreReversionStrategy
from .cross_sectional import CrossSectionalMomentum

__all__ = [
    "BaseStrategy",
    "AdaptiveRegimeEnsemble",
    "CrossSectionalMomentum",
    "MicrostructureMomentum",
    "MovingAverageStrategy",
    "RSIStrategy",
    "MACDStrategy",
    "DriftRegimeStrategy",
    "ZScoreReversionStrategy",
    "MomentumBreakoutStrategy",
    "KAMAStrategy",
    "MESAStrategy",
    "LorentzianClassificationStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
    "list_strategies",
]

# ---------------------------------------------------------------------------
# Strategy Registry — canonical name → class mapping
# ---------------------------------------------------------------------------
STRATEGY_REGISTRY = {
    "MA": MovingAverageStrategy,
    "RSI": RSIStrategy,
    "MACD": MACDStrategy,
    "DriftRegime": DriftRegimeStrategy,
    "ZScore": ZScoreReversionStrategy,
    "MomentumBreakout": MomentumBreakoutStrategy,
    "KAMA": KAMAStrategy,
    "MESA": MESAStrategy,
    "Lorentzian": LorentzianClassificationStrategy,
    "MicrostructureMomentum": MicrostructureMomentum,
    "AdaptiveRegimeEnsemble": AdaptiveRegimeEnsemble,
    "CrossSectional": CrossSectionalMomentum,
}


def get_strategy(name: str, **kwargs):
    """Instantiate a strategy by registry name (按注册名实例化策略)."""
    cls = STRATEGY_REGISTRY.get(name)
    if not cls:
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY.keys())}"
        )
    return cls(**kwargs)


def list_strategies():
    """Return list of registered strategy names (返回已注册策略名列表)."""
    return list(STRATEGY_REGISTRY.keys())

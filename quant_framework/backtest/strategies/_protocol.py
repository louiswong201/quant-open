"""Strategy protocol — defines the contract for signal functions."""

from typing import Callable, List, NamedTuple, Optional, Tuple


class Param(NamedTuple):
    """Parameter definition for a strategy."""
    name: str
    default: float
    scan_range: Optional[list] = None  # None = not scannable


class SignalSpec(NamedTuple):
    """Metadata for a registered strategy."""
    name: str
    params: List[Param]
    is_rust: bool = False       # True = Rust impl exists in trait registry
    is_njit: bool = False       # True = Numba-compiled (legacy)
    indicator_deps: frozenset = frozenset()

    @property
    def default_params(self) -> tuple:
        return tuple(p.default for p in self.params)

    @property
    def param_names(self) -> tuple:
        return tuple(p.name for p in self.params)

    def build_param_grid(self) -> List[Tuple]:
        """Build parameter grid from scan ranges."""
        import itertools
        ranges = []
        for p in self.params:
            if p.scan_range is not None:
                ranges.append(list(p.scan_range))
            else:
                ranges.append([p.default])
        return list(itertools.product(*ranges))

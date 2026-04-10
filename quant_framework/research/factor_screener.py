"""Automated factor screening: IC, ICIR, turnover, orthogonality.

Given a matrix of factors and forward returns, ranks factors by
information content and selects the best orthogonal subset.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)

@dataclass
class FactorReport:
    """Report for a single factor."""
    name: str
    ic_mean: float
    ic_std: float
    icir: float
    turnover: float  # avg abs change in factor ranks per bar
    n_obs: int
    selected: bool = False

@dataclass
class ScreeningResult:
    """Result of factor screening."""
    factors: List[FactorReport]
    selected_names: List[str]
    correlation_matrix: Optional[np.ndarray] = None

class FactorScreener:
    """Screen and rank factors by IC/ICIR, select orthogonal subset."""

    def __init__(
        self,
        min_ic: float = 0.02,
        min_icir: float = 0.5,
        max_correlation: float = 0.7,
        min_observations: int = 100,
    ):
        self._min_ic = min_ic
        self._min_icir = min_icir
        self._max_corr = max_correlation
        self._min_obs = min_observations

    def screen(
        self,
        factors: Dict[str, np.ndarray],
        forward_returns: np.ndarray,
        max_select: int = 10,
    ) -> ScreeningResult:
        """Screen factors and select best orthogonal subset.

        Parameters
        ----------
        factors : dict
            {factor_name: (T,) or (T, N) array of factor values}
        forward_returns : np.ndarray
            (T,) or (T, N) array of next-period returns
        max_select : int
            Maximum factors to select
        """
        reports = []
        valid_factors = {}

        for name, f_arr in factors.items():
            f = np.asarray(f_arr, dtype=np.float64).ravel()
            r = np.asarray(forward_returns, dtype=np.float64).ravel()

            # Align lengths
            min_len = min(len(f), len(r))
            f, r = f[:min_len], r[:min_len]

            # Filter valid observations
            valid = np.isfinite(f) & np.isfinite(r)
            n_valid = int(valid.sum())

            if n_valid < self._min_obs:
                reports.append(FactorReport(name=name, ic_mean=0, ic_std=0, icir=0, turnover=0, n_obs=n_valid))
                continue

            f_v, r_v = f[valid], r[valid]

            # Rolling IC (window=63)
            w = min(63, n_valid // 3)
            ics = []
            for t in range(w, n_valid):
                ic, _ = spearmanr(f_v[t-w:t], r_v[t-w:t])
                if np.isfinite(ic):
                    ics.append(ic)

            if len(ics) < 5:
                reports.append(FactorReport(name=name, ic_mean=0, ic_std=0, icir=0, turnover=0, n_obs=n_valid))
                continue

            ic_arr = np.array(ics)
            ic_mean = float(ic_arr.mean())
            ic_std = float(ic_arr.std(ddof=1))
            icir = ic_mean / ic_std if ic_std > 1e-10 else 0.0

            # Turnover: avg absolute rank change
            ranks = np.argsort(np.argsort(f_v))  # rank from 0 to n-1
            if len(ranks) > 1:
                turnover = float(np.abs(np.diff(ranks)).mean()) / max(len(ranks), 1)
            else:
                turnover = 0.0

            report = FactorReport(
                name=name, ic_mean=round(ic_mean, 6), ic_std=round(ic_std, 6),
                icir=round(icir, 4), turnover=round(turnover, 6), n_obs=n_valid,
            )
            reports.append(report)

            if abs(ic_mean) >= self._min_ic and abs(icir) >= self._min_icir:
                valid_factors[name] = f

        # Greedy orthogonal selection
        selected = self._select_orthogonal(valid_factors, forward_returns, max_select)

        for r in reports:
            r.selected = r.name in selected

        # Correlation matrix of selected factors
        corr_mat = None
        if len(selected) >= 2:
            sel_arrays = [valid_factors[n].ravel() for n in selected]
            min_len = min(len(a) for a in sel_arrays)
            mat = np.column_stack([a[:min_len] for a in sel_arrays])
            valid_rows = np.all(np.isfinite(mat), axis=1)
            if valid_rows.sum() > 10:
                corr_mat = np.corrcoef(mat[valid_rows].T)

        return ScreeningResult(
            factors=sorted(reports, key=lambda x: abs(x.icir), reverse=True),
            selected_names=selected,
            correlation_matrix=corr_mat,
        )

    def _select_orthogonal(
        self, valid_factors: Dict[str, np.ndarray], forward_returns: np.ndarray, max_k: int
    ) -> List[str]:
        """Greedy selection: pick highest ICIR, then add uncorrelated factors."""
        if not valid_factors:
            return []

        # Sort by absolute ICIR
        r = np.asarray(forward_returns).ravel()
        scored = []
        for name, f in valid_factors.items():
            f_flat = f.ravel()
            min_len = min(len(f_flat), len(r))
            valid = np.isfinite(f_flat[:min_len]) & np.isfinite(r[:min_len])
            if valid.sum() < 20:
                continue
            ic, _ = spearmanr(f_flat[:min_len][valid], r[:min_len][valid])
            scored.append((name, abs(ic) if np.isfinite(ic) else 0.0))

        scored.sort(key=lambda x: x[1], reverse=True)

        selected = []
        for name, _ in scored:
            if len(selected) >= max_k:
                break
            # Check correlation with already selected
            f_new = valid_factors[name].ravel()
            ok = True
            for sel_name in selected:
                f_sel = valid_factors[sel_name].ravel()
                min_len = min(len(f_new), len(f_sel))
                valid = np.isfinite(f_new[:min_len]) & np.isfinite(f_sel[:min_len])
                if valid.sum() < 10:
                    continue
                corr = abs(np.corrcoef(f_new[:min_len][valid], f_sel[:min_len][valid])[0, 1])
                if corr > self._max_corr:
                    ok = False
                    break
            if ok:
                selected.append(name)

        return selected

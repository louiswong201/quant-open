"""
Cross-platform configuration for optimal threading behaviour.

Legacy module — previously configured Numba JIT settings.
Now provides no-op stubs so existing callers continue to work.
"""

from __future__ import annotations

import logging
import os
import platform
from pathlib import Path

logger = logging.getLogger(__name__)

_CONFIGURED = False


def configure() -> None:
    """No-op — previously configured Numba environment variables.

    Safe to call multiple times; retained for API compatibility.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True


def optimal_thread_config() -> dict:
    """Return a dict with recommended thread counts for each subsystem.

    Keys
    ----
    robustness_workers : int
        ThreadPoolExecutor workers for MC / shuffle / bootstrap tasks.
    scan_workers : int
        ThreadPoolExecutor workers for ``scan_all_kernels``.
    """
    n_cpus = os.cpu_count() or 4
    if platform.system() == "Windows":
        n_physical = max(1, n_cpus // 2)
    else:
        n_physical = n_cpus

    return {
        "robustness_workers": max(1, n_physical - 1),
        "scan_workers": 1,
    }


def check_numba_cache(full: bool = True, log_missing: bool = True) -> bool:
    """No-op stub — always returns True.

    Previously checked for Numba cache files; retained for API compatibility.
    """
    return True

"""Compat shim — dashboard module moved to extras.dashboard."""
import importlib
import sys

_real = importlib.import_module("quant_framework.extras.dashboard")

from quant_framework.extras.dashboard import *  # noqa: F401,F403

_prefix_old = "quant_framework.dashboard"
_prefix_new = "quant_framework.extras.dashboard"

for _key in list(sys.modules):
    if _key.startswith(_prefix_new):
        _alias = _prefix_old + _key[len(_prefix_new):]
        sys.modules.setdefault(_alias, sys.modules[_key])

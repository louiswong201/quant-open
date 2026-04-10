"""Compat shim — rag module moved to extras.rag.

Redirects all submodule imports (rag.types, rag.processing, etc.)
to their new location under extras.rag.
"""
import importlib
import sys

# Register the real package under the old name so that
# `from quant_framework.rag.types import X` works transparently.
_real = importlib.import_module("quant_framework.extras.rag")

# Expose top-level names
from quant_framework.extras.rag import *  # noqa: F401,F403

# Make submodule imports work by aliasing in sys.modules
_prefix_old = "quant_framework.rag"
_prefix_new = "quant_framework.extras.rag"

for _key in list(sys.modules):
    if _key.startswith(_prefix_new):
        _alias = _prefix_old + _key[len(_prefix_new):]
        sys.modules.setdefault(_alias, sys.modules[_key])

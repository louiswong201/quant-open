"""数据适配器模块

DatabaseDataAdapter (SQLAlchemy) and APIDataAdapter (aiohttp) are imported
on first access, so ``import quant_framework`` works without their optional
dependencies.
"""

from .base_adapter import BaseDataAdapter
from .file_adapter import FileDataAdapter

__all__ = [
    'BaseDataAdapter',
    'FileDataAdapter',
    'DatabaseDataAdapter',
    'APIDataAdapter'
]


def __getattr__(name):
    if name == "DatabaseDataAdapter":
        from .database_adapter import DatabaseDataAdapter
        return DatabaseDataAdapter
    if name == "APIDataAdapter":
        from .api_adapter import APIDataAdapter
        return APIDataAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

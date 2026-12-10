"""
RAG 通用数据类型
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import date, datetime, timezone


def to_utc_naive(value: Any) -> Optional[datetime]:
    """Normalise a timestamp to a naive UTC ``datetime``.

    Accepts ``datetime`` (including ``pandas.Timestamp``), ``date`` and
    ISO-8601 strings, which is how timestamps come back from a JSON store.
    Aware values are converted to UTC; naive values are assumed to be UTC.
    Returns None for missing or unparseable values.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    elif isinstance(value, datetime):
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
        if value != value:  # pandas.NaT
            return None
    elif isinstance(value, date):
        value = datetime(value.year, value.month, value.day)
    else:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


@dataclass
class Document:
    """原始文档

    ``created_at`` is the publish time used by as-of filtering in backtests;
    when omitted it is taken from ``metadata["created_at"]`` and only then
    defaults to the ingestion time.  Stored as naive UTC.
    """
    content: str
    doc_id: Optional[str] = None
    source: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = self.metadata.get("created_at")
        self.created_at = to_utc_naive(self.created_at) or datetime.now(timezone.utc).replace(tzinfo=None)
        if self.doc_id is None:
            import hashlib
            self.doc_id = hashlib.sha256(self.content.encode()).hexdigest()[:16]


@dataclass
class Chunk:
    """文档分块（带向量与元数据）"""
    text: str
    chunk_id: str
    doc_id: str
    index: int
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """检索结果"""
    chunk: Chunk
    score: float
    rank: int

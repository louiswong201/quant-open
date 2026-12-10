"""RAG context provider -- optional unstructured data retrieval for strategies.

Sits alongside DataManager, providing per-symbol/date/query context.
Ensures as_of_date filtering in backtests to prevent future information leakage.

RAG is optional -- if sentence-transformers or the rag module is not installed,
RagContextProvider degrades gracefully to a no-op provider that returns empty
context. This avoids forcing heavy NLP dependencies on users who only need
the core quantitative pipeline.
"""

from datetime import datetime
from typing import Optional

import logging

_logger = logging.getLogger(__name__)

try:
    from ..extras.rag import RAGPipeline
    from ..extras.rag.config import RAGConfig
    from ..extras.rag.types import Document
    _RAG_AVAILABLE = True
except ImportError:
    _RAG_AVAILABLE = False
    RAGPipeline = None  # type: ignore[assignment,misc]
    RAGConfig = None  # type: ignore[assignment,misc]
    Document = None  # type: ignore[assignment,misc]
    _logger.debug("RAG module not available -- RagContextProvider will be no-op")


class RagContextProvider:
    """Provides RAG retrieval context for strategies.

    Every retrieval takes ``as_of_date``: only documents whose ``created_at``
    (publish time) is strictly before it are returned, and undated documents
    are excluded.  ``bind_as_of`` sets the default for calls that pass none.
    With ``require_as_of=True`` (recommended for backtests) a retrieval
    without any as-of date raises instead of searching the whole corpus.
    Injected alongside DataManager by BacktestEngine or caller.
    """

    def __init__(self, pipeline=None, config=None, *, require_as_of: bool = False):
        self.as_of_date: Optional[datetime] = None
        self.require_as_of = require_as_of
        if not _RAG_AVAILABLE:
            self._pipeline = None
            return
        if pipeline is not None:
            self._pipeline = pipeline
        else:
            self._pipeline = RAGPipeline(config=config or RAGConfig(), start_worker=True)

    @property
    def pipeline(self):
        return self._pipeline

    def bind_as_of(self, as_of_date: Optional[datetime]) -> None:
        """Set the default as-of date (e.g. the current bar) for later retrievals."""
        self.as_of_date = as_of_date

    def _build_filter(self, as_of_date: Optional[datetime], metadata_filter: Optional[dict]) -> dict:
        mf = dict(metadata_filter) if metadata_filter else {}
        as_of = as_of_date if as_of_date is not None else self.as_of_date
        if as_of is not None:
            mf["created_before"] = as_of
        elif self.require_as_of and mf.get("created_before") is None:
            raise ValueError("as_of_date is required: pass the current bar date or call bind_as_of()")
        return mf

    def get_context(
        self,
        query: str,
        symbol: Optional[str] = None,
        top_k: int = 5,
        max_chars: int = 4000,
        as_of_date: Optional[datetime] = None,
        metadata_filter: Optional[dict] = None,
        context_strategy: str = "concat",
    ) -> str:
        """Retrieve context string for LLM or strategy use.

        Args:
            query: Retrieval query.
            symbol: Optional symbol to append to query.
            top_k: Number of chunks to return.
            max_chars: Max context length.
            as_of_date: In backtests, pass current bar date to filter documents.
                Defaults to the date set by ``bind_as_of``.
            metadata_filter: Additional metadata filters.
            context_strategy: Synthesis strategy, "concat" | "merge_adjacent".

        Returns:
            Concatenated context string.
        """
        if self._pipeline is None:
            return ""
        if symbol:
            q = f"{query} {symbol}".strip()
        else:
            q = query
        mf = self._build_filter(as_of_date, metadata_filter)
        if mf:
            results = self._pipeline.retrieve(q, top_k=top_k, metadata_filter=mf)
            parts = []
            total = 0
            for r in results:
                block = f"[{r.rank}] {r.chunk.text}\n"
                if total + len(block) > max_chars:
                    break
                parts.append(block)
                total += len(block)
            return "\n".join(parts) if parts else ""
        return self._pipeline.get_context_for_generation(
            q, top_k=top_k, max_chars=max_chars, context_strategy=context_strategy
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        as_of_date: Optional[datetime] = None,
        metadata_filter: Optional[dict] = None,
    ):
        """Return raw retrieval results for custom processing (same as-of rules as ``get_context``)."""
        if self._pipeline is None:
            return []
        mf = self._build_filter(as_of_date, metadata_filter)
        return self._pipeline.retrieve(query, top_k=top_k, metadata_filter=mf or None)

    def ingest_document(
        self,
        content: str,
        source: Optional[str] = None,
        metadata: Optional[dict] = None,
        created_at: Optional[datetime] = None,
    ) -> bool:
        """Ingest a single document (non-blocking enqueue).

        ``created_at`` (or ``metadata["created_at"]``) should be the publish
        time; without it the ingestion time is used and the document is
        invisible to backtests of earlier dates.
        """
        if self._pipeline is None or Document is None:
            return False
        doc = Document(content=content, source=source, metadata=metadata or {}, created_at=created_at)
        return self._pipeline.ingest_put(doc)

    def add_documents(self, docs: list) -> int:
        """Batch ingest documents (synchronous processing)."""
        if self._pipeline is None:
            return 0
        from ..extras.rag.types import Document as RAGDocument
        rag_docs: list = []
        for d in docs:
            if isinstance(d, RAGDocument):
                rag_docs.append(d)
            elif isinstance(d, dict):
                rag_docs.append(RAGDocument(
                    content=d.get("content", ""),
                    source=d.get("source"),
                    metadata=d.get("metadata", {}),
                    created_at=d.get("created_at"),
                ))
            else:
                rag_docs.append(RAGDocument(content=str(d)))
        return self._pipeline.add_documents(rag_docs)

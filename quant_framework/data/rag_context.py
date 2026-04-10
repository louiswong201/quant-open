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

    Can bind as_of_date to avoid future information in backtests.
    Injected alongside DataManager by BacktestEngine or caller.
    """

    def __init__(self, pipeline=None, config=None):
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
        mf = dict(metadata_filter) if metadata_filter else {}
        if as_of_date is not None:
            mf["created_before"] = as_of_date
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

    def retrieve(self, query: str, top_k: int = 5):
        """Return raw retrieval results for custom processing."""
        if self._pipeline is None:
            return []
        return self._pipeline.retrieve(query, top_k=top_k)

    def ingest_document(self, content: str, source: Optional[str] = None, metadata: Optional[dict] = None) -> bool:
        """Ingest a single document (non-blocking enqueue)."""
        if self._pipeline is None or Document is None:
            return False
        doc = Document(content=content, source=source, metadata=metadata or {})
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
                ))
            else:
                rag_docs.append(RAGDocument(content=str(d)))
        return self._pipeline.add_documents(rag_docs)

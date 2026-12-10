"""
Look-ahead regression tests for RAG as-of filtering.

A backtest at bar time T may only see documents published before T,
including after the vector store has been saved to and loaded from disk.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import quant_framework.extras.rag.pipeline as rag_pipeline_mod
from quant_framework.data.rag_context import RagContextProvider
from quant_framework.extras.rag.config import RAGConfig
from quant_framework.extras.rag.pipeline import RAGPipeline
from quant_framework.extras.rag.processing.chunker import Chunker
from quant_framework.extras.rag.retrieval.retriever import _apply_metadata_filter
from quant_framework.extras.rag.store.vector_store import InMemoryVectorStore
from quant_framework.extras.rag.types import Chunk, Document
from quant_framework.strategy.base_strategy import BaseStrategy

BAR_TIME = datetime(2024, 3, 1)
PAST = datetime(2024, 2, 1)
FUTURE = datetime(2024, 6, 1)


def _store_with_past_and_future_docs() -> InMemoryVectorStore:
    docs = [
        Document(content="past news about bitcoin " * 10, created_at=PAST),
        Document(content="FUTURE news: bitcoin crashes 40% " * 10, created_at=FUTURE),
    ]
    chunker = Chunker()
    chunks = [c for d in docs for c in chunker.chunk_document(d)]
    for k, c in enumerate(chunks):
        c.embedding = [1.0, 0.0, float(k)]
    vs = InMemoryVectorStore(dimension=3)
    vs.add(chunks)
    return vs


def _dates(results):
    return sorted({pd.Timestamp(str(c.metadata["created_at"])).date() for c, _ in results})


@pytest.fixture()
def dummy_embedder(monkeypatch):
    def _unavailable(*args, **kwargs):
        raise RuntimeError("use DummyEmbedder in tests")
    monkeypatch.setattr(rag_pipeline_mod, "SentenceTransformerEmbedder", _unavailable)


def _pipeline(**config_kwargs) -> RAGPipeline:
    cfg = RAGConfig(chunk_size=256, chunk_overlap=0, vector_top_k=20, keyword_top_k=20, **config_kwargs)
    return RAGPipeline(config=cfg, start_worker=False)


NEWS = [
    {"content": "past news: bitcoin ETF inflows continue " * 5, "source": "wire", "created_at": PAST},
    {"content": "FUTURE news: bitcoin crashes 40% after exchange hack " * 5, "source": "wire",
     "created_at": FUTURE},
]


class TestMetadataFilter:
    def test_as_of_filter_survives_save_and_load(self, tmp_path):
        vs = _store_with_past_and_future_docs()
        flt = {"created_before": BAR_TIME}
        in_memory = _apply_metadata_filter(vs.search([1.0, 0.0, 0.0], 10), flt)
        assert _dates(in_memory) == [PAST.date()]

        vs.save(str(tmp_path))
        loaded = InMemoryVectorStore(dimension=3)
        loaded.load(str(tmp_path))
        hits = loaded.search([1.0, 0.0, 0.0], 10)
        assert _dates(_apply_metadata_filter(hits, flt)) == [PAST.date()]
        assert isinstance(hits[0][0].metadata["created_at"], datetime)

    def test_tz_aware_cutoff_against_naive_created_at(self):
        hits = _store_with_past_and_future_docs().search([1.0, 0.0, 0.0], 10)
        cutoff = pd.Timestamp("2024-03-01", tz="UTC")
        assert _dates(_apply_metadata_filter(hits, {"created_before": cutoff})) == [PAST.date()]
        assert _dates(_apply_metadata_filter(hits, {"created_before": cutoff.to_pydatetime()})) == [PAST.date()]

    def test_aware_created_at_is_compared_in_utc(self):
        # 2024-02-29 20:00 New York == 2024-03-01 01:00 UTC: after a 00:00 UTC cutoff.
        late = Chunk(text="late", chunk_id="a", doc_id="a", index=0,
                     metadata={"created_at": pd.Timestamp("2024-02-29 20:00", tz="America/New_York")})
        early = Chunk(text="early", chunk_id="b", doc_id="b", index=0,
                      metadata={"created_at": "2024-02-29T23:00:00+00:00"})
        kept = _apply_metadata_filter([(late, 1.0), (early, 0.5)], {"created_before": BAR_TIME})
        assert [c.text for c, _ in kept] == ["early"]

    def test_undated_chunks_are_excluded(self):
        undated = Chunk(text="undated", chunk_id="u", doc_id="u", index=0, metadata={})
        bad = Chunk(text="bad", chunk_id="v", doc_id="v", index=0, metadata={"created_at": "soon"})
        assert _apply_metadata_filter([(undated, 1.0), (bad, 0.9)], {"created_before": BAR_TIME}) == []

    def test_invalid_cutoff_raises(self):
        hits = _store_with_past_and_future_docs().search([1.0, 0.0, 0.0], 10)
        with pytest.raises(ValueError):
            _apply_metadata_filter(hits, {"created_before": "not a date"})


class TestDocumentPublishTime:
    def test_chunk_keeps_publish_time_from_metadata(self):
        doc = Document(content="x" * 100, metadata={"created_at": datetime(2020, 1, 1)})
        chunks = Chunker().chunk_document(doc)
        assert chunks and all(c.metadata["created_at"] == datetime(2020, 1, 1) for c in chunks)

    def test_created_at_is_normalised_to_naive_utc(self):
        doc = Document(content="y" * 100, created_at=datetime(2024, 3, 1, 9, 30, tzinfo=timezone(timedelta(hours=-5))))
        assert doc.created_at == datetime(2024, 3, 1, 14, 30)
        assert Document(content="z" * 100, metadata={"created_at": "2024-03-01"}).created_at == BAR_TIME


@pytest.mark.usefixtures("dummy_embedder")
class TestProvider:
    def test_retrieve_applies_as_of(self):
        provider = RagContextProvider(pipeline=_pipeline())
        assert provider.add_documents(NEWS) > 0
        results = provider.retrieve("bitcoin news", top_k=10, as_of_date=pd.Timestamp("2024-03-01", tz="UTC"))
        assert results
        assert all("FUTURE" not in r.chunk.text for r in results)

    def test_bound_as_of_is_default(self):
        provider = RagContextProvider(pipeline=_pipeline())
        provider.add_documents(NEWS)
        provider.bind_as_of(BAR_TIME)
        ctx = provider.get_context("bitcoin news", top_k=10)
        assert "past news" in ctx and "FUTURE" not in ctx
        assert all("FUTURE" not in r.chunk.text for r in provider.retrieve("bitcoin news", top_k=10))

    def test_require_as_of(self):
        provider = RagContextProvider(pipeline=_pipeline(), require_as_of=True)
        provider.add_documents(NEWS)
        with pytest.raises(ValueError):
            provider.get_context("bitcoin news")
        with pytest.raises(ValueError):
            provider.retrieve("bitcoin news")
        assert "FUTURE" not in provider.get_context("bitcoin news", top_k=10, as_of_date=BAR_TIME)

    def test_as_of_filter_after_pipeline_reload(self, tmp_path):
        writer = _pipeline()
        writer.add_documents([Document(**d) for d in NEWS])
        writer.save_store(str(tmp_path))

        reader = RagContextProvider(pipeline=_pipeline(vector_store_path=str(tmp_path)))
        assert reader.pipeline.vector_store.size() > 0
        ctx = reader.get_context("bitcoin news", top_k=10, as_of_date=pd.Timestamp("2024-03-01", tz="UTC"))
        assert "past news" in ctx and "FUTURE" not in ctx

    def test_strategy_requires_as_of(self):
        class _Probe(BaseStrategy):
            def on_bar(self, data, current_date, current_prices=None):
                return {"action": "hold"}

        provider = RagContextProvider(pipeline=_pipeline())
        provider.add_documents(NEWS)
        strat = _Probe("probe", rag_provider=provider)
        with pytest.raises(ValueError):
            strat.get_rag_context("bitcoin news")
        ctx = strat.get_rag_context("bitcoin news", top_k=10, as_of_date=pd.Timestamp("2024-03-01", tz="UTC"))
        assert "past news" in ctx and "FUTURE" not in ctx

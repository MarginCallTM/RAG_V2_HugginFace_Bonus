"""Exercise cached retrieval with real rankings and no model downloads."""

from pathlib import Path
from typing import Literal
from unittest.mock import Mock, patch

import pytest
import torch

from src.embeddings import EmbeddingConfig, TokenSegment
from src.hybrid_retriever import HybridRetriever
from src.models import Chunk, ChunkIndex
from src.query_cache import SearchCacheEntry
from src.query_cache_service import (
    CachedSearchRetriever,
    search_cache_settings,
)
from src.retrieval import SearchRetriever
from src.retriever import Retriever
from src.semantic_index import SemanticIndexData, SemanticIndexMetaData
from src.semantic_retriever import SemanticRetriever


@pytest.fixture
def index() -> ChunkIndex:
    """Use distinct sources with positive lexical matches."""
    return ChunkIndex(
        max_chunk_size=2000,
        chunks=[
            Chunk(
                file_path=f"data/raw/{position}.txt",
                first_character_index=0,
                last_character_index=len(text), text=text,
            )
            for position, text in enumerate([
                "configure server port", "reduce memory", "install adapter",
            ])
        ],
    )


def make_retriever(
    index: ChunkIndex, method: str,
) -> SearchRetriever:
    """Use actual scoring methods with a deterministic fake query encoder."""
    lexical = Retriever(index)
    if method == "bm25":
        return lexical
    semantic = SemanticRetriever.__new__(SemanticRetriever)
    semantic.data = SemanticIndexData(
        metadata=SemanticIndexMetaData(
            encoder_config=EmbeddingConfig(), dimension=2,
            chunk_count=3, segment_count=3,
        ),
        chunks=index.chunks,
        segments=[TokenSegment(
            chunk_position=position, segment_position=0, input_ids=[101, 102],
        ) for position in range(3)],
    )
    semantic.embeddings = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    semantic.encoder = Mock()
    semantic.encoder.encode_query.return_value = torch.tensor([[1., 0.]])
    if method == "semantic":
        return semantic
    return HybridRetriever(lexical, semantic)


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_cache_hit_skips_actual_search_across_instances(
    index: ChunkIndex, tmp_path: Path,
    method: Literal["bm25", "semantic", "hybrid"],
) -> None:
    """Restore results in a separate wrapper without executing its search."""
    original = make_retriever(index, method)
    cached = CachedSearchRetriever(original, index, "a" * 32, method, tmp_path)
    expected = original.search("port", k=2)
    with patch.object(original, "search", wraps=original.search) as search:
        assert cached.search("port", k=2) == expected
        search.assert_called_once_with("port", k=2)
    fresh = make_retriever(index, method)
    restored = CachedSearchRetriever(fresh, index, "a" * 32, method, tmp_path)
    with patch.object(fresh, "search", side_effect=AssertionError):
        assert restored.search("port", k=2) == expected


def test_empty_results_are_reused(index: ChunkIndex, tmp_path: Path) -> None:
    """A cached empty list must not be mistaken for a cache miss."""
    inner = Retriever(index)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "bm25", tmp_path)
    assert cached.search("unknown") == []
    with patch.object(inner, "search", side_effect=AssertionError):
        assert cached.search("unknown") == []


@pytest.mark.parametrize("change", ["query", "k", "generation", "k1"])
def test_identity_change_executes_a_new_search(
    index: ChunkIndex, tmp_path: Path, change: str,
) -> None:
    """Do not reuse scores for another query, limit, corpus or BM25 setting."""
    inner = Retriever(index)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "bm25", tmp_path)
    cached.search("port", k=2)
    query = "memory" if change == "query" else "port"
    k = 1 if change == "k" else 2
    if change == "generation":
        cached.generation_id = "b" * 32
    if change == "k1":
        inner.bm25.k1 = 1.8
    expected = inner.search(query, k=k)
    with patch.object(inner, "search", wraps=inner.search) as search:
        assert cached.search(query, k=k) == expected
        search.assert_called_once_with(query, k=k)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_changed_hybrid_weights_invalidate_results(
    index: ChunkIndex, tmp_path: Path,
) -> None:
    """Read fusion settings from the current object, not copied constants."""
    inner = make_retriever(index, "hybrid")
    assert isinstance(inner, HybridRetriever)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "hybrid", tmp_path)
    cached.search("port", k=2)
    inner.lexical_weight = 0.65
    inner.semantic_weight = 0.35
    with patch.object(inner, "search", wraps=inner.search) as search:
        cached.search("port", k=2)
        search.assert_called_once()
    assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.parametrize("damage", ["json", "identity", "source", "duplicate"])
def test_invalid_cache_is_rebuilt(
    index: ChunkIndex, tmp_path: Path, damage: str,
) -> None:
    """Reject corruption, wrong identities and invalid source references."""
    inner = Retriever(index)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "bm25", tmp_path)
    expected = cached.search("port")
    target = next(tmp_path.glob("*.json"))
    entry = SearchCacheEntry.model_validate_json(target.read_text())
    if damage == "identity":
        entry.key.query = "another question"
    elif damage == "source":
        entry.results[0].chunk.text = "x" * len(entry.results[0].chunk.text)
    elif damage == "duplicate":
        entry.results.append(entry.results[0])
    contents = "{broken" if damage == "json" else entry.model_dump_json()
    target.write_text(contents, encoding="utf-8")
    with patch.object(inner, "search", wraps=inner.search) as search:
        assert cached.search("port") == expected
        search.assert_called_once()
    repaired = SearchCacheEntry.model_validate_json(target.read_text())
    assert repaired.results == expected


def test_cache_write_failure_keeps_results_available(
    index: ChunkIndex, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Return search results even when the cache cannot be written."""
    inner = Retriever(index)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "bm25", tmp_path)
    with patch("src.query_cache_service.save_search_cache",
               side_effect=PermissionError("write denied")):
        assert cached.search("port") == inner.search("port")
    assert "Could not save search cache" in caplog.text


def test_search_errors_are_not_hidden(
    index: ChunkIndex, tmp_path: Path,
) -> None:
    """Propagate search failures instead of caching an empty result."""
    inner = Retriever(index)
    cached = CachedSearchRetriever(inner, index, "a" * 32, "bm25", tmp_path)
    with patch.object(
        inner, "search", side_effect=ValueError("search failed"),
    ):
        with pytest.raises(ValueError, match="search failed"):
            cached.search("port")
    assert not list(tmp_path.glob("*.json"))


def test_settings_include_semantic_model_revision(index: ChunkIndex) -> None:
    """Capture the encoder revision and semantic preparation metadata."""
    inner = make_retriever(index, "semantic")
    assert isinstance(inner, SemanticRetriever)
    before = search_cache_settings(inner)
    inner.data.metadata.encoder_config.revision = "another-revision"
    assert search_cache_settings(inner) != before


def test_unknown_retriever_cannot_silently_use_incomplete_settings() -> None:
    """Refuse unsupported retrieval implementations rather than guess keys."""
    with pytest.raises(ValueError, match="Unsupported retriever"):
        search_cache_settings(Mock())

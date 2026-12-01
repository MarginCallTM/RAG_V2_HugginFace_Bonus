"""Exercise BM25 cache reuse and recovery without loading an LLM."""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.index_cache import load_lexical_cache
from src.lexical_cache_service import load_cached_retriever
from src.models import Chunk, ChunkIndex
from src.retriever import Retriever


@pytest.fixture
def index() -> ChunkIndex:
    """Use distinct terms so result equality includes positive scores."""
    texts = ["configure server port", "reduce memory", "install adapter"]
    return ChunkIndex(
        max_chunk_size=2000,
        chunks=[
            Chunk(
                file_path=f"data/raw/{position}.txt",
                first_character_index=0,
                last_character_index=len(text),
                text=text,
            )
            for position, text in enumerate(texts)
        ],
    )


def test_missing_cache_is_built_and_saved(
    index: ChunkIndex, tmp_path: Path,
) -> None:
    """Create a persistent cache with the requested scoring settings."""
    target = tmp_path / "nested" / "bm25.json"
    actual = load_cached_retriever(index, "a" * 32, target, k1=1.8, b=0.6)
    saved = load_lexical_cache(target)
    assert saved.metadata.generation_id == "a" * 32
    assert saved.metadata.k1 == 1.8
    assert saved.metadata.b == 0.6
    assert actual.search("port") == Retriever(index, k1=1.8, b=0.6).search(
        "port",
    )


def test_second_load_reuses_cache_without_corpus_preparation(
    index: ChunkIndex, tmp_path: Path,
) -> None:
    """A compatible cache avoids both tokenization and BM25 construction."""
    target = tmp_path / "bm25.json"
    original = load_cached_retriever(index, "a" * 32, target)
    before = target.read_bytes()
    with (
        patch("src.retriever.tokenize", side_effect=AssertionError),
        patch.object(Retriever, "__init__", side_effect=AssertionError),
        patch("src.lexical_cache_service.save_lexical_cache",
              side_effect=AssertionError),
    ):
        restored = load_cached_retriever(index, "a" * 32, target)
    assert target.read_bytes() == before
    for query in ("port", "memory adapter", "unknown", ""):
        assert restored.search(query) == original.search(query)


@pytest.mark.parametrize("change", ["generation", "k1", "b", "count"])
def test_incompatible_cache_is_rebuilt(
    index: ChunkIndex, tmp_path: Path, change: str,
) -> None:
    """Replace stale statistics rather than using incompatible scores."""
    target = tmp_path / "bm25.json"
    load_cached_retriever(index, "a" * 32, target)
    generation = "b" * 32 if change == "generation" else "a" * 32
    k1 = 1.8 if change == "k1" else 1.5
    b = 0.6 if change == "b" else 0.75
    if change == "count":
        index = ChunkIndex(max_chunk_size=2000, chunks=index.chunks[:-1])
    actual = load_cached_retriever(index, generation, target, k1=k1, b=b)
    saved = load_lexical_cache(target)
    assert saved.metadata.generation_id == generation
    assert saved.metadata.k1 == k1
    assert saved.metadata.b == b
    assert saved.corpus_size == len(index.chunks)
    assert actual.search("port") == Retriever(index, k1=k1, b=b).search("port")


@pytest.mark.parametrize("contents", ["{broken", "{}"])
def test_corrupt_cache_is_replaced(
    index: ChunkIndex, tmp_path: Path, contents: str,
) -> None:
    """Recover from malformed JSON and invalid cache structures."""
    target = tmp_path / "bm25.json"
    target.write_text(contents, encoding="utf-8")
    actual = load_cached_retriever(index, "a" * 32, target)
    assert load_lexical_cache(target).corpus_size == len(index.chunks)
    assert actual.search("port") == Retriever(index).search("port")


def test_unreadable_cache_falls_back_to_reconstruction(
    index: ChunkIndex, tmp_path: Path,
) -> None:
    """Treat a cache read error as recoverable."""
    target = tmp_path / "bm25.json"
    with patch("src.lexical_cache_service.load_lexical_cache",
               side_effect=PermissionError("read denied")):
        actual = load_cached_retriever(index, "a" * 32, target)
    assert actual.search("port") == Retriever(index).search("port")


def test_failed_save_keeps_search_available(
    index: ChunkIndex, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Failure to persist optional cache data must not prevent searching."""
    with patch("src.lexical_cache_service.save_lexical_cache",
               side_effect=PermissionError("write denied")):
        actual = load_cached_retriever(index, "a" * 32, tmp_path / "bm25.json")
    assert actual.search("port") == Retriever(index).search("port")
    assert "Could not save BM25 cache" in caplog.text


def test_unsearchable_index_still_raises(tmp_path: Path) -> None:
    """Do not swallow failures that leave no functional retriever."""
    empty = ChunkIndex(max_chunk_size=2000, chunks=[])
    with pytest.raises(ValueError, match="empty index"):
        load_cached_retriever(empty, "a" * 32, tmp_path / "bm25.json")

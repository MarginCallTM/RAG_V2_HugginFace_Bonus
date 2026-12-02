"""Check active and legacy retrieval loading without model weights."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from pydantic import ValidationError

from src.embeddings import EmbeddingConfig, TokenSegment
from src.generations import (
    activate_generation,
    load_active_generation,
    prepare_generation,
)
from src.indexer import build_index, save_index
from src.index_cache import load_lexical_cache
from src.manifest import build_manifest
from src.models import ChunkIndex
from src.query_cache import SearchCacheEntry
from src.query_cache_service import CachedSearchRetriever
from src.retrieval import load_retriever
from src.semantic_index import (
    SemanticIndexData,
    SemanticIndexMetaData,
    save_semantic_index,
)


@pytest.fixture
def saved_artifacts(tmp_path: Path) -> tuple[
    Path, SemanticIndexData, torch.Tensor,
]:
    """Save a complete generation alongside stale legacy chunks."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, text in {
        "server.txt": "The HTTP server listens on port 9000.",
        "cache.txt": "Reduce memory allocated to the cache.",
        "guide.txt": "Read the installation guide.",
    }.items():
        (raw / name).write_text(text, encoding="utf-8")
    processed = tmp_path / "processed"
    index = build_index(raw, tmp_path)
    data = SemanticIndexData(
        metadata=SemanticIndexMetaData(
            encoder_config=EmbeddingConfig(), dimension=2,
            chunk_count=3, segment_count=3,
        ),
        chunks=index.chunks,
        segments=[
            TokenSegment(
                chunk_position=position, segment_position=0,
                input_ids=[101, 200 + position, 102],
            )
            for position in range(3)
        ],
    )
    vectors = torch.tensor([[0., 1.], [-1., 0.], [1., 0.]])
    reference, _ = prepare_generation(
        processed, build_manifest(raw, tmp_path), index, data, vectors,
    )
    activate_generation(processed, reference)
    legacy = index.model_copy(deep=True)
    for chunk in legacy.chunks:
        chunk.text = "x" * len(chunk.text)
    save_index(legacy, processed)
    return processed, data, vectors


def query_encoder() -> Mock:
    """Represent a CPU query encoder with no downloads."""
    encoder = Mock()
    encoder.dimension = 2
    encoder.encode_query.return_value = torch.tensor([[1., 0.]])
    return encoder


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_load_retriever_uses_active_generation(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Ignore stale legacy files and return sources from the active state."""
    processed, data, _ = saved_artifacts
    with patch(
        "src.semantic_retriever.SemanticEncoder", return_value=query_encoder(),
    ) as encoder_class:
        retriever = load_retriever(
            method, processed, Path("data/processed/semantic_index.pt"),
        )
        hits = retriever.search("HTTP server port", k=1)

    assert len(hits) == 1
    assert "9000" in hits[0].chunk.text
    assert hits[0].chunk == data.chunks[2]
    if method == "bm25":
        encoder_class.assert_not_called()
    else:
        encoder_class.assert_called_once_with(data.metadata.encoder_config)


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_load_retriever_keeps_legacy_paths(
    tmp_path: Path,
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Retain direct-path behavior when no active reference exists."""
    _, data, vectors = saved_artifacts
    legacy = tmp_path / "legacy"
    save_index(ChunkIndex(max_chunk_size=2000, chunks=data.chunks), legacy)
    semantic_path = tmp_path / "custom.pt"
    save_semantic_index(data, vectors, semantic_path)
    with patch(
        "src.semantic_retriever.SemanticEncoder", return_value=query_encoder(),
    ):
        retriever = load_retriever(method, legacy, semantic_path)
        hits = retriever.search("HTTP server port", k=1)

    assert hits[0].chunk == data.chunks[2]


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_corrupt_active_pointer_never_falls_back_to_legacy(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Surface damaged publication rather than search stale direct files."""
    processed, _, _ = saved_artifacts
    (processed / "current.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_retriever(method, processed, processed / "semantic_index.pt")


@pytest.mark.parametrize("method", ["semantic", "hybrid"])
def test_active_generation_rejects_conflicting_semantic_path(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Reject external vectors when an active generation is selected."""
    processed, _, _ = saved_artifacts
    with pytest.raises(ValueError, match="external semantic index"):
        load_retriever(method, processed, processed / "other.pt")


def test_hybrid_loading_stays_on_selected_generation_during_switch(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
) -> None:
    """Load both retrievers from A even if publication switches to B."""
    processed, data, vectors = saved_artifacts
    first, manifest, index, _, _ = load_active_generation(processed)
    second, _ = prepare_generation(processed, manifest, index, data, -vectors)

    def switch_after_load(directory: Path) -> tuple[
        object, object, object, object, object,
    ]:
        result = load_active_generation(directory)
        activate_generation(directory, second)
        return result

    with (
        patch(
            "src.generations.load_active_generation",
            side_effect=switch_after_load,
        ) as load,
        patch(
            "src.semantic_retriever.SemanticEncoder",
            return_value=query_encoder(),
        ),
    ):
        retriever = load_retriever(
            "hybrid", processed, processed / "semantic_index.pt",
        )
        hits = retriever.search("HTTP server port", k=1)

    load.assert_called_once_with(processed)
    assert hits[0].chunk == data.chunks[2]
    active, _, _, _, _ = load_active_generation(processed)
    assert active == second
    assert active != first


def test_unknown_method_rejected_before_loading(tmp_path: Path) -> None:
    """Report an invalid method without reading any stored artifacts."""
    with patch("src.generations.load_active_generation") as load:
        with pytest.raises(ValueError, match="Method must be"):
            load_retriever("unknown", tmp_path, tmp_path / "semantic.pt")
    load.assert_not_called()


@pytest.mark.parametrize("method", ["bm25", "hybrid"])
def test_active_retrieval_creates_and_reuses_lexical_cache(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Restore the lexical component on the second load, preserving results."""
    processed, _, _ = saved_artifacts
    reference, _, _, _, _ = load_active_generation(processed)
    target = processed / "cache" / "bm25" / f"{reference.generation_id}.json"
    with patch("src.semantic_retriever.SemanticEncoder",
               return_value=query_encoder()):
        first = load_retriever(
            method, processed, processed / "semantic_index.pt",
        )
        expected = first.search("HTTP server port", k=3)
        assert load_lexical_cache(target).metadata.generation_id == (
            reference.generation_id
        )
        with patch("src.retriever.Retriever.__init__",
                   side_effect=AssertionError("Unexpected BM25 rebuild")):
            second = load_retriever(
                method, processed, processed / "semantic_index.pt",
            )
        assert second.search("HTTP server port", k=3) == expected
    assert not (processed / "generations" / reference.generation_id
                / "cache").exists()


def test_hybrid_reuses_cache_created_by_bm25(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
) -> None:
    """Both methods share statistics when lexical preparation is identical."""
    processed, _, _ = saved_artifacts
    load_retriever("bm25", processed, processed / "semantic_index.pt")
    with (
        patch("src.semantic_retriever.SemanticEncoder",
              return_value=query_encoder()),
        patch("src.retriever.Retriever.__init__",
              side_effect=AssertionError("Unexpected BM25 rebuild")),
    ):
        hybrid = load_retriever(
            "hybrid", processed, processed / "semantic_index.pt",
        )
        assert hybrid.search("HTTP server port", k=1)


def test_new_generation_uses_separate_cache(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
) -> None:
    """Use a separate cache after the active generation changes."""
    processed, data, vectors = saved_artifacts
    first, manifest, index, _, _ = load_active_generation(processed)
    load_retriever("bm25", processed, processed / "semantic_index.pt")
    second, _ = prepare_generation(processed, manifest, index, data, vectors)
    activate_generation(processed, second)
    load_retriever("bm25", processed, processed / "semantic_index.pt")
    cache_dir = processed / "cache" / "bm25"
    assert {path.stem for path in cache_dir.glob("*.json")} == {
        first.generation_id, second.generation_id,
    }
    for reference in (first, second):
        cache = load_lexical_cache(
            cache_dir / f"{reference.generation_id}.json",
        )
        assert cache.metadata.generation_id == reference.generation_id


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_query_results_persist_across_retriever_loads(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
    method: str,
) -> None:
    """Reuse saved results through the public loader without ranking again."""
    processed, _, _ = saved_artifacts
    semantic_path = processed / "semantic_index.pt"
    with patch("src.semantic_retriever.SemanticEncoder",
               return_value=query_encoder()):
        first = load_retriever(method, processed, semantic_path)
        assert isinstance(first, CachedSearchRetriever)
        expected = first.search("HTTP server port", k=2)
        files = list((processed / "cache" / "queries").glob("*.json"))
        assert len(files) == 1
        entry = SearchCacheEntry.model_validate_json(files[0].read_text())
        assert entry.key.method == method
        second = load_retriever(method, processed, semantic_path)
        assert isinstance(second, CachedSearchRetriever)
        with patch.object(second.retriever, "search",
                          side_effect=AssertionError("Ranking repeated")):
            assert second.search("HTTP server port", k=2) == expected


def test_query_cache_is_separate_for_each_method(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
) -> None:
    """Identical questions must not mix lexical, semantic and fused scores."""
    processed, _, _ = saved_artifacts
    with patch("src.semantic_retriever.SemanticEncoder",
               return_value=query_encoder()):
        for method in ("bm25", "semantic", "hybrid"):
            retriever = load_retriever(
                method, processed, processed / "semantic_index.pt",
            )
            retriever.search("HTTP server port", k=2)
    entries = [
        SearchCacheEntry.model_validate_json(path.read_text())
        for path in (processed / "cache" / "queries").glob("*.json")
    ]
    assert {entry.key.method for entry in entries} == {
        "bm25", "semantic", "hybrid",
    }


def test_query_cache_does_not_cross_generation_boundary(
    saved_artifacts: tuple[Path, SemanticIndexData, torch.Tensor],
) -> None:
    """Changing the published generation forces a new result computation."""
    processed, data, vectors = saved_artifacts
    semantic_path = processed / "semantic_index.pt"
    first, manifest, index, _, _ = load_active_generation(processed)
    load_retriever("bm25", processed, semantic_path).search("HTTP server port")
    second, _ = prepare_generation(processed, manifest, index, data, vectors)
    activate_generation(processed, second)
    retriever = load_retriever("bm25", processed, semantic_path)
    assert isinstance(retriever, CachedSearchRetriever)
    with patch.object(retriever.retriever, "search",
                      wraps=retriever.retriever.search) as search:
        retriever.search("HTTP server port")
        search.assert_called_once()
    entries = [
        SearchCacheEntry.model_validate_json(path.read_text())
        for path in (processed / "cache" / "queries").glob("*.json")
    ]
    assert {entry.key.generation_id for entry in entries} == {
        first.generation_id, second.generation_id,
    }

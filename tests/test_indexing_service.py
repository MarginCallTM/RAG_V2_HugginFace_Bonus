"""Test incremental indexing through generation activation without MiniLM."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock, create_autospec, patch

import pytest
import torch

from src.embeddings import EmbeddingConfig, SemanticEncoder, TokenSegment
from src.generations import (
    GenerationReference,
    activate_generation,
    load_active_generation,
    prepare_generation,
)
from src.indexer import build_index
from src.indexing_service import (
    create_initial_generation,
    rebuild_generation,
    update_active_generation,
)
from src.manifest import build_manifest
from src.models import Chunk
from src.semantic_index import SemanticIndexData, SemanticIndexMetaData


def segment_chunks(chunks: list[Chunk]) -> list[TokenSegment]:
    """Create one deterministic fake segment per chunk."""
    return [
        TokenSegment(
            chunk_position=position,
            segment_position=0,
            input_ids=[sum(map(ord, chunk.text))],
        )
        for position, chunk in enumerate(chunks)
    ]


def encode_segments(segments: list[TokenSegment]) -> torch.Tensor:
    """Create normalized deterministic vectors from fake token IDs."""
    vectors = torch.tensor([
        [float(segment.input_ids[0]), 1., -1.] for segment in segments
    ], dtype=torch.float32)
    return cast(torch.Tensor, vectors / vectors.norm(dim=1, keepdim=True))


def fake_encoder() -> Mock:
    """Simulate only the encoder methods used by the indexing service."""
    encoder: Mock = create_autospec(SemanticEncoder, instance=True)
    encoder.config = EmbeddingConfig()
    encoder.dimension = 3
    encoder.segment_chunks.side_effect = segment_chunks
    encoder.encode_segments.side_effect = encode_segments
    return encoder


def test_initial_creation_then_incremental_update(tmp_path: Path) -> None:
    """Build a first generation then re-encode only a changed source."""
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    raw.mkdir()
    (raw / "keep.txt").write_text("Keep this text.", encoding="utf-8")
    (raw / "server.txt").write_text("Port 8000.", encoding="utf-8")
    encoder = fake_encoder()

    first = create_initial_generation(raw, tmp_path, processed, encoder)

    active, manifest, index, data, vectors = load_active_generation(processed)
    assert active == first
    assert manifest == build_manifest(raw, tmp_path)
    assert index == build_index(raw, tmp_path)
    assert data.segments == segment_chunks(index.chunks)
    assert torch.equal(vectors, encode_segments(data.segments))
    encoder.segment_chunks.assert_called_once_with(index.chunks)
    encoder.encode_segments.assert_called_once_with(data.segments)
    first_vectors = vectors.clone()
    encoder.reset_mock()

    (raw / "server.txt").write_text("Port 9000.", encoding="utf-8")
    second, changes = update_active_generation(
        raw, tmp_path, processed, encoder,
    )

    assert second != first
    assert changes.modified == ["raw/server.txt"]
    encoded_chunks = encoder.segment_chunks.call_args.args[0]
    assert [chunk.file_path for chunk in encoded_chunks] == ["raw/server.txt"]
    encoder.segment_chunks.assert_called_once()
    encoder.encode_segments.assert_called_once()
    active, _, updated_index, updated_data, updated_vectors = (
        load_active_generation(processed)
    )
    assert active == second
    assert updated_index == build_index(raw, tmp_path)
    assert torch.equal(updated_vectors[0], first_vectors[0])
    assert torch.equal(updated_vectors, encode_segments(updated_data.segments))


@pytest.mark.parametrize(
    "payload", ['{"generation_id": "' + "a" * 32 + '"}', "{"],
)
def test_initial_creation_refuses_existing_reference(
    tmp_path: Path, payload: str,
) -> None:
    """Do not replace a reference, whether valid or malformed."""
    processed = tmp_path / "processed"
    processed.mkdir()
    target = processed / "current.json"
    target.write_text(payload, encoding="utf-8")
    encoder = fake_encoder()

    with pytest.raises(ValueError, match="already exists"):
        create_initial_generation(
            tmp_path / "raw", tmp_path, processed, encoder,
        )

    assert target.read_text(encoding="utf-8") == payload
    encoder.segment_chunks.assert_not_called()
    encoder.encode_segments.assert_not_called()
    assert not (processed / "generations").exists()


@pytest.mark.parametrize("stage", ["encoding", "saving"])
def test_initial_failure_leaves_no_active_reference_and_can_retry(
    tmp_path: Path, stage: str,
) -> None:
    """Recover from a failed first build without using partial artifacts."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "server.txt").write_text("Port 8000.", encoding="utf-8")
    processed = tmp_path / "processed"
    encoder = fake_encoder()

    if stage == "encoding":
        encoder.encode_segments.side_effect = RuntimeError("Encoding failed")
        with pytest.raises(RuntimeError, match="Encoding failed"):
            create_initial_generation(raw, tmp_path, processed, encoder)
    else:
        with patch(
            "src.generations.save_semantic_index",
            side_effect=OSError("Disk full"),
        ):
            with pytest.raises(OSError, match="Disk full"):
                create_initial_generation(raw, tmp_path, processed, encoder)

    assert not (processed / "current.json").exists()
    reference = create_initial_generation(
        raw, tmp_path, processed, fake_encoder(),
    )
    active, _, _, _, _ = load_active_generation(processed)
    assert active == reference


@pytest.fixture
def active_corpus(tmp_path: Path) -> tuple[
    Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
]:
    """Create real source files and a fully published initial generation."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    for name, text in {
        "keep.txt": "Keep this text.",
        "edit.txt": "Port 8000.",
        "remove.txt": "Old guide.",
    }.items():
        (raw_dir / name).write_text(text, encoding="utf-8")
    manifest = build_manifest(raw_dir, tmp_path)
    index = build_index(raw_dir, tmp_path)
    segments = segment_chunks(index.chunks)
    vectors = encode_segments(segments)
    data = SemanticIndexData(
        metadata=SemanticIndexMetaData(
            encoder_config=EmbeddingConfig(), dimension=3,
            chunk_count=len(index.chunks), segment_count=len(segments),
        ),
        chunks=index.chunks,
        segments=segments,
    )
    reference, _ = prepare_generation(
        processed_dir, manifest, index, data, vectors,
    )
    activate_generation(processed_dir, reference)
    return tmp_path, raw_dir, processed_dir, reference, data, vectors


def test_service_publishes_mixed_changes_and_reuses_unchanged_vector(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Integrate file detection, selective encoding and atomic publication."""
    root, raw, processed, previous_ref, previous_data, previous_vectors = (
        active_corpus
    )
    (raw / "edit.txt").write_text("Port 9000.", encoding="utf-8")
    (raw / "remove.txt").rename(root / "removed.outside-corpus")
    (raw / "add.txt").write_text("New guide.", encoding="utf-8")
    encoder = fake_encoder()

    reference, changes = update_active_generation(
        raw, root, processed, encoder,
    )

    assert reference != previous_ref
    assert changes.unchanged == ["raw/keep.txt"]
    assert changes.added == ["raw/add.txt"]
    assert changes.modified == ["raw/edit.txt"]
    assert changes.deleted == ["raw/remove.txt"]
    encoded_chunks = encoder.segment_chunks.call_args.args[0]
    assert [chunk.file_path for chunk in encoded_chunks] == [
        "raw/add.txt", "raw/edit.txt",
    ]
    encoder.segment_chunks.assert_called_once()
    encoder.encode_segments.assert_called_once()
    active, manifest, index, data, vectors = load_active_generation(processed)
    assert active == reference
    assert manifest == build_manifest(raw, root)
    assert index == build_index(raw, root)
    full_segments = segment_chunks(index.chunks)
    assert data.segments == full_segments
    assert torch.equal(vectors, encode_segments(full_segments))
    old_row = next(
        position for position, chunk in enumerate(previous_data.chunks)
        if chunk.file_path == "raw/keep.txt"
    )
    new_row = next(
        position for position, chunk in enumerate(data.chunks)
        if chunk.file_path == "raw/keep.txt"
    )
    assert torch.equal(vectors[new_row], previous_vectors[old_row])
    assert (processed / "generations" / previous_ref.generation_id).is_dir()


def test_service_without_changes_skips_encoding(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Publish an equivalent state without recomputing embeddings."""
    root, raw, processed, _, previous_data, previous_vectors = active_corpus
    encoder = fake_encoder()

    reference, changes = update_active_generation(
        raw, root, processed, encoder,
    )

    encoder.segment_chunks.assert_not_called()
    encoder.encode_segments.assert_not_called()
    assert not (changes.added or changes.modified or changes.deleted)
    active, _, _, data, vectors = load_active_generation(processed)
    assert active == reference
    assert data == previous_data
    assert torch.equal(vectors, previous_vectors)


def test_service_encoder_failure_preserves_active_generation(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Leave the previous state loadable when new encoding fails."""
    root, raw, processed, previous_ref, previous_data, previous_vectors = (
        active_corpus
    )
    (raw / "edit.txt").write_text("Port 9000.", encoding="utf-8")
    original_reference = (processed / "current.json").read_bytes()
    encoder = fake_encoder()
    encoder.encode_segments.side_effect = RuntimeError("Encoding failed")

    with pytest.raises(RuntimeError, match="Encoding failed"):
        update_active_generation(raw, root, processed, encoder)

    assert (processed / "current.json").read_bytes() == original_reference
    reference, _, _, data, vectors = load_active_generation(processed)
    assert reference == previous_ref
    assert data == previous_data
    assert torch.equal(vectors, previous_vectors)
    assert len(list((processed / "generations").iterdir())) == 1


def test_service_chunk_size_change_reencodes_all_chunks(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Invalidate chunk reuse when preparation settings change."""
    root, raw, processed, _, _, _ = active_corpus
    encoder = fake_encoder()

    reference, changes = update_active_generation(
        raw, root, processed, encoder, max_chunk_size=5,
    )

    assert not (changes.added or changes.modified or changes.deleted)
    active, manifest, index, data, vectors = load_active_generation(processed)
    assert active == reference
    assert manifest.max_chunk_size == 5
    assert index == build_index(raw, root, 5)
    encoder.segment_chunks.assert_called_once_with(index.chunks)
    assert data.segments == segment_chunks(index.chunks)
    assert torch.equal(vectors, encode_segments(data.segments))


def test_forced_rebuild_reencodes_unchanged_corpus(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Re-encode every chunk and keep the previous generation on disk."""
    root, raw, processed, old_reference, old_data, old_vectors = active_corpus
    encoder = fake_encoder()

    reference = rebuild_generation(raw, root, processed, encoder)

    encoder.segment_chunks.assert_called_once_with(old_data.chunks)
    encoder.encode_segments.assert_called_once_with(old_data.segments)
    active, _, _, data, vectors = load_active_generation(processed)
    assert active == reference
    assert reference != old_reference
    assert data == old_data
    assert torch.equal(vectors, old_vectors)
    assert (processed / "generations" / old_reference.generation_id).is_dir()


@pytest.mark.parametrize("stage", ["encoding", "saving"])
def test_forced_rebuild_failure_preserves_active_generation(
    active_corpus: tuple[
        Path, Path, Path, GenerationReference, SemanticIndexData, torch.Tensor,
    ],
    stage: str,
) -> None:
    """Keep the previous published state when full reconstruction fails."""
    root, raw, processed, old_reference, old_data, old_vectors = active_corpus
    original_reference = (processed / "current.json").read_bytes()
    encoder = fake_encoder()
    if stage == "encoding":
        encoder.encode_segments.side_effect = RuntimeError("Encoding failed")
        with pytest.raises(RuntimeError, match="Encoding failed"):
            rebuild_generation(raw, root, processed, encoder)
    else:
        with patch(
            "src.generations.save_semantic_index",
            side_effect=OSError("Disk full"),
        ):
            with pytest.raises(OSError, match="Disk full"):
                rebuild_generation(raw, root, processed, encoder)

    assert (processed / "current.json").read_bytes() == original_reference
    active, _, _, data, vectors = load_active_generation(processed)
    assert active == old_reference
    assert data == old_data
    assert torch.equal(vectors, old_vectors)

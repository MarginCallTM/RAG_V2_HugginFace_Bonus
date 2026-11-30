"""Verify generation consistency and preparation without model loading."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

from src.embeddings import EmbeddingConfig, TokenSegment
from src.generations import (
    GenerationReference,
    activate_generation,
    create_generation,
    load_active_generation,
    prepare_generation,
    validate_generation,
)
from src.indexer import load_index
from src.manifest import (
    CorpusManifest,
    FileFingerprint,
    fingerprint,
    load_manifest,
)
from src.models import Chunk, ChunkIndex
from src.semantic_index import (
    SemanticIndexData,
    SemanticIndexMetaData,
    load_semantic_index,
)


@pytest.fixture
def generation_data() -> tuple[
    CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
]:
    """Represent a complete file in two chunks plus an empty file."""
    manifest = CorpusManifest(
        max_chunk_size=5,
        files=[
            FileFingerprint(
                file_path="a.txt", content_hash=fingerprint("Hello!"),
            ),
            FileFingerprint(
                file_path="empty.txt", content_hash=fingerprint(""),
            ),
        ],
    )
    chunks = [
        Chunk(
            file_path="a.txt", first_character_index=start,
            last_character_index=end, text=text,
        )
        for start, end, text in [(0, 5, "Hello"), (5, 6, "!")]
    ]
    index = ChunkIndex(max_chunk_size=5, chunks=chunks)
    data = SemanticIndexData(
        metadata=SemanticIndexMetaData(
            encoder_config=EmbeddingConfig(), dimension=2,
            chunk_count=2, segment_count=2,
        ),
        chunks=chunks,
        segments=[
            TokenSegment(
                chunk_position=position, segment_position=0,
                input_ids=[101, 200 + position, 102],
            )
            for position in range(2)
        ],
    )
    return manifest, index, data, torch.eye(2, dtype=torch.float32)


def test_create_generation_is_isolated_and_inactive(tmp_path: Path) -> None:
    """Allocate separate directories without creating an active reference."""
    first, first_dir = create_generation(tmp_path)
    second, second_dir = create_generation(tmp_path)

    assert first != second
    assert first_dir == tmp_path / "generations" / first.generation_id
    assert first_dir.is_dir()
    assert second_dir.is_dir()
    assert not (tmp_path / "current.json").exists()


@pytest.mark.parametrize("identifier", ["../outside", "", "A" * 32, "0" * 31])
def test_generation_reference_rejects_invalid_ids(identifier: str) -> None:
    """Keep generation identifiers within the supported safe format."""
    with pytest.raises(ValidationError):
        GenerationReference(generation_id=identifier)


@pytest.mark.parametrize("existing_active", [False, True])
def test_prepare_round_trip_preserves_active_reference(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    existing_active: bool,
) -> None:
    """Save all artifacts exactly while leaving the active reference alone."""
    manifest, index, data, vectors = generation_data
    active = tmp_path / "current.json"
    old_reference = GenerationReference(
        generation_id="a" * 32,
    ).model_dump_json()
    if existing_active:
        active.write_text(old_reference, encoding="utf-8")

    reference, directory = prepare_generation(tmp_path, *generation_data)

    assert directory == tmp_path / "generations" / reference.generation_id
    assert load_manifest(directory / "manifest.json") == manifest
    assert load_index(directory) == index
    restored_data, restored_vectors = load_semantic_index(
        directory / "semantic_index.pt",
    )
    assert restored_data == data
    assert torch.equal(restored_vectors, vectors)
    if existing_active:
        assert active.read_text(encoding="utf-8") == old_reference
    else:
        assert not active.exists()


@pytest.mark.parametrize(
    "problem,message",
    [
        ("size", "chunk sizes differ"),
        ("semantic", "Lexical and semantic chunks differ"),
        ("unknown-file", "manifest"),
        ("gap", "cover each file"),
        ("overlap", "cover each file"),
        ("hash", "fingerprint"),
        ("missing-content", "fingerprint"),
        ("vectors", "unit L2 norms"),
    ],
)
def test_prepare_rejects_inconsistent_data_before_creating_directory(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    problem: str,
    message: str,
) -> None:
    """Reject artifacts that do not describe the same corpus state."""
    manifest, index, data, vectors = generation_data
    if problem == "size":
        manifest.max_chunk_size = 6
    elif problem == "semantic":
        data = data.model_copy(deep=True)
        data.chunks[0].text = "World"
    elif problem == "unknown-file":
        manifest.files[0].file_path = "other.txt"
    elif problem in ("gap", "overlap"):
        start = 6 if problem == "gap" else 4
        index.chunks[1] = Chunk(
            file_path="a.txt", first_character_index=start,
            last_character_index=start + 1, text="!",
        )
        data.chunks = index.chunks
    elif problem == "hash":
        manifest.files[0].content_hash = fingerprint("World!")
    elif problem == "missing-content":
        manifest.files.append(FileFingerprint(
            file_path="missing.txt", content_hash=fingerprint("Missing"),
        ))
    else:
        vectors = vectors * 2

    with pytest.raises(ValueError, match=message):
        prepare_generation(tmp_path, manifest, index, data, vectors)

    assert not (tmp_path / "generations").exists()


@pytest.mark.parametrize(
    "operation", ["save_manifest", "save_index", "save_semantic_index"],
)
def test_write_failure_preserves_previous_generation(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    operation: str,
) -> None:
    """Leave the active reference and the previous artifacts untouched."""
    previous, previous_dir = prepare_generation(tmp_path, *generation_data)
    active = tmp_path / "current.json"
    active.write_text(previous.model_dump_json(), encoding="utf-8")
    original_reference = active.read_bytes()
    original_files = {
        path.name: path.read_bytes() for path in previous_dir.iterdir()
    }

    with patch(
        f"src.generations.{operation}", side_effect=OSError("Disk full"),
    ):
        with pytest.raises(OSError, match="Disk full"):
            prepare_generation(tmp_path, *generation_data)

    assert active.read_bytes() == original_reference
    assert {
        path.name: path.read_bytes() for path in previous_dir.iterdir()
    } == original_files
    assert len(list((tmp_path / "generations").iterdir())) == 2


def test_prepare_rejects_altered_reloaded_vectors(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Reject valid but different vectors observed during the reload check."""
    _, _, data, vectors = generation_data
    with patch(
        "src.generations.load_semantic_index", return_value=(data, -vectors),
    ):
        with pytest.raises(ValueError, match="differs from the prepared data"):
            prepare_generation(tmp_path, *generation_data)

    assert not (tmp_path / "current.json").exists()


def test_validate_generation_accepts_empty_tracked_file(
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Allow a manifest entry without chunks when its text is empty."""
    validate_generation(*generation_data)


def test_activate_publishes_then_switches_complete_generations(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Switch active generations without rewriting the old artifacts."""
    first, first_dir = prepare_generation(tmp_path, *generation_data)
    original_files = {
        path.name: path.read_bytes() for path in first_dir.iterdir()
    }
    target = activate_generation(tmp_path, first)
    assert target == tmp_path / "current.json"
    assert GenerationReference.model_validate_json(
        target.read_text(),
    ) == first

    second, _ = prepare_generation(tmp_path, *generation_data)
    assert GenerationReference.model_validate_json(
        target.read_text(),
    ) == first
    activate_generation(tmp_path, second)

    assert GenerationReference.model_validate_json(
        target.read_text(),
    ) == second
    assert not (tmp_path / "current.json.tmp").exists()
    assert {
        path.name: path.read_bytes() for path in first_dir.iterdir()
    } == original_files


@pytest.mark.parametrize("problem", ["missing", "incomplete", "incoherent"])
def test_activate_rejects_unready_generation(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    problem: str,
) -> None:
    """Keep the active reference when candidate validation fails."""
    first, _ = prepare_generation(tmp_path, *generation_data)
    target = activate_generation(tmp_path, first)
    original_reference = target.read_bytes()

    if problem == "missing":
        candidate = GenerationReference(generation_id="f" * 32)
    elif problem == "incomplete":
        candidate, _ = create_generation(tmp_path)
    else:
        candidate, directory = prepare_generation(tmp_path, *generation_data)
        manifest = load_manifest(directory / "manifest.json")
        manifest.files[0].content_hash = fingerprint("Changed")
        (directory / "manifest.json").write_text(
            manifest.model_dump_json(), encoding="utf-8",
        )

    with pytest.raises((OSError, ValueError)):
        activate_generation(tmp_path, candidate)

    assert target.read_bytes() == original_reference
    assert not (tmp_path / "current.json.tmp").exists()


@pytest.mark.parametrize("operation", ["write_text", "replace"])
def test_activation_io_failure_keeps_previous_reference(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    operation: str,
) -> None:
    """Preserve the old pointer if temporary writing or replacement fails."""
    first, _ = prepare_generation(tmp_path, *generation_data)
    target = activate_generation(tmp_path, first)
    original_reference = target.read_bytes()
    second, _ = prepare_generation(tmp_path, *generation_data)

    with patch.object(Path, operation, side_effect=OSError("Write failed")):
        with pytest.raises(OSError, match="Write failed"):
            activate_generation(tmp_path, second)

    assert target.read_bytes() == original_reference
    assert GenerationReference.model_validate_json(
        target.read_text(),
    ) == first


def test_activation_revalidates_mutated_reference(tmp_path: Path) -> None:
    """Reject an identifier modified after initial Pydantic validation."""
    reference = GenerationReference(generation_id="a" * 32)
    reference.generation_id = "../outside"

    with patch("src.generations.load_manifest") as load:
        with pytest.raises(ValidationError):
            activate_generation(tmp_path, reference)

    load.assert_not_called()
    assert not (tmp_path / "current.json").exists()


def test_load_active_generation_round_trip(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Return the active reference and all matching artifacts."""
    reference, _ = prepare_generation(tmp_path, *generation_data)
    activate_generation(tmp_path, reference)

    restored, manifest, index, data, vectors = load_active_generation(tmp_path)

    assert restored == reference
    assert manifest == generation_data[0]
    assert index == generation_data[1]
    assert data == generation_data[2]
    assert torch.equal(vectors, generation_data[3])


def test_load_stays_on_initial_generation_during_pointer_switch(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
) -> None:
    """Finish reading A even when current.json switches to B mid-read."""
    manifest, index, data, vectors = generation_data
    first, first_dir = prepare_generation(tmp_path, *generation_data)
    second, _ = prepare_generation(tmp_path, manifest, index, data, -vectors)
    activate_generation(tmp_path, first)

    def switch_after_manifest(path: Path) -> CorpusManifest:
        loaded = load_manifest(path)
        temporary = tmp_path / "current.json.tmp"
        temporary.write_text(second.model_dump_json(), encoding="utf-8")
        temporary.replace(tmp_path / "current.json")
        return loaded

    with (
        patch(
            "src.generations.load_manifest", side_effect=switch_after_manifest,
        ) as manifest_load,
        patch("src.generations.load_index", wraps=load_index) as index_load,
        patch(
            "src.generations.load_semantic_index", wraps=load_semantic_index,
        ) as semantic_load,
    ):
        restored, _, _, _, restored_vectors = load_active_generation(tmp_path)

    manifest_load.assert_called_once_with(first_dir / "manifest.json")
    index_load.assert_called_once_with(first_dir)
    semantic_load.assert_called_once_with(first_dir / "semantic_index.pt")
    assert restored == first
    assert torch.equal(restored_vectors, vectors)
    next_reference, _, _, _, next_vectors = load_active_generation(tmp_path)
    assert next_reference == second
    assert torch.equal(next_vectors, -vectors)


def test_load_missing_active_reference_raises(tmp_path: Path) -> None:
    """Report absence rather than silently creating an index."""
    with pytest.raises(FileNotFoundError):
        load_active_generation(tmp_path)


@pytest.mark.parametrize(
    "payload", ["{", '{"generation_id": "../outside"}'],
)
def test_load_rejects_invalid_active_reference(
    tmp_path: Path, payload: str,
) -> None:
    """Reject invalid JSON and unsafe identifiers before loading artifacts."""
    (tmp_path / "current.json").write_text(payload, encoding="utf-8")
    with patch("src.generations.load_manifest") as load:
        with pytest.raises(ValidationError):
            load_active_generation(tmp_path)

    load.assert_not_called()


@pytest.mark.parametrize("problem", ["missing-artifact", "incoherent"])
def test_load_rejects_broken_active_generation(
    tmp_path: Path,
    generation_data: tuple[
        CorpusManifest, ChunkIndex, SemanticIndexData, torch.Tensor,
    ],
    problem: str,
) -> None:
    """Surface damage to an active generation without changing its pointer."""
    reference, directory = prepare_generation(tmp_path, *generation_data)
    target = activate_generation(tmp_path, reference)
    original_reference = target.read_bytes()
    if problem == "missing-artifact":
        (directory / "chunks.json").rename(directory / "chunks.unavailable")
    else:
        manifest = load_manifest(directory / "manifest.json")
        manifest.files[0].content_hash = fingerprint("Different content")
        (directory / "manifest.json").write_text(
            manifest.model_dump_json(), encoding="utf-8",
        )

    with pytest.raises((OSError, ValueError)):
        load_active_generation(tmp_path)

    assert target.read_bytes() == original_reference

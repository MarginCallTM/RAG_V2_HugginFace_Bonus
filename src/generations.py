"""Prepare isolated directories for index generations."""

import torch

from pathlib import Path
from uuid import uuid4
from pydantic import BaseModel, Field

from src.indexer import load_index, save_index
from src.manifest import (
    CorpusManifest,
    fingerprint,
    load_manifest,
    save_manifest,
)
from src.models import ChunkIndex
from src.semantic_index import (
    SemanticIndexData,
    load_semantic_index,
    save_semantic_index,
    validate_embeddings,
)


class GenerationReference(BaseModel):
    """Identify one generation inside the index storage directory."""

    generation_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def create_generation(
    processed_dir: Path,
) -> tuple[GenerationReference, Path]:
    """Create a new generation directory without activing it."""
    reference = GenerationReference(
        generation_id=uuid4().hex,
    )

    directory = (
        processed_dir / "generations" / reference.generation_id
    )
    directory.mkdir(parents=True, exist_ok=False)

    return reference, directory


def validate_generation(
    manifest: CorpusManifest,
    index: ChunkIndex,
    semantic_data: SemanticIndexData,
    vectors: torch.Tensor,
) -> None:
    """Check that the generation artifact describe the same corpus"""
    if manifest.max_chunk_size != index.max_chunk_size:
        raise ValueError("Manifest and index chunk sizes differ")

    if semantic_data.chunks != index.chunks:
        raise ValueError("Lexical and semantic chunks differ")

    validate_embeddings(semantic_data, vectors)

    text_parts: dict[str, list[str]] = {
        file.file_path: []
        for file in manifest.files
    }
    next_offsets = dict.fromkeys(text_parts, 0)

    for chunk in index.chunks:
        path = chunk.file_path

        if path not in text_parts:
            raise ValueError("Chunk file is absent form the manifest")

        if chunk.first_character_index != next_offsets[path]:
            raise ValueError("Chunk must cover each file continously")

        text_parts[path].append(chunk.text)
        next_offsets[path] = chunk.last_character_index

    for file in manifest.files:
        reconstructed_text = "".join(text_parts[file.file_path])

        if fingerprint(reconstructed_text) != file.content_hash:
            raise ValueError("Chunks do not match the manifest fingerprint")


def prepare_generation(
    processed_dir: Path,
    manifest: CorpusManifest,
    index: ChunkIndex,
    semantic_data: SemanticIndexData,
    vectors: torch.Tensor,
) -> tuple[GenerationReference, Path]:
    """Save and reload a complete generation without activating it."""
    validate_generation(manifest, index, semantic_data, vectors)

    reference, directory = create_generation(processed_dir)

    save_manifest(manifest, directory / "manifest.json")
    save_index(index, directory)
    save_semantic_index(
        semantic_data,
        vectors,
        directory / "semantic_index.pt",
    )

    restored_manifest = load_manifest(directory / "manifest.json")
    restored_index = load_index(directory)
    restored_data, restored_vectors = load_semantic_index(
        directory / "semantic_index.pt",
    )

    validate_generation(
        restored_manifest,
        restored_index,
        restored_data,
        restored_vectors,
    )

    if (
        restored_manifest != manifest
        or restored_index != index
        or restored_data != semantic_data
        or not torch.equal(restored_vectors, vectors)
    ):
        raise ValueError("Saved generation differs from the prepared data")

    return reference, directory


def activate_generation(
    processed_dir: Path,
    reference: GenerationReference,
) -> Path:
    """Validate a saved generation and publish its active reference."""
    reference = GenerationReference.model_validate(
        reference.model_dump(),
    )

    directory = (
        processed_dir / "generations" / reference.generation_id
    )

    manifest = load_manifest(directory / "manifest.json")
    index = load_index(directory)
    semantic_data, vectors = load_semantic_index(
        directory / "semantic_index.pt",
    )

    validate_generation(
        manifest,
        index,
        semantic_data,
        vectors,
    )

    target = processed_dir / "current.json"
    temporary = processed_dir / "current.json.tmp"

    temporary.write_text(
        reference.model_dump_json(indent=2),
        encoding="utf-8",
    )
    temporary.replace(target)

    return target


def load_active_generation(
    processed_dir: Path,
) -> tuple[
    GenerationReference,
    CorpusManifest,
    ChunkIndex,
    SemanticIndexData,
    torch.Tensor,
]:
    """Load one active generation and validate its artifacts."""
    serialized = (processed_dir / "current.json").read_text(
        encoding="utf-8",
    )
    reference = GenerationReference.model_validate_json(serialized)

    directory = (
        processed_dir / "generations" / reference.generation_id
    )

    manifest = load_manifest(directory / "manifest.json")
    index = load_index(directory)
    semantic_data, vectors = load_semantic_index(
        directory / "semantic_index.pt",
    )

    validate_generation(
        manifest,
        index,
        semantic_data,
        vectors,
    )

    return reference, manifest, index, semantic_data, vectors

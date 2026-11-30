"""Coordinate incremental indexing and generation publication"""

from pathlib import Path

from src.embeddings import SemanticEncoder
from src.generations import (
    GenerationReference,
    activate_generation,
    load_active_generation,
    prepare_generation,
)

from src.incremental import map_reusable_chunks, update_chunk_index
from src.manifest import (
    ManifestDiff,
    build_manifest,
    compare_manifest,
    requires_full_rebuild,
)
from src.semantic_incremental import update_semantic_index
from src.indexer import build_index
from src.semantic_index import SemanticIndexData, SemanticIndexMetaData


def create_initial_generation(
    raw_dir: Path,
    project_root: Path,
    processed_dir: Path,
    encoder: SemanticEncoder,
    max_chunk_size: int = 2000,
) -> GenerationReference:
    """Build and activate the first complete index generation."""
    if (processed_dir / "current.json").exists():
        raise ValueError("An active generation reference already exists")

    return rebuild_generation(
        raw_dir, project_root, processed_dir, encoder, max_chunk_size,
    )


def rebuild_generation(
    raw_dir: Path,
    project_root: Path,
    processed_dir: Path,
    encoder: SemanticEncoder,
    max_chunk_size: int = 2000,
) -> GenerationReference:
    """Rebuild all data and publish it only after successful preparation."""
    manifest = build_manifest(
        raw_dir,
        project_root,
        max_chunk_size,
    )
    index = build_index(
        raw_dir,
        project_root,
        max_chunk_size,
    )

    segments = encoder.segment_chunks(index.chunks)
    vectors = encoder.encode_segments(segments)

    semantic_data = SemanticIndexData(
        metadata=SemanticIndexMetaData(
            encoder_config=encoder.config,
            dimension=encoder.dimension,
            chunk_count=len(index.chunks),
            segment_count=len(segments),
        ),
        chunks=index.chunks,
        segments=segments,
    )

    reference, _directory = prepare_generation(
        processed_dir,
        manifest,
        index,
        semantic_data,
        vectors,
    )

    activate_generation(processed_dir, reference)

    return reference


def update_active_generation(
    raw_dir: Path,
    project_root: Path,
    processed_dir: Path,
    encoder: SemanticEncoder,
    max_chunk_size: int = 2000,
) -> tuple[GenerationReference, ManifestDiff]:
    """Update an existing generation and activate it after validation"""
    (
        _previous_reference,
        previous_manifest,
        previous_index,
        previous_data,
        previous_vectors,
    ) = load_active_generation(processed_dir)

    current_manifest = build_manifest(
        raw_dir,
        project_root,
        max_chunk_size,
    )
    changes = compare_manifest(previous_manifest, current_manifest)

    current_index = update_chunk_index(
        previous_index,
        previous_manifest,
        current_manifest,
        project_root,
    )

    reusable_paths = set(changes.unchanged)

    if requires_full_rebuild(previous_manifest, current_manifest):
        reusable_paths.clear()

    old_to_new = map_reusable_chunks(
        previous_index,
        current_index,
        reusable_paths,
    )

    semantic_data, vectors = update_semantic_index(
        previous_data,
        previous_vectors,
        current_index,
        old_to_new,
        encoder,
    )

    reference, _directory = prepare_generation(
        processed_dir,
        current_manifest,
        current_index,
        semantic_data,
        vectors,
    )

    activate_generation(processed_dir, reference)

    return reference, changes

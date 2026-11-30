"""Compare incremental and full semantic encoding on CPU"""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.embeddings import EmbeddingConfig, SemanticEncoder
from src.incremental import map_reusable_chunks, update_chunk_index
from src.indexer import build_index
from src.manifest import build_manifest, compare_manifest
from src.semantic_incremental import update_semantic_index
from src.semantic_index import SemanticIndexData, SemanticIndexMetaData


def main() -> None:
    """Modify one file and compare reused vectors with a full rebuild."""
    project_root = Path.cwd()
    experiments_dir = (
        project_root / "data/output/experiments/incremental"
    )
    experiments_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MiniLM on CPU...", flush=True)
    encoder = SemanticEncoder(EmbeddingConfig(batch_size=2))

    with TemporaryDirectory(dir=experiments_dir) as directory:
        raw_dir = Path(directory)

        (raw_dir / "cache.txt").write_text(
            "Reduce the memory allocated to the cache\n",
            encoding="utf-8",
        )

        (raw_dir / "server.txt").write_text(
            "The HTTP server listens on port 8000\n",
            encoding="utf-8",
        )

        previous_manifest = build_manifest(raw_dir, project_root)
        previous_index = build_index(raw_dir, project_root)

        print("\nEncoding the initial corpus...", flush=True)
        previous_segments = encoder.segment_chunks(previous_index.chunks)
        previous_vectors = encoder.encode_segments(previous_segments)

        previous_data = SemanticIndexData(
            metadata=SemanticIndexMetaData(
                encoder_config=encoder.config,
                dimension=encoder.dimension,
                chunk_count=len(previous_index.chunks),
                segment_count=len(previous_segments),
            ),
            chunks=previous_index.chunks,
            segments=previous_segments,
        )

        (raw_dir / "server.txt").write_text(
            "The HTTP server listens on port 9000\n",
            encoding="utf-8",
        )

        current_manifest = build_manifest(raw_dir, project_root)
        changes = compare_manifest(previous_manifest, current_manifest)

        current_index = update_chunk_index(
            previous_index,
            previous_manifest,
            current_manifest,
            project_root,
        )

        old_to_new = map_reusable_chunks(
            previous_index,
            current_index,
            set(changes.unchanged),
        )

        print("\nEncoding the incremental update...", flush=True)
        updated_data, updated_vectors = update_semantic_index(
            previous_data,
            previous_vectors,
            current_index,
            old_to_new,
            encoder,
        )

        print("\nEncoding a full rebuild for comparaison...", flush=True)
        full_index = build_index(raw_dir, project_root)
        full_segments = encoder.segment_chunks(full_index.chunks)
        full_vectors = encoder.encode_segments(full_segments)

        retained_extactly = True

        for old_row, segment in enumerate(previous_data.segments):
            if segment.chunk_position not in old_to_new:
                continue

            new_chunk_position = old_to_new[segment.chunk_position]

            for new_row, updated_segment in enumerate(updated_data.segments):
                if (
                    updated_segment.chunk_position == new_chunk_position
                    and updated_segment.segment_position
                    == segment.segment_position
                ):
                    retained_extactly = retained_extactly and torch.equal(
                        previous_vectors[old_row],
                        updated_vectors[new_row],
                    )
                    break
            else:
                retained_extactly = False

        print("\nDetected changes:")
        print(changes.model_dump_json(indent=2))
        print("Reusable chunk positions:", old_to_new)
        print("Same chunks:", updated_data.chunks == full_index.chunks)
        print("Same segments:", updated_data.segments == full_segments)
        print("Retained vectors exactly preserved:", retained_extactly)
        print(
            "Vectors close to full rebuild:",
            torch.allclose(
                updated_vectors,
                full_vectors,
                rtol=1e-4,
                atol=1e-5,
            ),
        )
        print(
            "Maximum absolute difference:",
            (updated_vectors - full_vectors).abs().max().item(),
        )


if __name__ == "__main__":
    main()

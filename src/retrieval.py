"""Select a retrieval method through a shared search interface."""

from pathlib import Path
from typing import (
    Protocol,
    Literal,
    cast
)
from src.models import ScoredChunk, ChunkIndex


class SearchRetriever(Protocol):
    """Describe the search interface shared by retrieval methods."""

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        """Return ranked chunks with their scores."""
        ...


def load_retriever(
        method: str,
        processed_dir: Path,
        semantic_index_path: Path,
) -> SearchRetriever:
    """Load a retriever from the active generation or legacy index paths.

    An active generation supplies both index paths. A conflicting explicit
    semantic path is rejected rather than mixing generations.
    """
    if method not in ("bm25", "semantic", "hybrid"):
        raise ValueError("Method must be bm25 or semantic or hybrid")

    generation_id: str | None = None
    generation_index: ChunkIndex | None = None
    query_cache_dir = processed_dir / "cache" / "queries"
    cache_dir = processed_dir / "cache" / "bm25"
    if (processed_dir / "current.json").exists():
        from src.generations import load_active_generation

        reference, _, generation_index, _, _ = load_active_generation(
            processed_dir,
        )
        generation_id = reference.generation_id
        directory = processed_dir / "generations" / reference.generation_id
        active_semantic_path = directory / "semantic_index.pt"

        if method != "bm25":
            allowed_paths = (
                Path("data/processed/semantic_index.pt"),
                processed_dir / "semantic_index.pt",
                active_semantic_path,
            )
            if semantic_index_path.resolve() not in {
                path.resolve() for path in allowed_paths
            }:
                raise ValueError(
                    "An active generation cannot use an external semantic "
                    "index; use its semantic_index.pt or the default path"
                )

        processed_dir = directory
        semantic_index_path = active_semantic_path

    def with_search_cache(
            retriever: SearchRetriever,
    ) -> SearchRetriever:
        """Wrap retrieval when a validated generation is available."""
        if generation_id is None or generation_index is None:
            return retriever

        from src.query_cache_service import CachedSearchRetriever

        return CachedSearchRetriever(
            retriever=retriever,
            index=generation_index,
            generation_id=generation_id,
            method=cast(
                Literal["bm25", "semantic", "hybrid"],
                method,
            ),
            directory=query_cache_dir,
        )

    if method == "bm25":
        from src.indexer import load_index
        from src.retriever import Retriever

        index = load_index(processed_dir)

        if generation_id is None:
            return Retriever(index)

        from src.lexical_cache_service import load_cached_retriever

        lexical = load_cached_retriever(
            index,
            generation_id,
            cache_dir / f"{generation_id}.json",
        )
        return with_search_cache(lexical)

    if method == "semantic":
        from src.semantic_retriever import SemanticRetriever

        return with_search_cache(
            SemanticRetriever(semantic_index_path),
        )

    if method == "hybrid":
        from src.hybrid_retriever import HybridRetriever
        from src.indexer import load_index
        from src.retriever import Retriever
        from src.semantic_retriever import SemanticRetriever

        index = load_index(processed_dir)
        semantic = SemanticRetriever(semantic_index_path)

        if index.chunks != semantic.data.chunks:
            raise ValueError(
                "Hybrid retrieval requires matching lexical "
                "and semantic corpus chunks"
            )

        if generation_id is None:
            lexical = Retriever(index)
        else:
            from src.lexical_cache_service import load_cached_retriever

            lexical = load_cached_retriever(
                index,
                generation_id,
                cache_dir / f"{generation_id}.json",
            )
        hybrid = HybridRetriever(
            lexical=lexical,
            semantic=semantic,
            candidate_k=20,
            rank_constant=0,
            lexical_weight=0.65,
            semantic_weight=0.35,
        )
        return with_search_cache(hybrid)

    raise ValueError("Method must be bm25 or semantic or hybrid")

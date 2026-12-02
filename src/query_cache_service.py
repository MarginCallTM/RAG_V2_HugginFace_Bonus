"""Connect search-result caching to retrieval configuration"""

import logging
from pathlib import Path
from typing import Literal
from pydantic import JsonValue


from src.retrieval import SearchRetriever
from src.models import ChunkIndex, ScoredChunk
from src.query_cache import (
    SearchCacheEntry,
    SearchCacheKey,
    load_search_cache,
    save_search_cache,
)


logger = logging.getLogger(__name__)


def search_cache_settings(
    retriever: SearchRetriever,
) -> dict[str, JsonValue]:
    """Capture the actual settings affecting search results."""
    from src.hybrid_retriever import HybridRetriever
    from src.index_cache import rank_bm25_version
    from src.retriever import Retriever
    from src.semantic_retriever import SemanticRetriever

    if isinstance(retriever, Retriever):
        return {
            "tokenizer_version": 1,
            "library_version": rank_bm25_version(),
            "k1": retriever.bm25.k1,
            "b": retriever.bm25.b,
            "epsilon": retriever.bm25.epsilon,
        }

    if isinstance(retriever, SemanticRetriever):
        return {
            "semantic_metadata": retriever.data.metadata.model_dump(
                mode="json",
            ),
        }

    if isinstance(retriever, HybridRetriever):
        return {
            "lexical": search_cache_settings(retriever.lexical),
            "semantic": search_cache_settings(retriever.semantic),
            "candidate_k": retriever.candidate_k,
            "rank_constant": retriever.rank_constant,
            "lexical_weight": retriever.lexical_weight,
            "semantic_weight": retriever.semantic_weight,
        }

    raise ValueError("Unsupported retriever for search caching")


class CachedSearchRetriever:
    """Reuse saved results before executing a search"""

    def __init__(
        self,
        retriever: SearchRetriever,
        index: ChunkIndex,
        generation_id: str,
        method: Literal["bm25", "semantic", "hybrid"],
        directory: Path,
    ) -> None:
        """Keep the retriever and its generation's source chunks."""
        self.retriever = retriever
        self.generation_id = generation_id
        self.method = method
        self.directory = directory

        self.sources = {
            (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            ): chunk
            for chunk in index.chunks
        }

    def validate_sources(self, entry: SearchCacheEntry) -> None:
        """Reject unknow, modified or duplicate source chunks."""
        seen: set[tuple[str, int, int]] = set()

        for result in entry.results:
            chunk = result.chunk
            source = (
                chunk.file_path,
                chunk.first_character_index,
                chunk.last_character_index,
            )

            if self.sources.get(source) != chunk:
                raise ValueError("Cached chunk does not match the index")

            if source in seen:
                raise ValueError("Duplicate cached source")

            seen.add(source)

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        """Restore matching results or execute and save the search"""
        key = SearchCacheKey(
            generation_id=self.generation_id,
            query=query,
            method=self.method,
            k=k,
            settings=search_cache_settings(self.retriever),
        )

        try:
            entry = load_search_cache(key, self.directory)
            self.validate_sources(entry)
        except FileNotFoundError:
            logger.info("Search cache miss")
        except (OSError, ValueError) as error:
            logger.warning("Search cache unusable: %s", error)
        else:
            logger.info("Search cache hit")
            return entry.results

        results = self.retriever.search(query, k=k)
        entry = SearchCacheEntry(key=key, results=results)
        self.validate_sources(entry)

        try:
            save_search_cache(entry, self.directory)
        except OSError as error:
            logger.warning("Could not save search cache: %s", error)

        return results

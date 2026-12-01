"""Load lexical retrieval from cache or rebuild its statistics"""

import logging
from pathlib import Path

from src.index_cache import (
    LexicalCacheMetadata,
    extract_lexical_cache,
    load_lexical_cache,
    save_lexical_cache,
)
from src.models import ChunkIndex
from src.retriever import Retriever

logger = logging.getLogger(__name__)


def load_cached_retriever(
    index: ChunkIndex,
    generation_id: str,
    cache_path: Path,
    k1: float = 1.5,
    b: float = 0.75,
) -> Retriever:
    """Reuse compatible BM25 statistics or build and save them."""
    expected = LexicalCacheMetadata(
        generation_id=generation_id,
        k1=k1,
        b=b,
    )

    try:
        cache = load_lexical_cache(cache_path)
        retriever = Retriever.from_cache(index, cache, expected)
    except FileNotFoundError:
        logger.info("BM25 cache missing; rebuilding statistics")
    except (OSError, ValueError) as error:
        logger.warning("BM25 cache unusable; rebuilding: %s", error)
    else:
        logger.info("BM25 cache restored")
        return retriever

    retriever = Retriever(index, k1=k1, b=b)

    cache = extract_lexical_cache(
        retriever.bm25,
        generation_id,
    )

    try:
        save_lexical_cache(cache, cache_path)
    except OSError as error:
        logger.warning("Could not save BM25 cache: %s", error)

    return retriever

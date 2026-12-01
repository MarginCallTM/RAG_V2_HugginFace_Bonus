"""Extract prepared BM25 statistics without writing a cache file."""

from rank_bm25 import BM25Okapi
from pathlib import Path
from src.index_cache import (
    LexicalCacheMetadata,
    extract_lexical_cache,
    load_lexical_cache,
    restore_lexical_cache,
    save_lexical_cache,
)
from src.tokenizer import tokenize
import numpy as np


def main() -> None:
    """COnvert a prepared BM25 object into validated cache data."""
    passages = [
        "server memory memory",
        "server port",
        "cache memory",
    ]

    tokenized = [tokenize(text) for text in passages]
    bm25 = BM25Okapi(tokenized, k1=1.8, b=0.6)

    cache = extract_lexical_cache(
        bm25,
        generation_id="a" * 32,
    )

    print(cache.model_dump_json(indent=2))
    print("\nSame lengths:", cache.doc_len == bm25.doc_len)
    print("Same frequencies:", cache.doc_freqs == bm25.doc_freqs)
    print("Same IDF:", cache.idf == bm25.idf)
    print("Captured k1:", cache.metadata.k1)
    print("Captured b:", cache.metadata.b)
    target = Path(
        "data/output/experiments/cache/bm25_sample.json"
    )

    save_lexical_cache(cache, target)
    restored = load_lexical_cache(target)

    print("\nSaved cache:", target)
    print("File exists:", target.is_file())
    print("Same cache after reload:", restored == cache)

    expected = LexicalCacheMetadata(
        generation_id="a" * 32,
        k1=1.8,
        b=0.6,
    )
    restored_bm25 = restore_lexical_cache(restored, expected)

    for query in ("port", "cache", "memory", "unknown"):
        terms = tokenize(query)
        original_scores = bm25.get_scores(terms)
        restored_scores = restored_bm25.get_scores(terms)

        print(f"\nQuestion: {query}")
        print("Original scores:", original_scores.tolist())
        print("Restored scores:", restored_scores.tolist())
        print(
            "Same scores:",
            np.array_equal(original_scores, restored_scores),
        )


if __name__ == "__main__":
    main()

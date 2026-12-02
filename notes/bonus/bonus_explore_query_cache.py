"""Explore the identity of cached searches."""

from pathlib import Path

from src.query_cache import (
    SearchCacheKey,
    search_cache_digest,
    SearchCacheEntry,
    load_search_cache,
    save_search_cache,
)
from pydantic import ValidationError

from src.models import Chunk, ScoredChunk


def main() -> None:
    """Compare identical searches and changed fusion settings."""
    saved = SearchCacheKey(
        generation_id="a" * 32,
        query="How can I reduce GPU memory usage?",
        method="hybrid",
        k=5,
        settings={
            "lexical_weight": 0.65,
            "semantic_weight": 0.35,
        },
    )

    identical = SearchCacheKey.model_validate(saved.model_dump())

    changed_payload = saved.model_dump()
    changed_payload["settings"]["lexical_weight"] = 0.5
    changed_payload["settings"]["semantic_weight"] = 0.5

    different_weights = SearchCacheKey.model_validate(changed_payload)

    print("Saved search identity:")
    print(saved.model_dump_json(indent=2))

    print("\nSame search:", saved == identical)
    print("Same identity after changing weight:", saved == different_weights)
    print(
        "Original weights preserved:",
        saved.settings["lexical_weight"] == 0.65,
    )

    saved_digest = search_cache_digest(saved)
    identical_digest = search_cache_digest(identical)
    changed_digest = search_cache_digest(different_weights)

    print("\nSaved digest:", saved_digest)
    print("\nWeight changed on digest:", changed_digest)
    print("Digest length:", len(saved_digest))
    print("Same identity, same digest:", saved_digest == identical_digest)
    print("Changed weights, same digest:", saved_digest == changed_digest)

    reordered = saved.model_dump()
    reordered["settings"] = {
        "semantic_weight": 0.35,
        "lexical_weight": 0.65,
    }
    reordered_key = SearchCacheKey.model_validate(reordered)

    print(
        "Reordered settings, same digest:",
        saved_digest == search_cache_digest(reordered_key),
    )

    texts = [
        "Reduce the memory allocated to the cache.",
        "Configure the HTTP server port.",
    ]

    results = [
        ScoredChunk(
            chunk=Chunk(
                file_path=f"data/raw/example_{position}.txt",
                first_character_index=0,
                last_character_index=len(text),
                text=text,
            ),
            score=score,
        )
        for position, (text, score) in enumerate(
            zip(texts, [0.8, 0.2])
        )
    ]

    entry = SearchCacheEntry(
        key=saved,
        results=results,
    )

    print("\nValid cache entry:")
    print(entry.model_dump_json(indent=2))

    print("\nChecking reversed ranking...")
    try:
        SearchCacheEntry(
            key=saved,
            results=list(reversed(results)),
        )
    except ValidationError as error:
        print("Reversed ranking rejected:", error)

    directory = Path(
        "data/output/experiments/cache/queries"
    )

    saved_path = save_search_cache(entry, directory)
    restored = load_search_cache(saved, directory)

    print("\nSaved cache:", saved_path)
    print("File exists:", saved_path.exists())
    print("Same entry:", restored == entry)
    print("Same identity:", restored.key == saved)
    print("Same ordered results:", restored.results == results)

    wrong_path = directory / (
        f"{search_cache_digest(different_weights)}.json"
    )

    wrong_path.write_text(
        entry.model_dump_json(),
        encoding="utf-8",
    )

    print("\nChecking mismatched search identity...")
    try:
        load_search_cache(different_weights, directory)
    except ValueError as error:
        print("Mismatched identity rejected", error)


if __name__ == "__main__":
    main()

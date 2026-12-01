"""Explore lexical cache compatibility without building an index."""

from src.index_cache import (
    LexicalCacheMetadata,
    is_lexical_cache_compatible,
)


def main() -> None:
    """Compare matching metadata and incompatible settings."""
    saved = LexicalCacheMetadata(generation_id="a" * 32)

    identical = LexicalCacheMetadata(generation_id="a" * 32)
    another_generation = LexicalCacheMetadata(generation_id="b" * 32)
    another_k1 = LexicalCacheMetadata(
        generation_id="a" * 32,
        k1=2.0,
    )

    print("Saved metadata:")
    print(saved.model_dump_json(indent=2))

    print(
        "\nSame settings:",
        is_lexical_cache_compatible(saved, identical),
    )
    print(
        "Different generation:",
        is_lexical_cache_compatible(saved, another_generation),
    )
    print(
        "Different k1:",
        is_lexical_cache_compatible(saved, another_k1),
    )


if __name__ == "__main__":
    main()

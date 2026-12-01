"""Validate lexical cache metadata and statistics without model loading."""

from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from rank_bm25 import BM25Okapi

from src.index_cache import (
    LexicalCacheData,
    LexicalCacheMetadata,
    is_lexical_cache_compatible,
    extract_lexical_cache,
    load_lexical_cache,
    restore_lexical_cache,
    save_lexical_cache,
)
from src.tokenizer import tokenize


@pytest.fixture
def cache_data() -> LexicalCacheData:
    """Capture actual BM25 statistics for the example three-chunk corpus."""
    corpus = [
        tokenize(text)
        for text in ("server memory memory", "server port", "cache memory")
    ]
    bm25 = BM25Okapi(corpus)
    return LexicalCacheData(
        metadata=LexicalCacheMetadata(generation_id="a" * 32),
        corpus_size=bm25.corpus_size,
        doc_len=bm25.doc_len,
        avgdl=bm25.avgdl,
        doc_freqs=bm25.doc_freqs,
        idf=bm25.idf,
        average_idf=bm25.average_idf,
    )


def test_real_bm25_statistics_and_json_round_trip(
    cache_data: LexicalCacheData,
) -> None:
    """Accept library-generated statistics, including zero IDF weights."""
    assert cache_data.corpus_size == 3
    assert cache_data.doc_len == [3, 2, 2]
    assert cache_data.doc_freqs[0] == {"server": 1, "memory": 2}
    assert cache_data.idf["memory"] == pytest.approx(0.0)
    assert cache_data.metadata.library_version == version("rank-bm25")
    restored = LexicalCacheData.model_validate_json(
        cache_data.model_dump_json(),
    )
    assert restored == cache_data


def test_identical_cache_metadata_is_compatible() -> None:
    """Accept independently constructed metadata with identical values."""
    saved = LexicalCacheMetadata(generation_id="a" * 32)
    expected = LexicalCacheMetadata(generation_id="a" * 32)
    assert is_lexical_cache_compatible(saved, expected)


@pytest.mark.parametrize(
    "changes",
    [
        {"generation_id": "b" * 32},
        {"library_version": "different-version"},
        {"k1": 2.0},
        {"b": 0.5},
        {"epsilon": 0.1},
    ],
    ids=["generation", "library", "k1", "b", "epsilon"],
)
def test_changed_metadata_invalidates_cache(changes: dict[str, Any]) -> None:
    """Require every supported preparation setting to match."""
    saved = LexicalCacheMetadata(generation_id="a" * 32)
    payload = saved.model_dump()
    payload.update(changes)
    expected = LexicalCacheMetadata.model_validate(payload)

    assert not is_lexical_cache_compatible(saved, expected)
    assert not is_lexical_cache_compatible(expected, saved)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generation_id", "../outside"),
        ("format_version", 2),
        ("tokenizer_version", 2),
        ("library_version", ""),
        ("k1", 0),
        ("k1", float("nan")),
        ("b", -0.1),
        ("b", 1.1),
        ("epsilon", -1),
        ("epsilon", float("inf")),
    ],
)
def test_metadata_rejects_invalid_values(field: str, value: Any) -> None:
    """Reject unsupported versions, invalid identities and numeric settings."""
    payload = LexicalCacheMetadata(generation_id="a" * 32).model_dump()
    payload[field] = value
    with pytest.raises(ValidationError):
        LexicalCacheMetadata.model_validate(payload)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"corpus_size": 0}, "corpus_size"),
        ({"corpus_size": 4}, "Statistics count"),
        ({"doc_len": [3, 2]}, "Statistics count"),
        ({"doc_freqs": [{"server": 1}]}, "Statistics count"),
        ({"doc_len": [-1, 2, 2]}, "cannot be negative"),
        ({"doc_len": [4, 2, 2]}, "Term count"),
        ({"avgdl": 99.0}, "Average document"),
        ({"avgdl": 0.0}, "avgdl"),
        ({"avgdl": float("nan")}, "avgdl"),
        ({"average_idf": float("inf")}, "average_idf"),
        ({"idf": {"server": 0.0}}, "IDF vocabulary"),
    ],
)
def test_statistics_reject_inconsistent_values(
    cache_data: LexicalCacheData,
    changes: dict[str, Any],
    message: str,
) -> None:
    """Reject malformed cache contents rather than restoring invalid BM25."""
    payload = cache_data.model_dump()
    payload.update(changes)
    with pytest.raises(ValidationError, match=message):
        LexicalCacheData.model_validate(payload)


@pytest.mark.parametrize(
    "term,count", [("", 1), ("server", 0), ("server", -1)],
)
def test_statistics_reject_invalid_term_frequencies(
    cache_data: LexicalCacheData, term: str, count: int,
) -> None:
    """Require nonempty terms with positive occurrence counts."""
    payload = cache_data.model_dump()
    payload["doc_freqs"][0] = {term: count}
    with pytest.raises(ValidationError, match="Invalid term frequency"):
        LexicalCacheData.model_validate(payload)


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf")])
def test_statistics_reject_nonfinite_idf(
    cache_data: LexicalCacheData, weight: float,
) -> None:
    """Check dictionary values for nonfinite weights explicitly."""
    payload = cache_data.model_dump()
    payload["idf"]["memory"] = weight
    with pytest.raises(ValidationError, match="IDF weights must be finite"):
        LexicalCacheData.model_validate(payload)


def test_statistics_reject_extra_idf_term(
    cache_data: LexicalCacheData,
) -> None:
    """Reject IDF entries for terms absent from every chunk."""
    payload = cache_data.model_dump()
    payload["idf"]["unknown"] = 1.0
    with pytest.raises(ValidationError, match="IDF vocabulary"):
        LexicalCacheData.model_validate(payload)


def test_statistics_allow_empty_chunk_in_nonempty_corpus() -> None:
    """Allow zero-token chunks when the corpus still has searchable terms."""
    bm25 = BM25Okapi([[], ["memory"]])
    data = LexicalCacheData(
        metadata=LexicalCacheMetadata(generation_id="a" * 32),
        corpus_size=bm25.corpus_size,
        doc_len=bm25.doc_len,
        avgdl=bm25.avgdl,
        doc_freqs=bm25.doc_freqs,
        idf=bm25.idf,
        average_idf=bm25.average_idf,
    )
    assert data.doc_len == [0, 1]
    assert data.avgdl == 0.5


def test_statistics_allow_finite_negative_idf() -> None:
    """Accept negative corrected IDF values that the library can produce."""
    bm25 = BM25Okapi([["memory"], ["memory"], ["memory"]])
    data = LexicalCacheData(
        metadata=LexicalCacheMetadata(generation_id="a" * 32),
        corpus_size=bm25.corpus_size,
        doc_len=bm25.doc_len,
        avgdl=bm25.avgdl,
        doc_freqs=bm25.doc_freqs,
        idf=bm25.idf,
        average_idf=bm25.average_idf,
    )
    assert data.idf["memory"] < 0


def test_saved_cache_restores_scores_without_building_statistics(
    tmp_path: Path,
) -> None:
    """Restore persisted custom settings without running BM25 construction."""
    original = BM25Okapi(
        [tokenize(text) for text in (
            "server memory memory", "server port", "cache memory",
        )],
        k1=1.8,
        b=0.6,
    )
    cache = extract_lexical_cache(original, "a" * 32)
    target = tmp_path / "nested" / "bm25.json"
    assert save_lexical_cache(cache, target) == target
    loaded = load_lexical_cache(target)
    assert loaded == cache
    assert loaded.metadata.k1 == 1.8
    assert loaded.metadata.b == 0.6

    with patch.object(BM25Okapi, "__init__", side_effect=AssertionError):
        restored = restore_lexical_cache(loaded, cache.metadata)

    for query in ("port", "cache", "memory", "unknown", "server port"):
        terms = tokenize(query)
        np.testing.assert_array_equal(
            restored.get_scores(terms), original.get_scores(terms),
        )


@pytest.mark.parametrize("field,value", [
    ("generation_id", "b" * 32), ("k1", 2.0), ("b", 0.5),
    ("epsilon", 0.1), ("library_version", "other-version"),
])
def test_restore_rejects_incompatible_settings(
    cache_data: LexicalCacheData, field: str, value: Any,
) -> None:
    """Prevent a cache from silently serving a different configuration."""
    payload = cache_data.metadata.model_dump()
    payload[field] = value
    expected = LexicalCacheMetadata.model_validate(payload)
    with pytest.raises(ValueError, match="incompatible"):
        restore_lexical_cache(cache_data, expected)


def test_restore_rejects_unsupported_installed_library(
    cache_data: LexicalCacheData,
) -> None:
    """Reject matching saved settings if the running library has changed."""
    with patch("src.index_cache.rank_bm25_version", return_value="other"):
        with pytest.raises(ValueError, match="version"):
            restore_lexical_cache(cache_data, cache_data.metadata)


def test_restored_statistics_do_not_share_mutable_containers(
    cache_data: LexicalCacheData,
) -> None:
    """Changes to the restored object must not alter saved cache data."""
    before = cache_data.model_dump()
    restored = restore_lexical_cache(cache_data, cache_data.metadata)
    restored.doc_len[0] = 100
    restored.doc_freqs[0]["server"] = 100
    restored.idf["server"] = 100.0
    assert cache_data.model_dump() == before


def test_invalid_mutation_cannot_overwrite_saved_cache(
    cache_data: LexicalCacheData, tmp_path: Path,
) -> None:
    """Revalidate mutated data before replacing an existing valid file."""
    target = tmp_path / "bm25.json"
    save_lexical_cache(cache_data, target)
    before = target.read_bytes()
    cache_data.doc_len[0] += 1
    with pytest.raises(ValidationError):
        save_lexical_cache(cache_data, target)
    with pytest.raises(ValidationError):
        restore_lexical_cache(cache_data, cache_data.metadata)
    assert target.read_bytes() == before


def test_load_rejects_missing_or_malformed_cache(tmp_path: Path) -> None:
    """Expose missing and corrupt files for the future fallback loader."""
    target = tmp_path / "bm25.json"
    with pytest.raises(FileNotFoundError):
        load_lexical_cache(target)
    target.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_lexical_cache(target)

"""Validate search identities and persisted ranked results without models."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.models import Chunk, ScoredChunk
from src.query_cache import (
    SearchCacheEntry,
    SearchCacheKey,
    load_search_cache,
    save_search_cache,
    search_cache_digest,
)


@pytest.fixture
def key() -> SearchCacheKey:
    """Describe a sample search without assuming a real encoder exists."""
    return SearchCacheKey(
        generation_id="a" * 32,
        query="Which port does the server use?",
        method="hybrid",
        k=5,
        settings={"fusion": {"lexical_weight": 0.65, "semantic_weight": 0.35}},
    )


@pytest.fixture
def entry(key: SearchCacheKey) -> SearchCacheEntry:
    """Provide ordered scored chunks with valid source ranges."""
    return SearchCacheEntry(
        key=key,
        results=[
            ScoredChunk(
                chunk=Chunk(
                    file_path=f"data/raw/{position}.txt",
                    first_character_index=0,
                    last_character_index=len(text),
                    text=text,
                ),
                score=score,
            )
            for position, (text, score) in enumerate([
                ("The server listens on port 9000.", 0.8),
                ("Configure the HTTP server.", 0.2),
            ])
        ],
    )


def test_digest_is_stable_across_nested_dictionary_order(
    key: SearchCacheKey,
) -> None:
    """Equivalent dictionaries must address the same cache entry."""
    payload = key.model_dump()
    payload["settings"] = {
        "fusion": {"semantic_weight": 0.35, "lexical_weight": 0.65},
    }
    reordered = SearchCacheKey.model_validate(payload)
    digest = search_cache_digest(key)
    assert digest == search_cache_digest(reordered)
    assert len(digest) == 64
    assert all(character in "0123456789abcdef" for character in digest)


@pytest.mark.parametrize("field,value", [
    ("generation_id", "b" * 32),
    ("query", "which port does the server use?"),
    ("query", "Which port does the server use? "),
    ("query", "Quel port utilise le serveur écoutant ici ?"),
    ("method", "bm25"),
    ("k", 2),
    ("settings", {"fusion": {"lexical_weight": 0.5,
                             "semantic_weight": 0.5}}),
])
def test_changed_identity_has_different_digest(
    key: SearchCacheKey, field: str, value: Any,
) -> None:
    """Preserve exact questions and all supplied configuration fields."""
    payload = key.model_dump()
    payload[field] = value
    changed = SearchCacheKey.model_validate(payload)
    assert search_cache_digest(changed) != search_cache_digest(key)


@pytest.mark.parametrize("field,value", [
    ("generation_id", "../outside"),
    ("method", "unknown"),
    ("k", -1),
    ("k", True),
    ("k", "5"),
    ("k", 2.5),
    ("format_version", 2),
    ("retrieval_version", 2),
])
def test_invalid_identity_is_rejected(
    key: SearchCacheKey, field: str, value: Any,
) -> None:
    """Reject invalid paths, methods, versions and noninteger limits."""
    payload = key.model_dump()
    payload[field] = value
    with pytest.raises(ValidationError):
        SearchCacheKey.model_validate(payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_digest_rejects_nonfinite_settings(
    key: SearchCacheKey, value: float,
) -> None:
    """Do not serialize nonstandard numeric values into cache identities."""
    key.settings["weight"] = value
    with pytest.raises(ValueError):
        search_cache_digest(key)


def test_rank_validation_rejects_ascending_scores(
    entry: SearchCacheEntry,
) -> None:
    """A result list has meaningful order, unlike dictionary keys."""
    with pytest.raises(ValidationError, match="descending score"):
        SearchCacheEntry(key=entry.key, results=list(reversed(entry.results)))


def test_equal_scores_and_empty_results_are_allowed(
    entry: SearchCacheEntry,
) -> None:
    """Preserve ties and permit searches that returned no hits."""
    entry.results[1].score = entry.results[0].score
    assert SearchCacheEntry.model_validate(entry.model_dump()) == entry
    key = entry.key.model_copy(update={"k": 0})
    assert SearchCacheEntry(key=key, results=[]).results == []


def test_result_count_must_not_exceed_k(entry: SearchCacheEntry) -> None:
    """Refuse more results than requested, without requiring exactly k."""
    key = entry.key.model_copy(update={"k": 1})
    with pytest.raises(ValidationError, match="exceeds requested k"):
        SearchCacheEntry(key=key, results=entry.results)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scores_are_rejected(
    entry: SearchCacheEntry, score: float,
) -> None:
    """Protect restored rankings from invalid numeric scores."""
    payload = entry.model_dump()
    payload["results"][0]["score"] = score
    with pytest.raises(ValidationError, match="must be finite"):
        SearchCacheEntry.model_validate(payload)


@pytest.mark.parametrize("score", [0.0, -0.5])
def test_bm25_rejects_nonpositive_scores(
    entry: SearchCacheEntry, score: float,
) -> None:
    """Retain the lexical retriever's positive-score policy."""
    key = entry.key.model_copy(update={"method": "bm25"})
    result = entry.results[0].model_copy(update={"score": score})
    with pytest.raises(ValidationError, match="must be positive"):
        SearchCacheEntry(key=key, results=[result])


def test_semantic_negative_similarity_is_allowed(
    entry: SearchCacheEntry,
) -> None:
    """A negative cosine is a valid result of semantic ranking."""
    key = entry.key.model_copy(update={"method": "semantic"})
    result = entry.results[0].model_copy(update={"score": -0.5})
    assert SearchCacheEntry(key=key, results=[result]).results[0].score == -0.5


def test_save_and_load_preserve_order_scores_and_sources(
    entry: SearchCacheEntry, tmp_path: Path,
) -> None:
    """Round-trip nested data and replace an existing entry correctly."""
    directory = tmp_path / "nested" / "queries"
    target = save_search_cache(entry, directory)
    assert target.name == f"{search_cache_digest(entry.key)}.json"
    assert load_search_cache(entry.key, directory) == entry
    entry.results = entry.results[:1]
    assert save_search_cache(entry, directory) == target
    assert load_search_cache(entry.key, directory) == entry
    assert not target.with_name(target.name + ".tmp").exists()


def test_empty_results_round_trip(key: SearchCacheKey, tmp_path: Path) -> None:
    """An empty hit list is a valid cached result, not a missing file."""
    entry = SearchCacheEntry(key=key, results=[])
    save_search_cache(entry, tmp_path)
    assert load_search_cache(key, tmp_path) == entry


def test_load_rejects_missing_file(
    key: SearchCacheKey, tmp_path: Path,
) -> None:
    """Let the future service distinguish a miss from an empty result."""
    with pytest.raises(FileNotFoundError):
        load_search_cache(key, tmp_path)


@pytest.mark.parametrize("contents", ["{broken", "{}"])
def test_load_rejects_corrupt_file(
    key: SearchCacheKey, tmp_path: Path, contents: str,
) -> None:
    """Reject malformed JSON and JSON that violates the entry schema."""
    target = tmp_path / f"{search_cache_digest(key)}.json"
    target.write_text(contents, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_search_cache(key, tmp_path)


def test_load_rejects_wrong_identity_under_expected_filename(
    entry: SearchCacheEntry, tmp_path: Path,
) -> None:
    """Finding the expected filename does not establish content identity."""
    expected = entry.key.model_copy(update={"k": 3})
    target = tmp_path / f"{search_cache_digest(expected)}.json"
    target.write_text(entry.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="identity does not match"):
        load_search_cache(expected, tmp_path)


def test_invalid_mutation_cannot_replace_valid_file(
    entry: SearchCacheEntry, tmp_path: Path,
) -> None:
    """Revalidate mutable data before writing over a valid cache entry."""
    target = save_search_cache(entry, tmp_path)
    before = target.read_bytes()
    entry.results.reverse()
    with pytest.raises(ValidationError):
        save_search_cache(entry, tmp_path)
    assert target.read_bytes() == before


def test_failed_replacement_preserves_previous_file(
    entry: SearchCacheEntry, tmp_path: Path,
) -> None:
    """An unsuccessful publication must leave the previous JSON intact."""
    target = save_search_cache(entry, tmp_path)
    before = target.read_bytes()
    entry.results = []
    with patch.object(Path, "replace", side_effect=OSError("replace failed")):
        with pytest.raises(OSError, match="replace failed"):
            save_search_cache(entry, tmp_path)
    assert target.read_bytes() == before

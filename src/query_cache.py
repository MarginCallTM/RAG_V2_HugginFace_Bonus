"""Describe the identity of a cached search."""

import hashlib
import json

from pathlib import Path
from typing import Literal
from math import isfinite
from src.models import ScoredChunk
from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    model_validator,
)


class SearchCacheKey(BaseModel):
    """Identify a search and the settings affecting its results."""

    format_version: Literal[1] = 1
    retrieval_version: Literal[1] = 1

    generation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    query: str
    method: Literal["bm25", "semantic", "hybrid"]
    k: int = Field(ge=0, strict=True)

    settings: dict[str, JsonValue]


class SearchCacheEntry(BaseModel):
    """Store a search identity and its ordered results."""

    key: SearchCacheKey
    results: list[ScoredChunk]

    @model_validator(mode="after")
    def check_results(self) -> "SearchCacheEntry":
        """Reject invalid result counts, scores and ordering"""
        if len(self.results) > self.key.k:
            raise ValueError("Result count exceeds requested k")

        for result in self.results:
            if not isfinite(result.score):
                raise ValueError("Cached scores must be finite")

            if self.key.method == "bm25" and result.score <= 0:
                raise ValueError("BM25 scores must be positive")

        for previous, current in zip(
            self.results,
            self.results[1:],
        ):
            if current.score > previous.score:
                raise ValueError("Result must be sorted by descending score")
        return self


def search_cache_digest(key: SearchCacheKey) -> str:
    """Hash a deterministic JSON representation of a search identity"""
    serialized = json.dumps(
        key.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8"),
    ).hexdigest()


def save_search_cache(
    entry: SearchCacheEntry,
    directory: Path,
) -> Path:
    """Validate and save results under their search digest."""
    validated = SearchCacheEntry.model_validate(entry.model_dump())
    digest = search_cache_digest(validated.key)

    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}.json"
    temporary = target.with_name(target.name + ".tmp")

    temporary.write_text(
        validated.model_dump_json(),
        encoding="utf-8",
    )
    temporary.replace(target)

    return target


def load_search_cache(
    expected: SearchCacheKey,
    directory: Path,
) -> SearchCacheEntry:
    """Load validated results matching the requested search identity."""
    digest = search_cache_digest(expected)
    target = directory / f"{digest}.json"

    serialized = target.read_text(encoding="utf-8")
    entry = SearchCacheEntry.model_validate_json(serialized)

    if entry.key != expected:
        raise ValueError("Cached search identity does not match")

    return entry

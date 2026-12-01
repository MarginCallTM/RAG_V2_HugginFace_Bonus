"""Describe compatibility settings for the lexical index cache."""

from math import isclose, isfinite
from importlib.metadata import version
from typing import Literal
from rank_bm25 import BM25Okapi
from pydantic import BaseModel, Field, model_validator
from pathlib import Path


def rank_bm25_version() -> str:
    """Read the installed BM25 library version."""
    return version("rank-bm25")


class LexicalCacheMetadata(BaseModel):
    """Identify the corpus and settings used to prepare a BM25 cache"""

    format_version: Literal[1] = 1
    tokenizer_version: Literal[1] = 1

    generation_id: str = Field(pattern=r"^[0-9a-f]{32}$")

    library_version: str = Field(
        default_factory=rank_bm25_version,
        min_length=1,
    )

    k1: float = Field(default=1.5, gt=0, allow_inf_nan=False)
    b: float = Field(
        default=0.75,
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    epsilon: float = Field(
        default=0.25,
        ge=0,
        allow_inf_nan=False,
    )


class LexicalCacheData(BaseModel):
    """Store the statistics required to restore a BM25 index"""

    metadata: LexicalCacheMetadata

    corpus_size: int = Field(ge=1)
    doc_len: list[int]
    avgdl: float = Field(gt=0, allow_inf_nan=False)

    doc_freqs: list[dict[str, int]]
    idf: dict[str, float]
    average_idf: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def check_consistency(self) -> "LexicalCacheData":
        """Reject inconsistent statistics before restoring BM25."""
        if (
            len(self.doc_len) != self.corpus_size
            or len(self.doc_freqs) != self.corpus_size
        ):
            raise ValueError("Statistics count does not match corpus size")

        vocabulary: set[str] = set()

        for length, frequencies in zip(self.doc_len, self.doc_freqs):
            if length < 0:
                raise ValueError("Document lengths cannot be negative")

            for term, count in frequencies.items():
                if not term or count <= 0:
                    raise ValueError("Invalid term frequency")

            if sum(frequencies.values()) != length:
                raise ValueError("Term count do not match document lenght")

            vocabulary.update(frequencies)
        expected_average = sum(self.doc_len) / self.corpus_size

        if not isclose(
            self.avgdl,
            expected_average,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Average document lenght is inconsistent")
        if set(self.idf) != vocabulary:
            raise ValueError("IDF vocabulary does not match document terms")
        if any(not isfinite(weight) for weight in self.idf.values()):
            raise ValueError("IDF weights must be finite")

        return self


def is_lexical_cache_compatible(
    saved: LexicalCacheMetadata,
    expected: LexicalCacheMetadata,
) -> bool:
    """Accept a cache only when all preparation settings match."""
    return saved == expected


def extract_lexical_cache(
    bm25: BM25Okapi,
    generation_id: str,
) -> LexicalCacheData:
    """Extract prepared BM25 statistics into validated cache data."""
    metadata = LexicalCacheMetadata(
        generation_id=generation_id,
        k1=bm25.k1,
        b=bm25.b,
        epsilon=bm25.epsilon,
    )

    return LexicalCacheData(
        metadata=metadata,
        corpus_size=bm25.corpus_size,
        doc_len=bm25.doc_len,
        avgdl=bm25.avgdl,
        doc_freqs=bm25.doc_freqs,
        idf=bm25.idf,
        average_idf=bm25.average_idf,
    )


def save_lexical_cache(
    cache: LexicalCacheData,
    target: Path,
) -> Path:
    """Validate and save lexical statistics through a temporary file."""
    validated = LexicalCacheData.model_validate(cache.model_dump())

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")

    temporary.write_text(
        validated.model_dump_json(),
        encoding="utf-8",
    )
    temporary.replace(target)

    return target


def load_lexical_cache(target: Path) -> LexicalCacheData:
    """Read lexical statistics and validate the saved structure."""
    serialized = target.read_text(encoding="utf-8")
    return LexicalCacheData.model_validate_json(serialized)


def restore_lexical_cache(
    cache: LexicalCacheData,
    expected: LexicalCacheMetadata,
) -> BM25Okapi:
    """Restore a compatible BM25 object without recomputing statistics"""
    validated = LexicalCacheData.model_validate(cache.model_dump())

    if not is_lexical_cache_compatible(validated.metadata, expected):
        raise ValueError("Lexical cache settings are incompatible")

    if validated.metadata.library_version != rank_bm25_version():
        raise ValueError("Lexical cache librairy version is unsuported")

    bm25 = BM25Okapi.__new__(BM25Okapi)

    bm25.k1 = validated.metadata.k1
    bm25.b = validated.metadata.b
    bm25.epsilon = validated.metadata.epsilon

    bm25.corpus_size = validated.corpus_size
    bm25.doc_len = list(validated.doc_len)
    bm25.avgdl = validated.avgdl
    bm25.doc_freqs = [
        dict(frequencies)
        for frequencies in validated.doc_freqs
    ]
    bm25.idf = dict(validated.idf)
    bm25.average_idf = validated.average_idf
    bm25.tokenizer = None

    return bm25

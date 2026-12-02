"""Define validated HTTP request and response models."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

from src.models import MinimalSource, ScoredChunk

RetrievalMethod = Literal["bm25", "semantic", "hybrid"]


class QuestionRequest(BaseModel):
    """Describe a question submitted for search or answer generation"""

    question: str = Field(min_length=1, strict=True)
    method: RetrievalMethod = "bm25"
    k: int = Field(default=5, ge=1, le=20, strict=True)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        """Reject whitespace-only questions without changing their text."""
        if not value.strip():
            raise ValueError("Question must not be blank")

        return value


class SearchResponse(BaseModel):
    """Return ranked chunks for a question"""

    question: str
    method: RetrievalMethod
    results: list[ScoredChunk]


class AnswerResponse(BaseModel):
    """Return a generated answer and its supporting source ranges."""

    question: str
    method: RetrievalMethod
    answer: str
    sources: list[MinimalSource]

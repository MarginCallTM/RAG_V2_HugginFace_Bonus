"""Explore the local RAG HTTP application."""

import logging
import os

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import Literal

from src.api_models import AnswerResponse, QuestionRequest, SearchResponse
from src.api_service import ApiService


class HealthResponse(BaseModel):
    """Report that the HTTP application is running"""

    status: Literal["ok"] = "ok"


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Prepare shared RAG resources before accepting requests."""
    processed_dir = Path(
        os.environ.get("RAG_PROCESSED_DIR", "data/processed")
    )

    application.state.service = ApiService(processed_dir)

    try:
        yield
    finally:
        application.state.service = None

app = FastAPI(
    title="RAG Against the Machine",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return the application's basic health status"""
    return HealthResponse()


@app.post("/search", response_model=SearchResponse)
def search(
    payload: QuestionRequest,
    request: Request,
) -> SearchResponse:
    """Search the index using the application"s shared service."""
    service = cast(ApiService, request.app.state.service)

    try:
        return service.search(payload)
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
    except (OSError, RuntimeError) as error:
        logger.exception("Search request failed")
        raise HTTPException(
            status_code=503,
            detail="Search service is temporarily unavailable",
        ) from error


@app.post("/answer", response_model=AnswerResponse)
def answer(payload: QuestionRequest, request: Request) -> AnswerResponse:
    """Generate a sourced answer through the shared service."""
    service = cast(ApiService, request.app.state.service)

    try:
        return service.answer(payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (OSError, RuntimeError, ImportError) as error:
        logger.exception("Answer request failed")
        raise HTTPException(
            status_code=503,
            detail="Answer service is temporarily unavailable",
        ) from error

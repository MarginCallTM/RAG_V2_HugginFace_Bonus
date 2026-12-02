"""Explore the local RAG HTTP application."""

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal


class HealthResponse(BaseModel):
    """Report that the HTTP application is running"""

    status: Literal["ok"] = "ok"


app = FastAPI(title="RAG Against the Machine")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return the application's basic health status"""
    return HealthResponse()

"""Exercise HTTP validation and errors without real models or network ports."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api_models import AnswerResponse, QuestionRequest, SearchResponse


@pytest.fixture
def client_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[tuple[TestClient, Mock]]:
    """Run the application's lifespan with a controlled shared service."""
    monkeypatch.setenv("RAG_PROCESSED_DIR", str(tmp_path))
    service = Mock()
    service.search.side_effect = lambda request: SearchResponse(
        question=request.question, method=request.method, results=[],
    )
    with patch("src.api.ApiService", return_value=service) as factory:
        with TestClient(app) as client:
            factory.assert_called_once_with(tmp_path)
            yield client, service
        assert app.state.service is None


def test_health_returns_json_without_search(
    client_service: tuple[TestClient, Mock],
) -> None:
    """Report successful HTTP startup independently of query execution."""
    client, service = client_service
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["content-type"] == "application/json"
    service.search.assert_not_called()


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_search_passes_validated_request_to_shared_service(
    client_service: tuple[TestClient, Mock], method: str,
) -> None:
    """Preserve the exact question, requested method and candidate limit."""
    client, service = client_service
    payload = {"question": " Which port? ", "method": method, "k": 3}
    response = client.post("/search", json=payload)
    assert response.status_code == 200
    assert response.json() == {
        "question": payload["question"], "method": method, "results": [],
    }
    request = service.search.call_args.args[0]
    assert isinstance(request, QuestionRequest)
    assert request.model_dump() == payload
    client.post("/search", json=payload)
    assert service.search.call_count == 2


@pytest.mark.parametrize("payload", [
    {}, {"question": ""}, {"question": "   "}, {"question": 42},
    {"question": "Port?", "k": 0}, {"question": "Port?", "k": -1},
    {"question": "Port?", "k": 21}, {"question": "Port?", "k": "3"},
    {"question": "Port?", "k": True},
    {"question": "Port?", "method": "unknown"},
])
def test_invalid_request_never_calls_service(
    client_service: tuple[TestClient, Mock], payload: dict[str, object],
) -> None:
    """Reject invalid inputs before any retrieval or model inference."""
    client, service = client_service
    response = client.post("/search", json=payload)
    assert response.status_code == 422
    assert "detail" in response.json()
    service.search.assert_not_called()


def test_malformed_json_is_rejected(
    client_service: tuple[TestClient, Mock],
) -> None:
    """Malformed request bodies must not crash the application."""
    client, service = client_service
    response = client.post(
        "/search", content="{broken",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    service.search.assert_not_called()


@pytest.mark.parametrize("error,status", [
    (ValueError("Question exceeds token budget"), 422),
    (OSError("private/index/path"), 503),
    (RuntimeError("private model details"), 503),
])
def test_expected_search_error_keeps_server_available(
    client_service: tuple[TestClient, Mock], error: Exception, status: int,
) -> None:
    """Translate expected errors and preserve the health endpoint."""
    client, service = client_service
    service.search.side_effect = error
    response = client.post("/search", json={"question": "Port?"})
    assert response.status_code == status
    if status == 503:
        assert response.json() == {
            "detail": "Search service is temporarily unavailable",
        }
    assert client.get("/health").status_code == 200


def test_get_cannot_invoke_search(
    client_service: tuple[TestClient, Mock],
) -> None:
    """Restrict the search operation to its declared HTTP method."""
    client, service = client_service
    assert client.get("/search").status_code == 405
    service.search.assert_not_called()


def test_answer_passes_validated_request_to_shared_service(
    client_service: tuple[TestClient, Mock],
) -> None:
    client, service = client_service
    result = AnswerResponse(
        question="Which port?", method="hybrid", answer="9000", sources=[],
    )
    service.answer.return_value = result
    payload = {"question": "Which port?", "method": "hybrid", "k": 3}

    response = client.post("/answer", json=payload)

    assert response.status_code == 200
    assert response.json() == result.model_dump()
    service.answer.assert_called_once_with(QuestionRequest.model_validate(
        payload,
    ))


def test_answer_model_failure_returns_service_unavailable(
    client_service: tuple[TestClient, Mock],
) -> None:
    client, service = client_service
    service.answer.side_effect = RuntimeError("private model details")

    response = client.post("/answer", json={"question": "Which port?"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Answer service is temporarily unavailable",
    }

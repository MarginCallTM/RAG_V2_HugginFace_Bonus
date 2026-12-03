"""Check shared retriever reuse without loading model weights."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.api_models import QuestionRequest
from src.api_service import ApiService
from src.models import Chunk, ScoredChunk
from src.prompting import build_prompt


def test_answer_reuses_generator_across_requests(tmp_path: Path) -> None:
    """Keep the method callable and return only the prompt's sources."""
    request = QuestionRequest(question="Which port?")
    chunk = Chunk(
        file_path="server.txt", first_character_index=0,
        last_character_index=9, text="Port 9000",
    )
    retriever = Mock()
    retriever.search.return_value = [ScoredChunk(chunk=chunk, score=1.0)]
    prompt = build_prompt(request.question, [chunk])
    generator = Mock()
    generator.generate.side_effect = ["9000", "Port 9000"]

    with (
        patch("src.api_service.load_retriever", return_value=retriever),
        patch("src.api_service.Generator", return_value=generator) as load,
        patch("src.api_service.build_budgeted_prompt", return_value=prompt),
    ):
        service = ApiService(tmp_path)
        load.assert_not_called()
        first = service.answer(request)
        second = service.answer(request)

    load.assert_called_once_with(device="cpu")
    assert first.answer == "9000"
    assert second.answer == "Port 9000"
    assert first.sources == second.sources == prompt.sources


def test_answer_without_hits_does_not_load_generator(tmp_path: Path) -> None:
    """Return no sources when retrieval finds no passages."""
    retriever = Mock()
    retriever.search.return_value = []
    with (
        patch("src.api_service.load_retriever", return_value=retriever),
        patch("src.api_service.Generator") as load,
    ):
        service = ApiService(tmp_path)
        response = service.answer(QuestionRequest(question="Which port?"))

    load.assert_not_called()
    assert response.sources == []
    assert response.answer.startswith("Insufficient evidence")


def test_default_retriever_is_loaded_once(tmp_path: Path) -> None:
    """Keep BM25 available across successive service calls."""
    retriever = Mock()
    text = "The server listens on port 9000."
    hit = ScoredChunk(
        chunk=Chunk(
            file_path="data/raw/server.txt", first_character_index=0,
            last_character_index=len(text), text=text,
        ),
        score=1.0,
    )
    retriever.search.return_value = [hit]
    with patch(
        "src.api_service.load_retriever", return_value=retriever,
    ) as load:
        service = ApiService(tmp_path)
        request = QuestionRequest(question="Which port?", k=3)
        first = service.search(request)
        second = service.search(request)
    load.assert_called_once_with(
        "bm25", tmp_path, tmp_path / "semantic_index.pt",
    )
    assert first == second
    assert first.results == [hit]
    assert retriever.search.call_count == 2
    retriever.search.assert_called_with("Which port?", k=3)


@pytest.mark.parametrize("method", ["semantic", "hybrid"])
def test_other_methods_are_loaded_only_on_first_use(
    tmp_path: Path, method: str,
) -> None:
    """Do not load an encoder again for repeated requests of one method."""
    default = Mock()
    additional = Mock()
    additional.search.return_value = []
    with patch("src.api_service.load_retriever",
               side_effect=[default, additional]) as load:
        service = ApiService(tmp_path)
        assert load.call_count == 1
        request = QuestionRequest.model_validate({
            "question": "Which port?", "method": method,
        })
        assert service.search(request).results == []
        assert service.search(request).results == []
        assert load.call_count == 2
        load.assert_called_with(
            method, tmp_path, tmp_path / "semantic_index.pt",
        )


def test_failed_lazy_load_can_be_retried(tmp_path: Path) -> None:
    """A failed load must not poison the service's retriever dictionary."""
    retriever = Mock()
    retriever.search.return_value = []
    with patch("src.api_service.load_retriever", side_effect=[
        Mock(), OSError("missing index"), retriever,
    ]) as load:
        service = ApiService(tmp_path)
        request = QuestionRequest(question="Which port?", method="semantic")
        with pytest.raises(OSError, match="missing index"):
            service.search(request)
        assert "semantic" not in service.retrievers
        assert service.search(request).results == []
        assert load.call_count == 3


def test_failed_search_releases_lock(tmp_path: Path) -> None:
    """A request error must not block all subsequent requests."""
    retriever = Mock()
    retriever.search.side_effect = [ValueError("token budget"), []]
    with patch("src.api_service.load_retriever", return_value=retriever):
        service = ApiService(tmp_path)
    request = QuestionRequest(question="Which port?")
    with pytest.raises(ValueError, match="token budget"):
        service.search(request)
    assert not service.lock.locked()
    assert service.search(request).results == []


def test_missing_initial_index_prevents_startup(tmp_path: Path) -> None:
    """Do not initialize a service that cannot perform its default search."""
    with patch("src.api_service.load_retriever",
               side_effect=FileNotFoundError("missing chunks")):
        with pytest.raises(FileNotFoundError):
            ApiService(tmp_path)

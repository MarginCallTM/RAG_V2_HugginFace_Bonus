"""Keep RAG resources available across HTTP requests."""

from pathlib import Path
from threading import Lock

from src.api_models import (
    QuestionRequest,
    RetrievalMethod,
    SearchResponse,
    AnswerResponse,
)
from src.retrieval import SearchRetriever, load_retriever
from src.generator import Generator
from src.prompting import build_budgeted_prompt


class ApiService:
    """Load retrievers once and serialize access to shared resources."""

    def __init__(self, processed_dir: Path) -> None:
        """Load the default retriever and prepare shared resource storage."""
        self.processed_dir = processed_dir
        self.semantic_index_path = processed_dir / "semantic_index.pt"
        self.lock = Lock()
        self.generator: Generator | None = None

        self.retrievers: dict[RetrievalMethod, SearchRetriever] = {
            "bm25": load_retriever(
                "bm25",
                self.processed_dir,
                self.semantic_index_path,
            ),
        }

    def search(self, request: QuestionRequest) -> SearchResponse:
        """Reuse the requested retriever and return its ranked results."""
        with self.lock:
            if request.method not in self.retrievers:
                self.retrievers[request.method] = load_retriever(
                    request.method,
                    self.processed_dir,
                    self.semantic_index_path,
                )

            retriever = self.retrievers[request.method]
            results = retriever.search(
                request.question,
                k=request.k,
            )

        return SearchResponse(
            question=request.question,
            method=request.method,
            results=results
        )

    def answer(self, request: QuestionRequest) -> AnswerResponse:
        """Generate an answer grounded in the passages in the prompt."""
        results = self.search(request).results
        if not results:
            return AnswerResponse(
                question=request.question,
                method=request.method,
                answer=(
                    "Insufficient evidence: no relevant passage was retrieved."
                ),
                sources=[],
            )

        with self.lock:
            if self.generator is None:
                self.generator = Generator(device="cpu")

            prompt = build_budgeted_prompt(
                request.question,
                [hit.chunk for hit in results],
                self.generator.tokenizer,
                context_budget=self.generator.context_budget,
                max_new_tokens=self.generator.max_new_tokens,
            )
            if prompt.sources:
                answer_text = self.generator.generate(prompt)
            else:
                answer_text = (
                    "Insufficient evidence: no retrieved passage "
                    "fits the input token budget."
                )

        return AnswerResponse(
            question=request.question,
            method=request.method,
            answer=answer_text,
            sources=prompt.sources,
        )

"""Keep RAG resources available across HTTP requests."""

from pathlib import Path
from threading import Lock

from src.api_models import QuestionRequest, RetrievalMethod, SearchResponse
from src.retrieval import SearchRetriever, load_retriever


class ApiService:
    """Load retrievers once and serialize acces to shared resources."""

    def __init__(self, processed_dir: Path) -> None:
        """Load the default retriever and prepare shared resource storage."""
        self.processed_dir = processed_dir
        self.semantic_index_path = processed_dir / "semantic_index.pt"
        self.lock = Lock()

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

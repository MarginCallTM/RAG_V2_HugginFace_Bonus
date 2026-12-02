"""Measure retrieval and query-cache latency separately"""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import fire

from src.query_cache_service import CachedSearchRetriever
from src.retrieval import load_retriever


def main(
    method: str = "semantic",
    processed_dir: str = (
        "data/output/experiments/incremental/cli_manual/processed"
    ),
    repeats: int = 5,
) -> None:
    """Compare computed and cached searches with one loaded retriever."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    directory = Path(processed_dir)
    query = "Which port does the HTTP server listen on?"

    started = perf_counter()
    cached = load_retriever(
        method,
        directory,
        directory / "semantic_index.pt",
    )
    loading_seconds = perf_counter() - started

    if not isinstance(cached, CachedSearchRetriever):
        raise ValueError("This benchmark requires an active generation")

    experiments = Path("data/output/experiments/cache")
    experiments.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=experiments) as temporary:
        cached.directory = Path(temporary)

        # Warm up the loaded model before measuring repeated searches.
        expected = cached.retriever.search(query, k=3)

        started = perf_counter()
        first_results = cached.search(query, k=3)
        miss_seconds = perf_counter() - started
        same_results = first_results == expected

        computed_times: list[float] = []
        cached_times: list[float] = []

        for _ in range(repeats):
            started = perf_counter()
            computed = cached.retriever.search(query, k=3)
            computed_times.append(perf_counter() - started)

            started = perf_counter()
            restored = cached.search(query, k=3)
            cached_times.append(perf_counter() - started)

            same_results = (
                same_results
                and computed == expected
                and restored == expected
            )

    computed_median = median(computed_times)
    cached_median = median(cached_times)

    print(f"\nMethod: {method}")
    print(f"Retriever loading: {loading_seconds:.4f} s")
    print(f"Cache miss and save: {miss_seconds * 1000:.3f} ms")
    print(f"Computed search median: {computed_median * 1000:.3f} ms")
    print(f"Cache hit median: {cached_median * 1000:.3f} ms")
    print("Same ordered results and scores:", same_results)

    if cached_median > 0:
        print(f"Search speedup: {computed_median / cached_median:.2f}x")


if __name__ == "__main__":
    fire.Fire(main)

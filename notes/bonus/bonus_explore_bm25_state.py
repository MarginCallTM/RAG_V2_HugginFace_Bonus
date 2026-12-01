"""Inspect the statistics prepared by BM25 before searching."""

from rank_bm25 import BM25Okapi

from src.tokenizer import tokenize


def main() -> None:
    """Display lexical statistics for three small passages."""
    passages = [
        "server memory memory",
        "server port",
        "cache memory",
        "install package",
        "configure logging"
    ]

    tokenized = [tokenize(text) for text in passages]
    bm25 = BM25Okapi(tokenized)

    print("Tokens:", tokenized)
    print("Chunk count:", bm25.corpus_size)
    print("Chunk lengths:", bm25.doc_len)
    print("Average length:", bm25.avgdl)

    print("\nTerm counts per chunk:")
    for position, frequencies in enumerate(bm25.doc_freqs):
        print(f"Chunk {position}: {frequencies}")

    print("\nIDF per term:")
    for term, weight in sorted(bm25.idf.items()):
        print(f"{term}: {weight:.4f}")

    print("\nQuestion: port")
    print("Scores:", bm25.get_scores(tokenize("memory")).tolist())


if __name__ == "__main__":
    main()

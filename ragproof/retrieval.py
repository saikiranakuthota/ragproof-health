"""BM25, dense, hybrid (reciprocal rank fusion) and cross-encoder reranked retrieval."""
import numpy as np

from .bm25 import BM25


def top_k(scores: np.ndarray, k: int) -> list:
    return np.argsort(-scores, kind="stable")[:k].tolist()


def rrf(rankings: list, k: int = 60) -> list:
    """Reciprocal rank fusion. Uses ranks only, so BM25 and cosine scales never mix."""
    fused = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda d: (-fused[d], d))


class Retriever:
    """embedder and reranker are injected, so tests can use fakes."""

    def __init__(self, texts: list, embedder=None, reranker=None, doc_vectors=None):
        self.texts = texts
        self.bm25 = BM25(texts)
        self.embedder = embedder
        self.reranker = reranker
        if doc_vectors is None and embedder is not None:
            doc_vectors = embedder.encode(texts)
        self.doc_vectors = doc_vectors

    def search(self, query: str, method: str = "rerank", k: int = 10, depth: int = 100,
               rerank_depth: int = 20, query_vector=None) -> list:
        """Return the indices of the top k documents."""
        if method == "bm25":
            return top_k(self.bm25.scores(query), k)
        if query_vector is None:
            query_vector = self.embedder.encode([query], is_query=True)[0]
        dense = top_k(self.doc_vectors @ query_vector, depth)
        if method == "dense":
            return dense[:k]
        fused = rrf([top_k(self.bm25.scores(query), depth), dense])
        if method == "hybrid":
            return fused[:k]
        if method != "rerank":
            raise ValueError(f"unknown method: {method}")
        head = fused[:rerank_depth]
        scores = self.reranker.score([(query, self.texts[i]) for i in head])
        return [head[i] for i in top_k(scores, len(head))][:k]

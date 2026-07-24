"""
Cross-encoder re-ranking.

Vector similarity (bi-encoder) is fast but approximate — it embeds
query and chunk independently. A cross-encoder scores the (query,
chunk) pair jointly, which is slower but much more precise. We use
the bi-encoder to cheaply narrow ~thousands of chunks down to
INITIAL_RETRIEVE_K, then the cross-encoder re-ranks just those down
to the final RERANK_TOP_K that actually go to the LLM. This is the
main lever behind "optimised output" quality.
"""
from sentence_transformers import CrossEncoder
from app.core.config import RERANK_MODEL, RERANK_TOP_K

_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank(query: str, chunks: list[dict], top_k: int = RERANK_TOP_K) -> list[dict]:
    if not chunks:
        return []

    model = get_reranker()
    pairs = [[query, c["text"]] for c in chunks]
    scores = model.predict(pairs)

    for c, s in zip(chunks, scores):
        c["rerank_score"] = float(s)

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]

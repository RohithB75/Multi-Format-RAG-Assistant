"""
Local LLM generation via Ollama (llama3.2), plus lightweight query
rewriting. Everything here talks to Ollama's HTTP API — no cloud
calls, so the whole system works offline once the model is pulled
(`ollama pull llama3.2`) and `ollama serve` is running.
"""
import requests
from app.core.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT


def _ollama_generate(prompt: str, system: str | None = None) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    if system:
        payload["system"] = system

    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def rewrite_query(query: str) -> str:
    """
    Expands a short/ambiguous user query into a more retrieval-friendly
    version. Cheap step, meaningfully improves recall for terse queries
    like "revenue?" or "who signed it".
    """
    system = (
        "You rewrite user questions into a single, clearer, more specific "
        "search query for a document retrieval system. Only output the "
        "rewritten query, nothing else. Keep it concise (under 30 words)."
    )
    try:
        rewritten = _ollama_generate(query, system=system)
        return rewritten if rewritten else query
    except Exception:
        # If Ollama is unreachable at this stage, fall back to the raw query
        # rather than failing the whole request.
        return query


def build_context_block(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        page_info = f", page {c['page']}" if c.get("page") not in (None, -1) else ""
        blocks.append(f"[{i}] Source: {c['source']}{page_info}\n{c['text']}")
    return "\n\n".join(blocks)


def generate_answer(query: str, chunks: list[dict]) -> str:
    """
    Builds a grounded prompt from retrieved chunks and asks llama3.2
    to answer strictly from that context, with inline citation markers
    like [1], [2] referencing the sources listed.
    """
    if not chunks:
        return (
            "I couldn't find anything relevant to that question in the "
            "uploaded documents. Try rephrasing, or upload a document that "
            "covers this topic."
        )

    context = build_context_block(chunks)

    system = (
        "You are a precise assistant that answers ONLY using the provided "
        "context. If the context does not contain the answer, say so "
        "explicitly instead of guessing. Cite sources inline using [1], "
        "[2], etc., matching the numbered sources given. Be concise and "
        "direct."
    )
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above, with inline citations:"
    )

    return _ollama_generate(prompt, system=system)

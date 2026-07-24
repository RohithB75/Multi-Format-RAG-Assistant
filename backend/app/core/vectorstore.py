"""
Local embeddings (sentence-transformers) + ChromaDB persistent store.

Embeddings run entirely on-device — no API calls, no cost, and it
keeps the whole pipeline usable offline once documents are ingested.
"""
import chromadb
from sentence_transformers import SentenceTransformer
from app.core.config import CHROMA_DIR, EMBEDDING_MODEL, DEFAULT_COLLECTION

_embedder = None
_client = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def get_collection(name: str = DEFAULT_COLLECTION):
    return get_client().get_or_create_collection(name=name)


def add_chunks(chunks: list[dict], collection_name: str = DEFAULT_COLLECTION):
    """
    chunks: list of {"text", "source", "page", "chunk_id"}
    Embeds and upserts into Chroma with metadata for citation.
    """
    if not chunks:
        return

    collection = get_collection(collection_name)
    embedder = get_embedder()

    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {"source": c["source"], "page": c["page"] if c["page"] is not None else -1}
            for c in chunks
        ],
    )


def query_chunks(query: str, top_k: int, collection_name: str = DEFAULT_COLLECTION) -> list[dict]:
    """Semantic search: returns top_k chunks with text + metadata + distance."""
    collection = get_collection(collection_name)
    embedder = get_embedder()

    if collection.count() == 0:
        return []

    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
    )

    out = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        out.append({"text": doc, "source": meta["source"], "page": meta["page"], "distance": dist})
    return out


def list_sources(collection_name: str = DEFAULT_COLLECTION) -> list[str]:
    collection = get_collection(collection_name)
    if collection.count() == 0:
        return []
    metas = collection.get()["metadatas"]
    return sorted({m["source"] for m in metas})


def clear_collection(collection_name: str = DEFAULT_COLLECTION):
    get_client().delete_collection(name=collection_name)

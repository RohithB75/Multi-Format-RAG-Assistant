"""
Central configuration for the RAG pipeline.
Keeping every tunable in one place makes it easy to explain the system
end-to-end and to tweak retrieval/generation quality without hunting
through the codebase.
"""
import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UPLOAD_DIR = os.path.join(BASE_DIR, "..", "data", "uploads")
CHROMA_DIR = os.path.join(BASE_DIR, "..", "data", "chroma_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# --- Chunking ---
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 120       # overlap between consecutive chunks
CSV_ROWS_PER_CHUNK = 15   # rows grouped per chunk for tabular data

# --- Embeddings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # local, CPU-friendly, 384-dim

# --- Re-ranking ---
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K = 5          # chunks kept after re-ranking
INITIAL_RETRIEVE_K = 20   # chunks pulled from vector store before re-ranking

# --- Ollama (local LLM) ---
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"
OLLAMA_TIMEOUT = 120

# --- Collection naming ---
DEFAULT_COLLECTION = "rag_documents"

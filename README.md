# Multi-Format RAG Assistant

Upload PDFs (including scanned/OCR), DOCX, TXT, CSV, or Excel files and ask
questions grounded in their content. Fully local: embeddings run on-device
via `sentence-transformers`, and generation runs via Ollama (`llama3.2`) —
no API keys, no cloud calls.

## Architecture

```
Upload → Parse (per-format) → Chunk → Embed (local) → ChromaDB
                                                            │
Question → Query rewrite (llama3.2) → Vector search (top 20)
                                                            │
                                        Cross-encoder re-rank (top 5)
                                                            │
                                        llama3.2 generation w/ citations
```

- **Ingestion**: `pdfplumber` + OCR fallback (`pytesseract`) for scanned
  PDFs, `python-docx` for Word, `pandas` for CSV/Excel (rows converted to
  natural-language sentences, not raw dumps — this matters a lot for
  retrieval quality on tabular data).
- **Embeddings**: `all-MiniLM-L6-v2`, local, CPU-friendly.
- **Vector store**: ChromaDB, persisted to disk.
- **Optimisation for output quality**:
  1. Query rewriting before retrieval (handles short/ambiguous questions)
  2. Two-stage retrieval: fast bi-encoder search (top 20) → precise
     cross-encoder re-rank (top 5) before hitting the LLM
  3. Grounded prompting with explicit "say so if not in context" instruction
  4. Inline citations back to source file + page number

## Setup

### 1. Install Ollama and pull the model
```bash
# https://ollama.com/download
ollama pull llama3.2
ollama serve   # keep running in a terminal
```

### 2. Backend
```bash
cd backend
python -m venv venv(python version 3.11x) && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# System dependency for scanned-PDF OCR:
#   macOS:   brew install tesseract poppler
#   Ubuntu:  sudo apt install tesseract-ocr poppler-utils
#   Windows: install Tesseract + poppler binaries and add to PATH

uvicorn app.main:app --reload --port 8000
```

### 3. Frontend
```bash
cd frontend
pip install streamlit requests
streamlit run app.py
```

Open the Streamlit URL, upload a document, and ask questions.

## API (if you want to use it without the UI)

- `POST /upload` — multipart file upload (one or more files)
- `POST /query` — `{"question": "...", "use_query_rewrite": true}`
- `GET /sources` — list ingested document names
- `DELETE /reset` — clear all ingested documents

## Notes / things to extend for a resume writeup
- Swap Ollama for Claude/OpenAI API by replacing `generator.py`'s
  `_ollama_generate` — the rest of the pipeline (retrieval, re-ranking,
  citations) is provider-agnostic.
- Add streaming responses (Ollama supports `stream: true`) for a snappier UI.
- Add per-session collections if you want multi-user isolation instead of
  one shared collection.

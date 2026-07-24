"""
Format-agnostic document loader.

Every parser above returns a list of {"text": ..., "page": ...} blocks.
This module dispatches by extension, then applies a shared chunking
step so the rest of the pipeline (embeddings, vector store, retrieval)
never has to know what file format a chunk originally came from.
"""
import os
from app.core.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.text_parsers import parse_docx, parse_txt
from app.ingestion.tabular_parser import parse_csv, parse_excel

PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_txt,
    ".md": parse_txt,
    ".csv": parse_csv,
    ".xlsx": parse_excel,
    ".xls": parse_excel,
}


def _chunk_text(text: str) -> list[str]:
    """Simple recursive-ish character chunking with overlap."""
    text = text.strip()
    if len(text) <= CHUNK_SIZE:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - CHUNK_OVERLAP  # step forward with overlap
    return [c.strip() for c in chunks if c.strip()]


def load_and_chunk(file_path: str, source_name: str) -> list[dict]:
    """
    Returns a list of chunk dicts ready for embedding:
    {"text": str, "source": str, "page": int|None, "chunk_id": str}
    """
    ext = os.path.splitext(file_path)[1].lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"Unsupported file type: {ext}")

    # CSV/Excel chunks are already row-grouped and semantically sized,
    # so we skip re-chunking them further.
    tabular = ext in (".csv", ".xlsx", ".xls")

    blocks = parser(file_path)
    result = []
    counter = 0

    for block in blocks:
        page = block.get("page")
        pieces = [block["text"]] if tabular else _chunk_text(block["text"])

        for piece in pieces:
            counter += 1
            result.append({
                "text": piece,
                "source": source_name,
                "page": page,
                "chunk_id": f"{source_name}::{counter}",
            })

    return result

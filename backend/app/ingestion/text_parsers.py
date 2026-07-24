"""
Parsers for DOCX and plain text / markdown files.
"""
from docx import Document


def parse_docx(path: str) -> list[dict]:
    """
    Returns paragraphs grouped loosely so downstream chunking has
    natural text to work with. We tag every DOCX chunk with page=None
    since Word has no fixed pagination at the text-extraction level.
    """
    doc = Document(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # Also pull table content, since DOCX files often carry key data in tables
    table_text = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                table_text.append(" | ".join(cells))

    if table_text:
        full_text += "\n\n[Table data]\n" + "\n".join(table_text)

    return [{"text": full_text, "page": None}] if full_text.strip() else []


def parse_txt(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"text": text, "page": None}] if text.strip() else []

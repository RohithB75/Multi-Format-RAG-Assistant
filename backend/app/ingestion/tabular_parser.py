"""
CSV / Excel parsing.

Dumping a raw table as text destroys retrieval quality — a chunk full
of comma-separated numbers has almost no semantic signal for an
embedding model. Instead we convert each row into a natural-language
sentence ("column: value, column: value, ...") and group a handful of
rows per chunk. This makes tabular data actually retrievable by
meaning, not just by luck.
"""
import pandas as pd
from app.core.config import CSV_ROWS_PER_CHUNK


def _row_to_sentence(row: pd.Series) -> str:
    parts = [f"{col}: {row[col]}" for col in row.index if pd.notna(row[col])]
    return "; ".join(parts)


def _dataframe_to_chunks(df: pd.DataFrame, sheet_name: str | None = None) -> list[dict]:
    chunks = []
    sentences = [_row_to_sentence(row) for _, row in df.iterrows()]

    for i in range(0, len(sentences), CSV_ROWS_PER_CHUNK):
        group = sentences[i : i + CSV_ROWS_PER_CHUNK]
        header = f"[Sheet: {sheet_name}] " if sheet_name else ""
        text = header + "\n".join(group)
        chunks.append({"text": text, "page": None})

    return chunks


def parse_csv(path: str) -> list[dict]:
    df = pd.read_csv(path)
    return _dataframe_to_chunks(df)


def parse_excel(path: str) -> list[dict]:
    sheets = pd.read_excel(path, sheet_name=None)  # dict of {sheet_name: df}
    chunks = []
    for sheet_name, df in sheets.items():
        chunks.extend(_dataframe_to_chunks(df, sheet_name=sheet_name))
    return chunks

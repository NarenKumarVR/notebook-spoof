"""PDF loading and text chunking utilities."""

from pathlib import Path
from typing import List

import fitz  # PyMuPDF


def load_pdf(file_path: str) -> str:
    """Extract raw text from a PDF file."""
    doc = fitz.open(file_path)
    text_parts: List[str] = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n".join(text_parts)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[str]:
    """Split text into overlapping chunks by word count."""
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks


def load_and_chunk(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[str]:
    """Load a PDF and return text chunks ready for embedding."""
    raw_text = load_pdf(file_path)
    return chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

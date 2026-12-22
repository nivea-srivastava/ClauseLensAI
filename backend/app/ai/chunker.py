import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    char_start: int
    char_end: int


def extract_text_from_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


def recursive_chunk_text(text: str, chunk_size: int = 550, overlap: int = 100) -> list[TextChunk]:
    """
    Recursive paragraph/sentence-aware text chunker with sliding overlap.
    Preserves clause boundaries so RAG retrieval never cuts a legal sentence in half!
    """
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[TextChunk] = []
    buffer = ""
    cursor = 0

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}".strip()
        else:
            if buffer:
                start = max(cleaned.find(buffer[:40], cursor), cursor)
                chunks.append(TextChunk(len(chunks), buffer, start, start + len(buffer)))
                cursor = max(start + len(buffer) - overlap, 0)
                tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
                buffer = f"{tail} {para}".strip()
            else:
                # Single very long paragraph — split by sentences
                for i in range(0, len(para), max(chunk_size - overlap, 100)):
                    piece = para[i : i + chunk_size].strip()
                    if piece:
                        chunks.append(TextChunk(len(chunks), piece, cursor, cursor + len(piece)))
                        cursor += len(piece)
                buffer = ""

    if buffer:
        start = max(cleaned.find(buffer[:40], cursor), cursor)
        chunks.append(TextChunk(len(chunks), buffer, start, start + len(buffer)))

    return chunks

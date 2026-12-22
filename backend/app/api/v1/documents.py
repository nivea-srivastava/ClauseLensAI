from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.chunker import extract_text_from_pdf
from app.core.exceptions import AppException
from app.db.models import Document, DocumentChunk
from app.db.seed import ingest_document
from app.db.session import get_db

router = APIRouter(prefix="/documents", tags=["Document Ingestion & Chunking"])


class DocumentTextCreate(BaseModel):
    title: str = Field(min_length=2, max_length=200)
    doc_type: str = Field(default="contract", max_length=40)
    text: str = Field(min_length=30)


class DocumentOut(BaseModel):
    id: str
    title: str
    doc_type: str
    chunk_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ChunkOut(BaseModel):
    id: str
    chunk_index: int
    content: str
    char_start: int
    char_end: int

    model_config = {"from_attributes": True}


@router.get("", response_model=list[DocumentOut])
async def list_documents(db: AsyncSession = Depends(get_db)) -> list[DocumentOut]:
    rows = (await db.execute(select(Document).order_by(desc(Document.created_at)))).scalars().all()
    return [DocumentOut.model_validate(d) for d in rows]


@router.post("/text", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_text_document(
    payload: DocumentTextCreate, db: AsyncSession = Depends(get_db)
) -> DocumentOut:
    doc = await ingest_document(db, payload.title, payload.doc_type, payload.text)
    return DocumentOut.model_validate(doc)


@router.post("/file", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_file_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    doc_type: str = Form(default="contract"),
    db: AsyncSession = Depends(get_db),
) -> DocumentOut:
    raw_bytes = await file.read()
    filename = file.filename or "document.txt"
    if filename.lower().endswith(".pdf"):
        text = extract_text_from_pdf(raw_bytes)
    else:
        text = raw_bytes.decode("utf-8", errors="ignore")
    if len(text.strip()) < 20:
        raise AppException(
            400, "Empty Document", "Could not extract enough text from the uploaded file."
        )
    doc = await ingest_document(db, title.strip() or filename, doc_type, text)
    return DocumentOut.model_validate(doc)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
async def list_document_chunks(
    document_id: str, db: AsyncSession = Depends(get_db)
) -> list[ChunkOut]:
    rows = (
        (
            await db.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index.asc())
            )
        )
        .scalars()
        .all()
    )
    return [ChunkOut.model_validate(c) for c in rows]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)) -> None:
    doc = await db.get(Document, document_id)
    if not doc:
        raise AppException(404, "Not Found", "Document not found.")
    await db.delete(doc)


@router.get("/health/ping")
async def docs_ping() -> dict[str, str]:
    return {"status": "ok", "timestamp": datetime.now(UTC).isoformat()}

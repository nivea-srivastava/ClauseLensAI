from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.chunker import recursive_chunk_text
from app.ai.embeddings import embed_text
from app.db.models import Document, DocumentChunk

SAMPLE_DOCS = [
    (
        "Acme Cloud Master Services Agreement (MSA 2026)",
        "contract",
        """1. TERM AND AUTO-RENEWAL
This Agreement remains in effect for an initial term of twelve (12) months and will automatically renew for successive 12-month periods unless Customer provides written notice of non-renewal at least ninety (90) days prior to the end of the then-current term. Annual fees may increase by up to 12% upon each auto-renewal.

2. LIABILITY CAP AND INDEMNIFICATION
Except for Customer's indemnification obligations and breach of confidentiality, each party's aggregate liability is capped at fees paid in the preceding six (6) months. Customer assumes unlimited liability for third-party IP infringement claims arising from Customer data uploaded to the platform.

3. DATA USAGE AND AI TRAINING
Acme Cloud may use anonymized telemetry and aggregated Customer prompts to improve its machine learning models unless Customer explicitly opts out in writing thirty (30) days before onboarding. In the event of a confirmed security breach, Acme will notify Customer within 72 hours.

4. SERVICE LEVEL AGREEMENT (SLA)
Acme targets 99.5% monthly uptime. If uptime falls below 99.5%, Customer may request a 5% service credit in writing within five (5) business days of the incident. Termination for convenience is not permitted during an active term.""",
    ),
    (
        "Nimbus AI Enterprise SLA & Data Processing Addendum (DPA)",
        "policy",
        """1. RENEWAL AND TERMINATION FOR CONVENIENCE
Initial subscription term is 12 months with no automatic renewal unless explicitly signed by both parties. Customer may terminate for convenience at any time with thirty (30) days written notice and receive a pro-rata refund for unused prepaid months.

2. MUTUAL LIABILITY CAP
Both parties' total cumulative liability under this Agreement is mutually capped at twelve (12) months of fees paid or payable. Neither party shall be liable for indirect or consequential damages, with narrow mutual carve-outs only for gross negligence or willful misconduct.

3. ZERO DATA RETENTION & GDPR COMPLIANCE
Nimbus AI enforces Zero Data Retention (ZDR) for enterprise inference endpoints. Customer prompts, documents, and outputs are NEVER used for AI training or model fine-tuning. All EU personal data transfers comply with GDPR Standard Contractual Clauses (SCCs), and security incidents are reported within 24 hours.

4. ENTERPRISE UPTIME GUARANTEE
Nimbus AI guarantees 99.95% monthly uptime. Service credits of 10% to 25% are applied automatically to the next invoice without requiring a manual customer claim. Customer retains 100% intellectual property ownership of all uploaded data and generated outputs.""",
    ),
]


async def ingest_document(db: AsyncSession, title: str, doc_type: str, raw_text: str) -> Document:
    chunks = recursive_chunk_text(raw_text)
    doc = Document(
        title=title.strip(), doc_type=doc_type, raw_text=raw_text, chunk_count=len(chunks)
    )
    db.add(doc)
    await db.flush()

    for ch in chunks:
        emb = await embed_text(ch.content)
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=ch.chunk_index,
                content=ch.content,
                char_start=ch.char_start,
                char_end=ch.char_end,
                embedding=emb,
            )
        )
    await db.flush()
    return doc


async def seed_sample_documents(db: AsyncSession) -> None:
    existing = (await db.execute(select(Document).limit(1))).scalar_one_or_none()
    if existing:
        return
    for title, doc_type, text in SAMPLE_DOCS:
        await ingest_document(db, title, doc_type, text)
    await db.commit()

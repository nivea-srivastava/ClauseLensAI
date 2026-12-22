import re
from typing import Any

from app.ai.llm_provider import generate_text, parse_json_safely
from app.ai.rag import RetrievedChunk

_RISK_RULES = [
    (
        "Auto-Renewal Lock-In",
        "high",
        r"auto[- ]?renew|automatically renew|90[- ]?day",
        "Negotiate a 30-day opt-out notice window or remove automatic renewal.",
    ),
    (
        "Liability Cap & Carve-Outs",
        "critical",
        r"unlimited liability|liability cap|indemnif|consequential damages",
        "Ensure mutual liability caps (e.g. 12 months fees) and narrow unlimited carve-outs.",
    ),
    (
        "Termination & Notice Period",
        "medium",
        r"terminat|convenience|cure period",
        "Add termination for convenience with 30-day notice and pro-rata refund.",
    ),
    (
        "Data Privacy & AI Training Rights",
        "critical",
        r"ai training|machine learning|personal data|gdpr|breach|72 hours",
        "Confirm zero-data-retention (ZDR) and explicit opt-out from model training.",
    ),
    (
        "SLA & Uptime Credits",
        "medium",
        r"99\.\d+%|uptime|service credit|sla",
        "Verify service credits apply automatically without requiring manual claims within 5 days.",
    ),
    (
        "Intellectual Property Ownership",
        "high",
        r"intellectual property|ownership|license|derivative",
        "Confirm customer retains 100% ownership of uploaded data and generated outputs.",
    ),
]


async def extract_structured_risks(
    doc_title: str, chunks: list[dict]
) -> tuple[list[dict[str, Any]], str, int, int]:
    """
    Structured Extraction Workflow (JSON Schema / Pydantic):
    Extracts typed risk clauses with severity, verbatim quotes, recommendations, and chunk citations.
    """
    context = "\n\n".join(f"[Chunk {c['chunk_index']}] {c['content']}" for c in chunks[:12])
    sys_prompt = (
        "You are an enterprise legal & compliance AI analyst. Return strictly valid JSON with key "
        "'clauses': list of objects with keys: clause_type, severity (critical|high|medium|low), "
        "summary, recommendation, chunk_index (int), verbatim_quote."
    )
    user_prompt = f"Document: {doc_title}\n\nExtract the key risk clauses:\n{context}"
    llm = await generate_text(sys_prompt, user_prompt, json_mode=True)
    parsed = parse_json_safely(llm.text)
    if isinstance(parsed, dict) and isinstance(parsed.get("clauses"), list) and parsed["clauses"]:
        return parsed["clauses"], llm.provider, llm.input_tokens, llm.output_tokens

    # Deterministic grounded extraction fallback (zero-cost, 100% verbatim citations)
    extracted: list[dict[str, Any]] = []
    for clause_type, severity, pattern, rec in _RISK_RULES:
        rx = re.compile(pattern, re.IGNORECASE)
        for c in chunks:
            if rx.search(c["content"]):
                sentences = [
                    s.strip() for s in re.split(r"(?<=[.!?])\s+", c["content"]) if rx.search(s)
                ]
                quote = (sentences[0] if sentences else c["content"])[:220]
                extracted.append(
                    {
                        "clause_type": clause_type,
                        "severity": severity,
                        "summary": f"Detected {clause_type.lower()} provisions in {doc_title} (Chunk {c['chunk_index']}).",
                        "recommendation": rec,
                        "chunk_index": c["chunk_index"],
                        "verbatim_quote": quote,
                    }
                )
                break
    return extracted, llm.provider, llm.input_tokens, llm.output_tokens


async def compare_two_documents(
    doc_a_title: str, chunks_a: list[dict], doc_b_title: str, chunks_b: list[dict]
) -> tuple[list[dict[str, Any]], str, int, int]:
    """Multi-Document Comparison Matrix with verbatim grounded citations."""
    ctx_a = "\n".join(f"[A-{c['chunk_index']}] {c['content']}" for c in chunks_a[:8])
    ctx_b = "\n".join(f"[B-{c['chunk_index']}] {c['content']}" for c in chunks_b[:8])
    sys_prompt = (
        "Compare two enterprise documents across key legal/technical dimensions. Return strictly valid JSON "
        "with key 'comparisons': list of {dimension, doc_a_position, doc_b_position, verdict, citations}."
    )
    user_prompt = f"Doc A ({doc_a_title}):\n{ctx_a}\n\nDoc B ({doc_b_title}):\n{ctx_b}"
    llm = await generate_text(sys_prompt, user_prompt, json_mode=True)
    parsed = parse_json_safely(llm.text)
    if (
        isinstance(parsed, dict)
        and isinstance(parsed.get("comparisons"), list)
        and parsed["comparisons"]
    ):
        return parsed["comparisons"], llm.provider, llm.input_tokens, llm.output_tokens

    dimensions = [
        ("Liability & Indemnification", r"liability|indemnif|cap"),
        ("Renewal & Termination", r"renew|terminat|notice"),
        ("Data Privacy & AI Training", r"data|gdpr|training|breach|retention"),
        ("SLA & Uptime Guarantees", r"uptime|sla|99\.|credit"),
    ]
    rows: list[dict[str, Any]] = []
    for dim, pat in dimensions:
        rx = re.compile(pat, re.IGNORECASE)
        match_a = next((c for c in chunks_a if rx.search(c["content"])), None)
        match_b = next((c for c in chunks_b if rx.search(c["content"])), None)
        rows.append(
            {
                "dimension": dim,
                "doc_a_position": (match_a["content"][:180] + "...")
                if match_a
                else "Not explicitly specified.",
                "doc_b_position": (match_b["content"][:180] + "...")
                if match_b
                else "Not explicitly specified.",
                "verdict": (
                    f"{doc_b_title} provides stronger explicit terms."
                    if (match_b and not match_a)
                    else f"Both documents address {dim.lower()} — review highlighted citations."
                ),
                "citations": [
                    f"{doc_a_title} [Chunk {match_a['chunk_index']}]" if match_a else None,
                    f"{doc_b_title} [Chunk {match_b['chunk_index']}]" if match_b else None,
                ],
            }
        )
    for r in rows:
        r["citations"] = [c for c in r["citations"] if c]
    return rows, llm.provider, llm.input_tokens, llm.output_tokens


async def synthesize_grounded_answer(
    query: str, chunks: list[RetrievedChunk]
) -> tuple[str, str, int, int]:
    """Synthesizes a citation-grounded response using retrieved Hybrid RAG chunks."""
    context = "\n\n".join(
        f"[{idx + 1}] ({c.document_title}, Chunk {c.chunk_index}): {c.content}"
        for idx, c in enumerate(chunks)
    )
    sys_prompt = (
        "Answer the user's question strictly using the numbered context chunks below. "
        "Cite sources inline using [1], [2], etc. Never invent facts not in the context."
    )
    user_prompt = f"Question: {query}\n\nContext:\n{context}"
    llm = await generate_text(sys_prompt, user_prompt, json_mode=False)
    if llm.text.strip():
        return llm.text.strip(), llm.provider, llm.input_tokens, llm.output_tokens

    # Grounded extractive synthesis fallback
    lines = [f"Based on Hybrid RAG retrieval across your documents for **{query}**:\n"]
    for idx, ch in enumerate(chunks[:3], start=1):
        snippet = ch.content.replace("\n", " ").strip()[:240]
        lines.append(f'- **[{idx}] {ch.document_title} (Chunk {ch.chunk_index}):** "{snippet}..."')
    return "\n".join(lines), llm.provider, llm.input_tokens, llm.output_tokens

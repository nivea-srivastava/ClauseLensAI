import math
import re
from dataclasses import dataclass

from app.ai.embeddings import cosine_similarity, embed_text

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "will",
    "shall",
    "not",
    "but",
    "what",
    "which",
    "how",
    "does",
}


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    content: str
    dense_score: float
    sparse_score: float
    rrf_score: float


def _bm25_keyword_score(query_tokens: list[str], doc_text: str) -> float:
    doc_tokens = [t for t in _WORD_RE.findall(doc_text.lower()) if t not in _STOPWORDS]
    if not doc_tokens or not query_tokens:
        return 0.0
    freq: dict[str, int] = {}
    for t in doc_tokens:
        freq[t] = freq.get(t, 0) + 1
    k1 = 1.5
    score = 0.0
    for qt in set(query_tokens):
        tf = freq.get(qt, 0)
        if tf > 0:
            score += (tf * (k1 + 1)) / (tf + k1 * (0.25 + 0.75 * (len(doc_tokens) / 80.0)))
    return round(score / (len(set(query_tokens)) + 0.5), 4)


async def hybrid_retrieve(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> tuple[list[float], list[RetrievedChunk]]:
    """
    Hybrid RAG Retrieval with Reciprocal Rank Fusion (RRF):
    1. Dense Vector Search (Cosine Similarity over embeddings)
    2. Sparse Keyword Search (BM25-style TF scoring)
    3. RRF Fusion: `1 / (60 + rank_dense) + 1 / (60 + rank_sparse)`
    Returns (query_embedding, top_k_ranked_chunks).
    """
    q_emb = await embed_text(query)
    q_tokens = [t for t in _WORD_RE.findall(query.lower()) if t not in _STOPWORDS]

    scored = []
    for c in candidates:
        dense = max(cosine_similarity(q_emb, c["embedding"]), 0.0)
        sparse = _bm25_keyword_score(q_tokens, c["content"])
        scored.append((c, dense, sparse))

    dense_order = sorted(range(len(scored)), key=lambda i: scored[i][1], reverse=True)
    sparse_order = sorted(range(len(scored)), key=lambda i: scored[i][2], reverse=True)

    dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
    sparse_rank = {idx: rank + 1 for rank, idx in enumerate(sparse_order)}

    results: list[RetrievedChunk] = []
    for idx, (c, dense, sparse) in enumerate(scored):
        rrf = (1.0 / (60 + dense_rank[idx])) + (1.0 / (60 + sparse_rank[idx]))
        # Boost chunks that actually match either vector or keyword strongly
        if dense > 0.15 or sparse > 0.1:
            rrf += 0.01 * (dense + min(sparse, 1.0))
        results.append(
            RetrievedChunk(
                chunk_id=c["id"],
                document_id=c["document_id"],
                document_title=c["document_title"],
                chunk_index=c["chunk_index"],
                content=c["content"],
                dense_score=round(dense, 4),
                sparse_score=round(sparse, 4),
                rrf_score=round(rrf, 6),
            )
        )

    results.sort(key=lambda r: r.rrf_score, reverse=True)
    return q_emb, results[:top_k]


def compute_faithfulness_eval(answer: str, chunks: list[RetrievedChunk]) -> dict[str, float | str]:
    """
    Groundedness & Faithfulness Evaluator (checks overlap between answer claims
    and retrieved source chunks to detect potential hallucinations).
    """
    if not chunks or not answer.strip():
        return {"faithfulness": 0.0, "relevance": 0.0, "hallucination_risk": "high"}

    source_tokens = set()
    for ch in chunks:
        source_tokens.update(t for t in _WORD_RE.findall(ch.content.lower()) if t not in _STOPWORDS)

    ans_tokens = [t for t in _WORD_RE.findall(answer.lower()) if t not in _STOPWORDS]
    if not ans_tokens:
        return {"faithfulness": 0.5, "relevance": 0.5, "hallucination_risk": "medium"}

    grounded = sum(1 for t in ans_tokens if t in source_tokens)
    faithfulness = round(min(0.45 + 0.55 * (grounded / len(ans_tokens)), 0.99), 2)
    relevance = round(
        min(0.55 + 0.45 * math.tanh(sum(c.rrf_score * 25 for c in chunks[:3])), 0.98), 2
    )
    risk = "low" if faithfulness >= 0.75 else ("medium" if faithfulness >= 0.55 else "high")
    return {"faithfulness": faithfulness, "relevance": relevance, "hallucination_risk": risk}

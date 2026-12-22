from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.semantic_cache import semantic_cache
from app.core.config import settings
from app.db.models import AIRunLog, Document
from app.db.session import engine, get_db

router = APIRouter(tags=["GenAI Ops, Evals & Health"])


@router.get("/health")
async def health() -> dict[str, str]:
    active_llm = (
        f"gemini:{settings.GEMINI_MODEL} (free)"
        if settings.GEMINI_API_KEY
        else (
            f"groq:{settings.GROQ_MODEL} (free)"
            if settings.GROQ_API_KEY
            else "local-extractive-engine (free)"
        )
    )
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "active_llm": active_llm,
        "db_dialect": engine.dialect.name,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@router.get("/ops/metrics")
async def genai_ops_metrics(db: AsyncSession = Depends(get_db)) -> dict:
    """GenAI Observability & LLM-as-a-Judge Eval Dashboard metrics."""
    logs = (
        (await db.execute(select(AIRunLog).order_by(desc(AIRunLog.created_at)).limit(50)))
        .scalars()
        .all()
    )
    docs = (await db.execute(select(Document))).scalars().all()

    total_runs = len(logs)
    cache_hits = sum(1 for r in logs if r.cache_hit)
    blocked = sum(1 for r in logs if r.guardrail_blocked)
    pii_redacted = sum(r.pii_redacted_count for r in logs)
    faith_vals = [r.faithfulness_score for r in logs if r.faithfulness_score is not None]
    avg_faith = round(sum(faith_vals) / len(faith_vals), 2) if faith_vals else 0.0
    avg_latency = round(sum(r.latency_ms for r in logs) / total_runs, 1) if total_runs else 0.0
    total_tokens = sum(r.input_tokens + r.output_tokens for r in logs)

    redis_ok = (await semantic_cache.get_client()) is not None

    return {
        "summary": {
            "documents_indexed": len(docs),
            "total_chunks": sum(d.chunk_count for d in docs),
            "total_runs": total_runs,
            "semantic_cache_hit_rate": round((cache_hits / total_runs) * 100, 1)
            if total_runs
            else 0.0,
            "guardrail_blocks": blocked,
            "pii_redactions": pii_redacted,
            "avg_faithfulness": avg_faith,
            "avg_latency_ms": avg_latency,
            "total_tokens": total_tokens,
            "estimated_cost_usd": 0.0,
            "redis_connected": redis_ok,
            "prompt_version": settings.PROMPT_VERSION,
        },
        "recent_runs": [
            {
                "id": r.id,
                "workflow": r.workflow,
                "provider": r.provider,
                "query_preview": r.query_preview,
                "cache_hit": r.cache_hit,
                "guardrail_blocked": r.guardrail_blocked,
                "latency_ms": r.latency_ms,
                "faithfulness_score": r.faithfulness_score,
                "created_at": r.created_at.isoformat(),
            }
            for r in logs[:15]
        ],
    }

import json
import time
from typing import Any

from redis.asyncio import Redis

from app.ai.embeddings import cosine_similarity
from app.core.config import settings


class SemanticCache:
    """
    Redis-backed Semantic Cache:
    Instead of exact string matching, compares the incoming query's vector embedding
    against cached queries (Cosine Similarity >= 0.92). Similar questions get an
    instant <10ms response at $0 LLM cost!
    """

    def __init__(self) -> None:
        self._client: Redis | None = None
        self._offline_until: float = 0.0
        self._mem_entries: list[dict[str, Any]] = []

    async def get_client(self) -> Redis | None:
        if not settings.REDIS_URL or not settings.REDIS_URL.strip():
            return None
        if self._client is None:
            if time.time() < self._offline_until:
                return None
            try:
                client = Redis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
                await client.ping()
                self._client = client
            except Exception:
                self._offline_until = time.time() + 30.0
                return None
        return self._client

    async def lookup(self, scope_key: str, query_embedding: list[float]) -> dict[str, Any] | None:
        entries = await self._load_entries(scope_key)
        best_sim = 0.0
        best_payload: dict[str, Any] | None = None
        for entry in entries:
            sim = cosine_similarity(query_embedding, entry["embedding"])
            if sim >= settings.SEMANTIC_CACHE_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_payload = entry["response"]
        if best_payload is not None:
            return {**best_payload, "semantic_similarity": round(best_sim, 4)}
        return None

    async def store(
        self, scope_key: str, query_embedding: list[float], response: dict[str, Any]
    ) -> None:
        record = {
            "scope": scope_key,
            "embedding": query_embedding,
            "response": response,
            "ts": time.time(),
        }
        client = await self.get_client()
        if client is not None:
            try:
                redis_key = f"semcache:{scope_key}"
                await client.lpush(redis_key, json.dumps(record, default=str))
                await client.ltrim(redis_key, 0, 24)
                await client.expire(redis_key, 3600)
                return
            except Exception:
                pass
        self._mem_entries.insert(0, record)
        self._mem_entries = self._mem_entries[:50]

    async def _load_entries(self, scope_key: str) -> list[dict[str, Any]]:
        client = await self.get_client()
        if client is not None:
            try:
                raw_items = await client.lrange(f"semcache:{scope_key}", 0, 24)
                return [json.loads(i) for i in raw_items]
            except Exception:
                pass
        return [e for e in self._mem_entries if e["scope"] == scope_key]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


semantic_cache = SemanticCache()

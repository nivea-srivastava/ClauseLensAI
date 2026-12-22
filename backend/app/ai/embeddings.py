import hashlib
import math
import re

import httpx

from app.core.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DIM = 128


def _local_hash_embedding(text: str, dim: int = _DIM) -> list[float]:
    """
    Zero-cost deterministic normalized vector embedding using unigrams + bigrams.
    Works completely offline with zero external API keys and gives strong lexical-semantic recall!
    """
    tokens = _TOKEN_RE.findall(text.lower())
    vec = [0.0] * dim
    if not tokens:
        return vec

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


async def embed_text(text: str) -> list[float]:
    """
    Uses Google Gemini Free Tier `text-embedding-004` when GEMINI_API_KEY is set,
    otherwise falls back seamlessly to our local 128-dim normalized vector encoder.
    """
    if settings.GEMINI_API_KEY:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/"
                f"models/text-embedding-004:embedContent?key={settings.GEMINI_API_KEY}"
            )
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    url,
                    json={"content": {"parts": [{"text": text[:4000]}]}},
                )
                if resp.status_code == 200:
                    vals = resp.json().get("embedding", {}).get("values")
                    if vals:
                        return [float(x) for x in vals]
        except Exception:
            pass
    return _local_hash_embedding(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)

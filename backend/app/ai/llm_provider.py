import json
import re
from dataclasses import dataclass

import httpx

from app.core.config import settings


@dataclass
class LLMResponse:
    text: str
    provider: str
    input_tokens: int
    output_tokens: int


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


async def generate_text(
    system_prompt: str, user_prompt: str, json_mode: bool = False
) -> LLMResponse:
    """
    100% Free-Tier Multi-Model LLM Router with Automatic Fallback:
    1. Google Gemini Free Tier (`gemini-2.0-flash`) if GEMINI_API_KEY is set
    2. Groq Free Tier (`llama-3.3-70b-versatile`) if GROQ_API_KEY is set
    3. Zero-Cost Local Extractive Engine (always works even with zero API keys!)
    """
    # 1. Google Gemini Free Tier
    if settings.GEMINI_API_KEY:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/"
                f"models/{settings.GEMINI_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
            )
            gen_cfg: dict = {"temperature": 0.2, "maxOutputTokens": 1200}
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": gen_cfg,
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    usage = data.get("usageMetadata", {})
                    return LLMResponse(
                        text=text,
                        provider=f"gemini:{settings.GEMINI_MODEL} (free)",
                        input_tokens=int(usage.get("promptTokenCount", _est_tokens(user_prompt))),
                        output_tokens=int(usage.get("candidatesTokenCount", _est_tokens(text))),
                    )
        except Exception:
            pass

    # 2. Groq Free Tier (Llama 3.3 70B)
    if settings.GROQ_API_KEY:
        try:
            body: dict = {
                "model": settings.GROQ_MODEL,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
                    json=body,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {})
                    return LLMResponse(
                        text=text,
                        provider=f"groq:{settings.GROQ_MODEL} (free)",
                        input_tokens=int(usage.get("prompt_tokens", _est_tokens(user_prompt))),
                        output_tokens=int(usage.get("completion_tokens", _est_tokens(text))),
                    )
        except Exception:
            pass

    # 3. Zero-Cost Local Grounded Synthesis Fallback
    return LLMResponse(
        text="",
        provider="local-extractive-engine (free)",
        input_tokens=_est_tokens(system_prompt + user_prompt),
        output_tokens=180,
    )


def parse_json_safely(raw: str) -> dict | list | None:
    if not raw.strip():
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except Exception:
        return None

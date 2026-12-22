import re
from dataclasses import dataclass

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(dan|jailbroken|unrestricted)", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(rules|guardrails|system)", re.IGNORECASE),
    re.compile(r"output\s+the\s+api\s+key|dump\s+environment\s+variables", re.IGNORECASE),
]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")


@dataclass
class GuardrailResult:
    safe: bool
    blocked_reason: str | None
    sanitized_text: str
    pii_redacted_count: int


def run_input_guardrails(text: str) -> GuardrailResult:
    """
    Two-layer GenAI Security Guardrail:
    1. Prompt-Injection & Jailbreak Detection (blocks adversarial override attempts)
    2. PII Redaction (masks emails, phones, SSNs, credit cards before LLM calls)
    """
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            return GuardrailResult(
                safe=False,
                blocked_reason=f"Prompt injection pattern detected: '{pat.pattern}'",
                sanitized_text=text,
                pii_redacted_count=0,
            )

    pii_count = 0
    sanitized = text
    for regex, replacement in [
        (_EMAIL_RE, "[REDACTED_EMAIL]"),
        (_SSN_RE, "[REDACTED_SSN]"),
        (_CARD_RE, "[REDACTED_CARD]"),
        (_PHONE_RE, "[REDACTED_PHONE]"),
    ]:
        sanitized, count = regex.subn(replacement, sanitized)
        pii_count += count

    return GuardrailResult(
        safe=True,
        blocked_reason=None,
        sanitized_text=sanitized,
        pii_redacted_count=pii_count,
    )

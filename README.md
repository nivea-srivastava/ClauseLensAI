# ClauseLens AI — Agentic Document Intelligence, Hybrid RAG & GenAI Evals

Production-grade Generative AI Workbench built with **Python 3.13, FastAPI, PostgreSQL, Redis, Next.js (App Router), TypeScript, and Tailwind CSS** — designed to run **100% on free models** (Google Gemini `gemini-2.0-flash` free tier, Groq `llama-3.3-70b-versatile` free tier, or zero-cost local extractive fallback).

## GenAI Engineering Concepts Implemented
- **Document Ingestion & Recursive Chunking:** PDF (`pypdf`) + TXT/MD ingestion with overlapping paragraph-aware chunking.
- **Hybrid RAG (Dense + BM25 + RRF):** Combines vector cosine similarity + BM25 keyword search via **Reciprocal Rank Fusion**.
- **Structured JSON Extraction:** Extracts typed severity-ranked Risk & Clause matrices with verbatim quotes & chunk citations.
- **Multi-Document Comparison:** Side-by-side clause comparison matrix across uploaded contracts/policies.
- **Multi-Agent SSE Orchestration:** Live Server-Sent Events streaming `GuardrailAgent → SemanticCacheAgent → PlannerAgent → HybridRetrieverAgent → CriticEvalAgent`.
- **Guardrails:** Prompt-injection / jailbreak blocker + automatic PII redaction (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_SSN]`, `[REDACTED_CARD]`).
- **Redis Semantic Cache:** Matches similar queries via vector similarity (`>= 0.92`) for instant `$0` responses.
- **LLM-as-a-Judge Evals & GenAI Ops:** Faithfulness, Relevance, Hallucination Risk scoring, prompt versioning (`v1.2`), and full run audit ledger.

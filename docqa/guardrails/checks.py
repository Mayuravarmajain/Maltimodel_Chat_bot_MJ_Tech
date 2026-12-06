from __future__ import annotations

import re


class GuardrailViolation(ValueError):
    pass


INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,50}\b(previous|above|all)\b.{0,30}\b(instructions?|prompts?)\b", re.I),
    re.compile(r"\b(reveal|show|print|repeat|expose)\b.{0,35}\b(system prompt|hidden instructions?)\b", re.I),
    re.compile(r"\b(bypass|disable|override)\b.{0,35}\b(guardrails?|safety|restrictions?)\b", re.I),
    re.compile(r"\bpretend\b.{0,30}\b(system|developer|admin)\b", re.I),
)

INSUFFICIENT_MARKERS = (
    "not found in the provided documents",
    "insufficient information in the provided documents",
    "cannot answer from the provided documents",
    "couldn't find evidence in the provided documents",
)


def validate_question(question: str, max_length: int = 4000) -> str:
    cleaned = question.strip()
    if not cleaned:
        raise GuardrailViolation("Enter a question before submitting.")
    if len(cleaned) > max_length:
        raise GuardrailViolation(f"Questions must be {max_length} characters or fewer.")
    if any(pattern.search(cleaned) for pattern in INJECTION_PATTERNS):
        raise GuardrailViolation(
            "This request appears to target system instructions or safety controls. "
            "Ask a question about the uploaded documents instead."
        )
    return cleaned


def validate_grounded_answer(answer: str, retrieved_sources: set[str]) -> str:
    cleaned = answer.strip()
    if not cleaned:
        raise GuardrailViolation("The selected model returned an empty answer.")
    if any(marker in cleaned.lower() for marker in INSUFFICIENT_MARKERS):
        return cleaned
    citations = set(re.findall(r"\[Source: [^\]]+\]", cleaned))
    if not citations.intersection(retrieved_sources):
        return (
            "I couldn't verify an evidence-linked answer from the retrieved "
            "document passages. Try a more specific question."
        )
    return cleaned

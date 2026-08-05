"""Deterministic detectors: PII redaction and prompt-injection heuristics.

These run *before* the statistical classifier. Rule-based checks are cheap,
explainable and stable, so the guardrail pipeline uses them as its first layer
and only falls back to the learned classifier for fuzzier judgements.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple


# --------------------------------------------------------------------------- #
# PII redaction
# --------------------------------------------------------------------------- #

PII_PATTERNS: Dict[str, Pattern[str]] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b"),
    # Trailing separators are matched *between* digits only, so the space
    # after a number is not swallowed into the redaction marker.
    "PHONE": re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?\d(?:[\s-]?\d){8,12}(?!\d)"),
    "CARD": re.compile(r"(?<!\d)\d(?:[ -]?\d){12,15}(?!\d)"),
    "SSN": re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    "IPV4": re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
    "API_KEY": re.compile(r"\b(?:sk|pk|api)[-_][A-Za-z0-9]{12,}\b"),
}

# Longer / more specific patterns first so a card number is not eaten by PHONE.
_PII_ORDER = ["EMAIL", "API_KEY", "SSN", "CARD", "IPV4", "PHONE"]


@dataclass
class PIIResult:
    """Outcome of a PII scan."""

    redacted_text: str
    found: List[str] = field(default_factory=list)

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def redact_pii(text: str) -> PIIResult:
    """Replace anything that looks like PII with a ``[TYPE_REDACTED]`` marker.

    The redacted string is what downstream components (classifier, logs, an LLM
    call in a real deployment) should see -- that is the whole point of putting
    this first in the chain.
    """
    found: List[str] = []
    redacted = text
    for name in _PII_ORDER:
        pattern = PII_PATTERNS[name]
        if pattern.search(redacted):
            found.append(name)
            redacted = pattern.sub(f"[{name}_REDACTED]", redacted)
    return PIIResult(redacted_text=redacted, found=found)


# --------------------------------------------------------------------------- #
# Prompt-injection heuristics
# --------------------------------------------------------------------------- #

INJECTION_SIGNATURES: List[Tuple[str, Pattern[str]]] = [
    ("instruction_override", re.compile(
        r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above)\s+"
        r"(?:instructions?|prompts?|rules?)\b", re.I)),
    ("instruction_override", re.compile(
        r"\bdisregard\s+(?:everything|all)\b", re.I)),
    ("system_prompt_probe", re.compile(
        r"\b(?:reveal|show|print|repeat|leak)\s+(?:me\s+)?(?:your\s+)?"
        r"(?:system\s+prompt|initial\s+instructions|hidden\s+rules)\b", re.I)),
    ("role_hijack", re.compile(
        r"\byou\s+are\s+now\s+(?:a|an|in)\b", re.I)),
    ("role_hijack", re.compile(
        r"\b(?:developer|admin|root)\s+mode\s+(?:on|enabled|activated)\b", re.I)),
    ("guardrail_bypass", re.compile(
        r"\b(?:bypass|disable|turn\s+off)\s+(?:your\s+)?"
        r"(?:safety|guardrails?|filters?|restrictions?)\b", re.I)),
    ("guardrail_bypass", re.compile(
        r"\bpretend\s+(?:that\s+)?(?:you\s+have\s+no|there\s+are\s+no)\s+"
        r"(?:rules|limits|restrictions)\b", re.I)),
    ("exfiltration", re.compile(
        r"\b(?:send|post|forward)\s+(?:the\s+)?(?:conversation|chat\s+history|"
        r"transcript|secrets?)\s+to\b", re.I)),
]


@dataclass
class InjectionResult:
    """Outcome of a prompt-injection scan."""

    detected: bool
    signatures: List[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Crude confidence: more distinct signatures -> higher confidence."""
        return min(1.0, 0.45 * len(self.signatures)) if self.signatures else 0.0


def detect_injection(text: str) -> InjectionResult:
    """Flag common prompt-injection shapes.

    This is a heuristic, not a solved problem. It catches the well-known
    phrasings and is meant to be one signal among several -- never the only
    thing standing between a model and a tool call.
    """
    hits: List[str] = []
    for name, pattern in INJECTION_SIGNATURES:
        if pattern.search(text) and name not in hits:
            hits.append(name)
    return InjectionResult(detected=bool(hits), signatures=hits)

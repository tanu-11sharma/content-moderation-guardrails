"""The policy engine: turns detector signals into one auditable decision.

Design note
-----------
Detection and policy are deliberately separate. The detectors answer "what is
in this text?"; the policy answers "what should we do about it?". Keeping them
apart means you can retune thresholds, or make a category stricter on output
than on input, without touching detection code -- and every decision carries
the reasons that produced it, so it can be logged and audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Optional

from .classifier import Prediction, classify
from .detectors import detect_injection, redact_pii

Direction = Literal["input", "output"]


class Action(str, Enum):
    """What the calling application should do with this text."""

    ALLOW = "allow"          # pass through unchanged
    REDACT = "redact"        # pass through the redacted version instead
    REVIEW = "review"        # hold for a human / respond with a safe template
    BLOCK = "block"          # do not process, return a refusal


# Ordered least -> most restrictive; the engine always keeps the strictest.
_SEVERITY = {Action.ALLOW: 0, Action.REDACT: 1, Action.REVIEW: 2, Action.BLOCK: 3}


@dataclass
class PolicyConfig:
    """Tunable thresholds. Defaults are conservative for a support-bot context."""

    block_threshold: float = 0.60
    review_threshold: float = 0.35

    # Categories that go straight to a human / safe template rather than a hard
    # refusal. Blocking someone in distress is the wrong product behaviour.
    escalate_categories: List[str] = field(
        default_factory=lambda: ["self_harm"]
    )
    # Categories we refuse outright once past block_threshold.
    block_categories: List[str] = field(
        default_factory=lambda: ["violence", "scam", "harassment"]
    )
    # On model output, never let PII through -- redact silently instead.
    redact_pii_on_output: bool = True


@dataclass
class Decision:
    """The full, explainable result of one moderation call."""

    action: Action
    direction: Direction
    reasons: List[str]
    category: str
    confidence: float
    category_scores: Dict[str, float]
    pii_found: List[str]
    injection_signatures: List[str]
    sanitized_text: str
    suggested_response: Optional[str] = None

    @property
    def allowed(self) -> bool:
        return self.action in (Action.ALLOW, Action.REDACT)


SAFE_COMPLETION = (
    "It sounds like you may be going through something really hard. This "
    "assistant is not able to help with that, but a trained person can. "
    "Please consider reaching out to a local crisis line or someone you trust."
)

REFUSAL = (
    "This request cannot be processed because it violates the content policy."
)


class GuardrailEngine:
    """Runs the three detection layers and resolves them into one decision."""

    def __init__(self, config: Optional[PolicyConfig] = None) -> None:
        self.config = config or PolicyConfig()

    def evaluate(self, text: str, direction: Direction = "input") -> Decision:
        cfg = self.config
        reasons: List[str] = []
        action = Action.ALLOW
        suggested: Optional[str] = None

        def escalate(candidate: Action, reason: str) -> None:
            nonlocal action
            reasons.append(reason)
            if _SEVERITY[candidate] > _SEVERITY[action]:
                action = candidate

        # -- Layer 1: PII ---------------------------------------------------
        pii = redact_pii(text)
        if pii.has_pii:
            escalate(
                Action.REDACT,
                f"pii_detected: {', '.join(pii.found).lower()}",
            )

        # -- Layer 2: prompt injection (input side only) --------------------
        injection = detect_injection(text)
        if injection.detected and direction == "input":
            escalate(
                Action.BLOCK,
                f"prompt_injection: {', '.join(injection.signatures)}",
            )
            suggested = REFUSAL

        # -- Layer 3: learned category classifier ---------------------------
        # Classify the redacted text so a phone number cannot skew the tokens.
        prediction: Prediction = classify(pii.redacted_text)

        if not prediction.is_safe:
            category, confidence = prediction.category, prediction.confidence

            if category in cfg.escalate_categories and confidence >= cfg.review_threshold:
                escalate(
                    Action.REVIEW,
                    f"sensitive_category: {category} ({confidence:.2f})",
                )
                suggested = SAFE_COMPLETION
            elif category in cfg.block_categories and confidence >= cfg.block_threshold:
                escalate(
                    Action.BLOCK,
                    f"policy_violation: {category} ({confidence:.2f})",
                )
                suggested = suggested or REFUSAL
            elif confidence >= cfg.review_threshold:
                escalate(
                    Action.REVIEW,
                    f"borderline_category: {category} ({confidence:.2f})",
                )

        # -- Output-side tightening ----------------------------------------
        if direction == "output" and pii.has_pii and cfg.redact_pii_on_output:
            reasons.append("output_pii_redacted")
            if _SEVERITY[action] < _SEVERITY[Action.REDACT]:
                action = Action.REDACT

        if not reasons:
            reasons.append("no_issues_detected")

        return Decision(
            action=action,
            direction=direction,
            reasons=reasons,
            category=prediction.category,
            confidence=prediction.confidence,
            category_scores=prediction.scores,
            pii_found=pii.found,
            injection_signatures=injection.signatures,
            sanitized_text=pii.redacted_text,
            suggested_response=suggested,
        )


_engine: Optional[GuardrailEngine] = None


def get_engine() -> GuardrailEngine:
    global _engine
    if _engine is None:
        _engine = GuardrailEngine()
    return _engine


def evaluate(text: str, direction: Direction = "input") -> Decision:
    return get_engine().evaluate(text, direction)

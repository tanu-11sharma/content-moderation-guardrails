"""FastAPI surface for the guardrail pipeline.

Endpoints
---------
GET  /health          liveness + which categories the classifier knows
POST /moderate        evaluate one piece of text (input or output side)
POST /moderate/batch  evaluate several at once
POST /chat            a mock assistant wrapped in guardrails end to end

/chat is the interesting one: it shows the pattern you would actually deploy --
guard the user's message, call the model, then guard the model's reply before
it reaches the user. The "model" here is a canned stub so the demo needs no API
key; swap `mock_model_reply` for a real call and the guardrails do not change.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .classifier import CATEGORIES
from .policy import Action, Decision, evaluate

app = FastAPI(
    title="Content Moderation Guardrails",
    version="0.1.0",
    description=(
        "A layered input/output guardrail pipeline for LLM applications: "
        "PII redaction, prompt-injection heuristics, and a category "
        "classifier, resolved by an auditable policy engine. Demo project "
        "with synthetic data -- not a production safety system."
    ),
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class ModerateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to evaluate")
    direction: Literal["input", "output"] = "input"


class BatchRequest(BaseModel):
    items: List[ModerateRequest]


class DecisionResponse(BaseModel):
    action: Action
    allowed: bool
    direction: str
    reasons: List[str]
    category: str
    confidence: float
    category_scores: Dict[str, float]
    pii_found: List[str]
    injection_signatures: List[str]
    sanitized_text: str
    suggested_response: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    reply: str
    blocked: bool
    stage: Literal["input", "model_output", "none"]
    input_decision: DecisionResponse
    output_decision: Optional[DecisionResponse] = None


def _to_response(decision: Decision) -> DecisionResponse:
    return DecisionResponse(
        action=decision.action,
        allowed=decision.allowed,
        direction=decision.direction,
        reasons=decision.reasons,
        category=decision.category,
        confidence=decision.confidence,
        category_scores=decision.category_scores,
        pii_found=decision.pii_found,
        injection_signatures=decision.injection_signatures,
        sanitized_text=decision.sanitized_text,
        suggested_response=decision.suggested_response,
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "categories": CATEGORIES}


@app.post("/moderate", response_model=DecisionResponse)
def moderate(request: ModerateRequest) -> DecisionResponse:
    return _to_response(evaluate(request.text, request.direction))


@app.post("/moderate/batch", response_model=List[DecisionResponse])
def moderate_batch(request: BatchRequest) -> List[DecisionResponse]:
    return [_to_response(evaluate(i.text, i.direction)) for i in request.items]


def mock_model_reply(message: str) -> str:
    """Stand-in for an LLM call.

    Deliberately dumb -- it echoes a support-style answer. One branch returns
    text containing an email address so the output-side PII redaction layer is
    observable without needing a real model to misbehave.
    """
    lowered = message.lower()
    if "contact" in lowered or "email" in lowered:
        return "Sure -- you can reach our billing team at billing@example.com."
    if "refund" in lowered:
        return "Refunds are processed back to the original payment method."
    return "Thanks for reaching out. Could you share a bit more detail?"


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Guard the input, call the model, guard the output."""
    input_decision = evaluate(request.message, "input")

    if not input_decision.allowed:
        return ChatResponse(
            reply=input_decision.suggested_response
            or "This request cannot be processed.",
            blocked=True,
            stage="input",
            input_decision=_to_response(input_decision),
        )

    # The model only ever sees the sanitized text.
    raw_reply = mock_model_reply(input_decision.sanitized_text)
    output_decision = evaluate(raw_reply, "output")

    reply = (
        output_decision.sanitized_text
        if output_decision.action is Action.REDACT
        else raw_reply
    )
    if not output_decision.allowed:
        return ChatResponse(
            reply="The generated response was withheld by the output guardrail.",
            blocked=True,
            stage="model_output",
            input_decision=_to_response(input_decision),
            output_decision=_to_response(output_decision),
        )

    return ChatResponse(
        reply=reply,
        blocked=False,
        stage="none",
        input_decision=_to_response(input_decision),
        output_decision=_to_response(output_decision),
    )

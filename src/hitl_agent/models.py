"""Pydantic schemas and LangGraph state types for the HITL support agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field


class TriageDecision(BaseModel):
    """Structured triage proposal returned by the LLM."""

    action: Literal["reply_only", "issue_refund", "escalate"] = Field(
        description=(
            "Choose 'reply_only' for questions/invoices without refund, "
            "'issue_refund' for eligible refund requests, or 'escalate' for "
            "policy exceptions or out-of-window claims."
        )
    )
    refund_amount: float = Field(
        ge=0.0,
        description="Proposed refund amount in USD. Use 0.0 when action is 'reply_only'.",
    )
    reason: str = Field(
        description="Short internal explanation referencing order amount and return window."
    )
    draft_email: str = Field(
        description="Concise, polite email draft addressed to the customer."
    )


class RejectionDraft(BaseModel):
    """Polite denial email generated after a human reviewer rejects a request."""

    final_email: str = Field(
        description="Concise, empathetic denial email grounded in the reviewer's reason."
    )


class SupportState(TypedDict, total=False):
    """State persisted across LangGraph nodes and SQLite checkpoints."""

    thread_id: str
    order_id: str
    customer_message: str
    order_record: dict[str, Any]

    # LLM triage output
    action: Literal["reply_only", "issue_refund", "escalate"]
    refund_amount: float
    reason: str
    draft_email: str

    # Human-in-the-loop review fields
    approval_status: Literal["auto_approved", "approved", "edited", "rejected"]
    reviewer: str
    rejection_reason: str

    # Execution outputs
    final_email: str
    ledger_entry: dict[str, Any] | None
    status: Literal["completed", "rejected"]

    # Telemetry
    llm_calls: int
    token_usage: dict[str, int]

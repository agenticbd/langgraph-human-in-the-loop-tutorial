"""Core LangGraph Human-in-the-Loop workflow with interrupt() and Command."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from hitl_agent.llm import SupportLLM
from hitl_agent.models import SupportState
from hitl_agent.store import get_order, log_sent_email, record_refund

APPROVAL_THRESHOLD = 50.0


def _merge_usage(
    existing: dict[str, int] | None, inp: int, out: int, tot: int
) -> dict[str, int]:
    cur = existing or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return {
        "input_tokens": cur.get("input_tokens", 0) + inp,
        "output_tokens": cur.get("output_tokens", 0) + out,
        "total_tokens": cur.get("total_tokens", 0) + tot,
    }


def build_support_graph(
    *,
    checkpointer: Any,
    llm: SupportLLM,
    state_dir: Path,
):
    """Compile the customer support HITL StateGraph with the given checkpointer."""

    def triage_and_draft(state: SupportState) -> dict[str, Any]:
        order = get_order(state["order_id"])
        res = llm.triage(order, state["customer_message"])
        decision = res.parsed
        return {
            "order_record": order,
            "action": decision.action,
            "refund_amount": round(float(decision.refund_amount), 2),
            "reason": decision.reason,
            "draft_email": decision.draft_email,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": _merge_usage(
                state.get("token_usage"),
                res.input_tokens,
                res.output_tokens,
                res.total_tokens,
            ),
        }

    def route_after_triage(
        state: SupportState,
    ) -> Literal["execute_action", "human_review"]:
        action = state["action"]
        amount = float(state.get("refund_amount", 0.0))
        if action == "reply_only":
            return "execute_action"
        if action == "issue_refund" and amount < APPROVAL_THRESHOLD:
            return "execute_action"
        return "human_review"

    def human_review(
        state: SupportState,
    ) -> Command[Literal["execute_action", "handle_rejection"]]:
        """Pause execution and persist a review payload to the checkpointer."""
        payload = {
            "order_id": state["order_id"],
            "customer_name": state["order_record"]["customer_name"],
            "item": state["order_record"]["item"],
            "proposed_action": state["action"],
            "proposed_refund": state["refund_amount"],
            "reason": state["reason"],
            "draft_email": state["draft_email"],
            "allowed_decisions": ["approve", "edit", "reject"],
        }
        decision = interrupt(payload)

        if not isinstance(decision, dict) or "decision" not in decision:
            raise ValueError("Resume payload must be a dict containing a 'decision' key.")

        choice = decision["decision"]
        reviewer = decision.get("reviewer", "human-reviewer")

        if choice == "approve":
            return Command(
                goto="execute_action",
                update={
                    "approval_status": "approved",
                    "reviewer": reviewer,
                },
            )
        if choice == "edit":
            edited_amount = (
                round(float(decision["approved_amount"]), 2)
                if decision.get("approved_amount") is not None
                else state["refund_amount"]
            )
            edited_email = decision.get("edited_email") or state["draft_email"]
            return Command(
                goto="execute_action",
                update={
                    "approval_status": "edited",
                    "reviewer": reviewer,
                    "refund_amount": edited_amount,
                    "draft_email": edited_email,
                },
            )
        if choice == "reject":
            return Command(
                goto="handle_rejection",
                update={
                    "approval_status": "rejected",
                    "reviewer": reviewer,
                    "rejection_reason": decision.get("reason", "Rejected by reviewer"),
                },
            )
        raise ValueError(f"Unsupported human decision: {choice!r}")

    def execute_action(state: SupportState) -> dict[str, Any]:
        order = state["order_record"]
        approval_status = state.get("approval_status", "auto_approved")
        reviewer = state.get("reviewer", "policy-auto")
        amount = round(float(state.get("refund_amount", 0.0)), 2)

        ledger_entry = None
        should_refund = amount > 0.0 and (
            state["action"] == "issue_refund"
            or approval_status in ("approved", "edited")
        )
        if should_refund:
            ledger_entry = record_refund(
                state_dir,
                thread_id=state["thread_id"],
                order_id=state["order_id"],
                customer_email=order["customer_email"],
                amount=amount,
                approval_status=approval_status,
                reviewer=reviewer,
            )

        log_sent_email(
            state_dir,
            thread_id=state["thread_id"],
            order_id=state["order_id"],
            to_email=order["customer_email"],
            body=state["draft_email"],
            status="completed",
        )
        return {
            "approval_status": approval_status,
            "reviewer": reviewer,
            "final_email": state["draft_email"],
            "ledger_entry": ledger_entry,
            "status": "completed",
        }

    def handle_rejection(state: SupportState) -> dict[str, Any]:
        order = state["order_record"]
        res = llm.draft_rejection(
            order,
            state["customer_message"],
            state.get("rejection_reason", "Outside policy"),
        )
        final_email = res.parsed.final_email
        log_sent_email(
            state_dir,
            thread_id=state["thread_id"],
            order_id=state["order_id"],
            to_email=order["customer_email"],
            body=final_email,
            status="rejected",
        )
        return {
            "final_email": final_email,
            "ledger_entry": None,
            "status": "rejected",
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_usage": _merge_usage(
                state.get("token_usage"),
                res.input_tokens,
                res.output_tokens,
                res.total_tokens,
            ),
        }

    builder = StateGraph(SupportState)
    builder.add_node("triage_and_draft", triage_and_draft)
    builder.add_node("human_review", human_review)
    builder.add_node("execute_action", execute_action)
    builder.add_node("handle_rejection", handle_rejection)

    builder.add_edge(START, "triage_and_draft")
    builder.add_conditional_edges(
        "triage_and_draft",
        route_after_triage,
        {
            "execute_action": "execute_action",
            "human_review": "human_review",
        },
    )
    builder.add_edge("execute_action", END)
    builder.add_edge("handle_rejection", END)

    return builder.compile(checkpointer=checkpointer)

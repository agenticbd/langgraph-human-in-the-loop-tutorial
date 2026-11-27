"""Experiment: prove that putting an LLM call before interrupt() runs it twice on resume."""

from __future__ import annotations

import argparse
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from hitl_agent.llm import MODEL_ID, SupportLLM, create_llm
from hitl_agent.store import get_order


class CountingLLM:
    """Tracks real invocations and token counts even across interrupted nodes."""

    def __init__(self, inner: SupportLLM) -> None:
        self.inner = inner
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def triage(self, order: dict[str, Any], message: str):
        res = self.inner.triage(order, message)
        self.calls += 1
        self.input_tokens += res.input_tokens
        self.output_tokens += res.output_tokens
        self.total_tokens += res.total_tokens
        return res


class TrapState(TypedDict, total=False):
    order_id: str
    message: str
    refund_amount: float
    draft_email: str
    approved: bool


def run_naive_single_node(llm: CountingLLM, order: dict[str, Any], message: str) -> dict[str, Any]:
    def triage_and_approve(state: TrapState) -> dict[str, Any]:
        # Trap: LLM call happens BEFORE interrupt() inside the same node.
        res = llm.triage(order, state["message"])
        decision = interrupt(
            {"refund_amount": res.parsed.refund_amount, "draft_email": res.parsed.draft_email}
        )
        return {
            "refund_amount": res.parsed.refund_amount,
            "draft_email": res.parsed.draft_email,
            "approved": decision == "approve",
        }

    builder = StateGraph(TrapState)
    builder.add_node("triage_and_approve", triage_and_approve)
    builder.add_edge(START, "triage_and_approve")
    builder.add_edge("triage_and_approve", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "naive-1"}}

    paused = graph.invoke({"order_id": order["order_id"], "message": message}, config=cfg)
    assert "__interrupt__" in paused
    calls_before_resume = llm.calls
    final = graph.invoke(Command(resume="approve"), config=cfg)
    return {
        "pattern": "naive_single_node",
        "calls_before_resume": calls_before_resume,
        "calls_after_resume": llm.calls,
        "input_tokens": llm.input_tokens,
        "output_tokens": llm.output_tokens,
        "total_tokens": llm.total_tokens,
        "approved": final["approved"],
    }


def run_separated_two_nodes(llm: CountingLLM, order: dict[str, Any], message: str) -> dict[str, Any]:
    def triage_node(state: TrapState) -> dict[str, Any]:
        res = llm.triage(order, state["message"])
        return {
            "refund_amount": res.parsed.refund_amount,
            "draft_email": res.parsed.draft_email,
        }

    def approval_node(state: TrapState) -> dict[str, Any]:
        # Clean: interrupt() lives in its own node with zero LLM calls before it.
        decision = interrupt(
            {"refund_amount": state["refund_amount"], "draft_email": state["draft_email"]}
        )
        return {"approved": decision == "approve"}

    builder = StateGraph(TrapState)
    builder.add_node("triage_node", triage_node)
    builder.add_node("approval_node", approval_node)
    builder.add_edge(START, "triage_node")
    builder.add_edge("triage_node", "approval_node")
    builder.add_edge("approval_node", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "separated-1"}}

    paused = graph.invoke({"order_id": order["order_id"], "message": message}, config=cfg)
    assert "__interrupt__" in paused
    calls_before_resume = llm.calls
    final = graph.invoke(Command(resume="approve"), config=cfg)
    return {
        "pattern": "separated_two_nodes",
        "calls_before_resume": calls_before_resume,
        "calls_after_resume": llm.calls,
        "input_tokens": llm.input_tokens,
        "output_tokens": llm.output_tokens,
        "total_tokens": llm.total_tokens,
        "approved": final["approved"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()

    order = get_order("ORD-4821")
    message = "My 27-inch IPS Monitor arrived with a cracked screen. Please refund $185."

    naive = run_naive_single_node(
        CountingLLM(create_llm(mock=args.mock, model=args.model)), order, message
    )
    separated = run_separated_two_nodes(
        CountingLLM(create_llm(mock=args.mock, model=args.model)), order, message
    )

    mode = "mock" if args.mock else args.model
    print(f"Re-execution trap comparison (mode={mode})")
    for row in (naive, separated):
        print(
            f"  {row['pattern']:<20} | before_resume={row['calls_before_resume']} "
            f"| after_resume={row['calls_after_resume']} "
            f"| tokens={row['total_tokens']} "
            f"(in={row['input_tokens']}, out={row['output_tokens']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

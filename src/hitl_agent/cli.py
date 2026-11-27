"""Cross-process CLI for pausing, inspecting, approving, editing, and rejecting tickets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from hitl_agent.graph import build_support_graph
from hitl_agent.llm import MODEL_ID, create_llm
from hitl_agent.store import read_ledger, read_sent_emails


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def cmd_submit(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    state_dir = Path(args.state_dir)
    _ensure_parent(db_path)

    llm = create_llm(mock=args.mock, model=args.model)
    config = {"configurable": {"thread_id": args.thread}}

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_support_graph(
            checkpointer=checkpointer, llm=llm, state_dir=state_dir
        )
        result = graph.invoke(
            {
                "thread_id": args.thread,
                "order_id": args.order,
                "customer_message": args.message,
                "llm_calls": 0,
            },
            config=config,
        )

    if "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        print(f"STATUS: PAUSED (thread_id={args.thread})")
        print(f"INTERRUPT_ID: {interrupt_obj.id}")
        print(json.dumps(interrupt_obj.value, indent=2))
        return 0

    print(f"STATUS: {result.get('status', 'completed').upper()} (thread_id={args.thread})")
    print(f"APPROVAL: {result.get('approval_status')}")
    print(f"ACTION: {result.get('action')} | REFUND: ${result.get('refund_amount', 0.0):.2f}")
    print(f"LLM_CALLS: {result.get('llm_calls')} | TOKENS: {result.get('token_usage')}")
    print(f"FINAL_EMAIL: {result.get('final_email')}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"No checkpoint database at {db_path}", file=sys.stderr)
        return 1

    llm = create_llm(mock=True)
    config = {"configurable": {"thread_id": args.thread}}

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_support_graph(
            checkpointer=checkpointer, llm=llm, state_dir=Path(args.state_dir)
        )
        snapshot = graph.get_state(config)
        history = list(graph.get_state_history(config))

    if not snapshot.values:
        print(f"No state found for thread_id={args.thread}", file=sys.stderr)
        return 1

    pending = [
        {"id": intr.id, "value": intr.value}
        for task in snapshot.tasks
        for intr in task.interrupts
    ]
    print(f"THREAD: {args.thread}")
    print(f"NEXT_NODES: {snapshot.next}")
    print(f"CHECKPOINTS: {len(history)}")
    print(f"PENDING_INTERRUPTS: {len(pending)}")
    if pending:
        print(json.dumps(pending[0], indent=2))
    else:
        print(f"FINAL_STATUS: {snapshot.values.get('status')}")
        print(f"APPROVAL: {snapshot.values.get('approval_status')}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"No checkpoint database at {db_path}", file=sys.stderr)
        return 1

    llm = create_llm(mock=args.mock, model=args.model)
    config = {"configurable": {"thread_id": args.thread}}

    resume_payload: dict[str, object] = {
        "decision": args.decision,
        "reviewer": args.reviewer,
    }
    if args.decision == "edit":
        if args.amount is not None:
            resume_payload["approved_amount"] = args.amount
        if args.email is not None:
            resume_payload["edited_email"] = args.email
    if args.decision == "reject" and args.reason:
        resume_payload["reason"] = args.reason

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_support_graph(
            checkpointer=checkpointer, llm=llm, state_dir=Path(args.state_dir)
        )
        result = graph.invoke(Command(resume=resume_payload), config=config)

    print(f"STATUS: {result.get('status', 'unknown').upper()} (thread_id={args.thread})")
    print(f"APPROVAL: {result.get('approval_status')} by {result.get('reviewer')}")
    print(f"REFUND: ${result.get('refund_amount', 0.0):.2f} | LEDGER_WRITTEN: {result.get('ledger_entry') is not None}")
    print(f"LLM_CALLS: {result.get('llm_calls')} | TOKENS: {result.get('token_usage')}")
    print(f"FINAL_EMAIL: {result.get('final_email')}")
    return 0


def cmd_ledger(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    print(
        json.dumps(
            {
                "refund_ledger": read_ledger(state_dir),
                "sent_emails": read_sent_emails(state_dir),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hitl-agent",
        description="LangGraph Human-in-the-Loop support refund agent CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_submit = sub.add_parser("submit", help="Submit a new customer support ticket")
    p_submit.add_argument("--thread", required=True)
    p_submit.add_argument("--order", required=True)
    p_submit.add_argument("--message", required=True)
    p_submit.add_argument("--db", default=".hitl_state/checkpoints.db")
    p_submit.add_argument("--state-dir", default=".hitl_state")
    p_submit.add_argument("--model", default=MODEL_ID)
    p_submit.add_argument("--mock", action="store_true")
    p_submit.set_defaults(func=cmd_submit)

    p_inspect = sub.add_parser("inspect", help="Inspect a saved thread in SQLite")
    p_inspect.add_argument("--thread", required=True)
    p_inspect.add_argument("--db", default=".hitl_state/checkpoints.db")
    p_inspect.add_argument("--state-dir", default=".hitl_state")
    p_inspect.set_defaults(func=cmd_inspect)

    p_resume = sub.add_parser("resume", help="Resume a paused thread with a human decision")
    p_resume.add_argument("--thread", required=True)
    p_resume.add_argument("--decision", required=True, choices=["approve", "edit", "reject"])
    p_resume.add_argument("--amount", type=float, default=None)
    p_resume.add_argument("--email", default=None)
    p_resume.add_argument("--reason", default=None)
    p_resume.add_argument("--reviewer", default="ops-lead")
    p_resume.add_argument("--db", default=".hitl_state/checkpoints.db")
    p_resume.add_argument("--state-dir", default=".hitl_state")
    p_resume.add_argument("--model", default=MODEL_ID)
    p_resume.add_argument("--mock", action="store_true")
    p_resume.set_defaults(func=cmd_resume)

    p_ledger = sub.add_parser("ledger", help="Print refund ledger and sent emails")
    p_ledger.add_argument("--state-dir", default=".hitl_state")
    p_ledger.set_defaults(func=cmd_ledger)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

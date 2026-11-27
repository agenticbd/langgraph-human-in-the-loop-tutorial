"""Automated pytest suite verifying Pause, Approve, Edit, Reject, Resume, and traps."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from hitl_agent.graph import build_support_graph
from hitl_agent.llm import MockSupportLLM
from hitl_agent.store import read_ledger, read_sent_emails


def test_low_risk_refund_auto_executes_without_pause(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "low-risk-1"}}

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        res = graph.invoke(
            {
                "thread_id": "low-risk-1",
                "order_id": "ORD-1001",
                "customer_message": "My wireless mouse broke. Please refund $18.",
                "llm_calls": 0,
            },
            config=cfg,
        )

    assert "__interrupt__" not in res
    assert res["status"] == "completed"
    assert res["approval_status"] == "auto_approved"
    assert res["refund_amount"] == 18.0
    assert len(read_ledger(state_dir)) == 1
    assert len(read_sent_emails(state_dir)) == 1


def test_reply_only_bypasses_human_review(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "invoice-1"}}

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        res = graph.invoke(
            {
                "thread_id": "invoice-1",
                "order_id": "ORD-7210",
                "customer_message": "Can you email my PDF invoice?",
                "llm_calls": 0,
            },
            config=cfg,
        )

    assert "__interrupt__" not in res
    assert res["action"] == "reply_only"
    assert res["status"] == "completed"
    assert read_ledger(state_dir) == []
    assert len(read_sent_emails(state_dir)) == 1


def test_high_risk_pause_and_approve_across_sqlite_connections(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "approve-1"}}

    # Connection 1: submit & pause
    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        paused = graph.invoke(
            {
                "thread_id": "approve-1",
                "order_id": "ORD-4821",
                "customer_message": "Monitor arrived with cracked screen. Please refund $185.",
                "llm_calls": 0,
            },
            config=cfg,
        )

    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["order_id"] == "ORD-4821"
    assert payload["proposed_refund"] == 185.0
    assert read_ledger(state_dir) == []

    # Connection 2: inspect and approve
    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        snap = graph.get_state(cfg)
        assert snap.next == ("human_review",)
        assert len(snap.tasks[0].interrupts) == 1

        final = graph.invoke(
            Command(resume={"decision": "approve", "reviewer": "farhana"}),
            config=cfg,
        )

    assert final["status"] == "completed"
    assert final["approval_status"] == "approved"
    assert final["reviewer"] == "farhana"
    assert final["llm_calls"] == 1
    ledger = read_ledger(state_dir)
    assert len(ledger) == 1
    assert ledger[0]["refund_amount"] == 185.0


def test_edit_and_resume_overrides_amount_and_email(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "edit-1"}}

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        paused = graph.invoke(
            {
                "thread_id": "edit-1",
                "order_id": "ORD-5102",
                "customer_message": "Two keys are sticking on my keyboard.",
                "llm_calls": 0,
            },
            config=cfg,
        )
    assert "__interrupt__" in paused

    edited_email = "Hi Nadia, we approved a $60.00 partial refund so you can keep the keyboard."
    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        final = graph.invoke(
            Command(
                resume={
                    "decision": "edit",
                    "approved_amount": 60.0,
                    "edited_email": edited_email,
                    "reviewer": "tanvir",
                }
            ),
            config=cfg,
        )

    assert final["status"] == "completed"
    assert final["approval_status"] == "edited"
    assert final["refund_amount"] == 60.0
    assert final["final_email"] == edited_email
    ledger = read_ledger(state_dir)
    assert len(ledger) == 1
    assert ledger[0]["refund_amount"] == 60.0


def test_reject_and_resume_skips_refund_ledger(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "reject-1"}}

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        paused = graph.invoke(
            {
                "thread_id": "reject-1",
                "order_id": "ORD-6309",
                "customer_message": "Headphones stopped charging after 47 days. Refund please.",
                "llm_calls": 0,
            },
            config=cfg,
        )
    assert "__interrupt__" in paused

    with SqliteSaver.from_conn_string(str(db_path)) as cp:
        graph = build_support_graph(
            checkpointer=cp, llm=MockSupportLLM(), state_dir=state_dir
        )
        final = graph.invoke(
            Command(
                resume={
                    "decision": "reject",
                    "reason": "Delivered 47 days ago, outside our 30-day return window.",
                    "reviewer": "ops-lead",
                }
            ),
            config=cfg,
        )

    assert final["status"] == "rejected"
    assert final["approval_status"] == "rejected"
    assert final["ledger_entry"] is None
    assert read_ledger(state_dir) == []
    assert len(read_sent_emails(state_dir)) == 1
    assert "30-day" in final["final_email"]


def test_in_memory_saver_loses_state_on_new_instance(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = {"configurable": {"thread_id": "mem-1"}}

    g1 = build_support_graph(
        checkpointer=InMemorySaver(), llm=MockSupportLLM(), state_dir=state_dir
    )
    paused = g1.invoke(
        {
            "thread_id": "mem-1",
            "order_id": "ORD-4821",
            "customer_message": "Cracked screen, refund $185.",
            "llm_calls": 0,
        },
        config=cfg,
    )
    assert "__interrupt__" in paused

    # Simulate a second process creating a fresh InMemorySaver
    g2 = build_support_graph(
        checkpointer=InMemorySaver(), llm=MockSupportLLM(), state_dir=state_dir
    )
    snap = g2.get_state(cfg)
    assert snap.values == {}
    assert snap.next == ()


def test_cross_process_cli_pause_inspect_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    state_dir = tmp_path / "cli_state"

    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "hitl_agent.cli",
            "submit",
            "--thread",
            "cli-thread-1",
            "--order",
            "ORD-4821",
            "--message",
            "Monitor arrived cracked, please refund $185.",
            "--db",
            str(db_path),
            "--state-dir",
            str(state_dir),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STATUS: PAUSED" in p1.stdout

    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "hitl_agent.cli",
            "inspect",
            "--thread",
            "cli-thread-1",
            "--db",
            str(db_path),
            "--state-dir",
            str(state_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PENDING_INTERRUPTS: 1" in p2.stdout
    assert "('human_review',)" in p2.stdout

    p3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "hitl_agent.cli",
            "resume",
            "--thread",
            "cli-thread-1",
            "--decision",
            "approve",
            "--reviewer",
            "cli-reviewer",
            "--db",
            str(db_path),
            "--state-dir",
            str(state_dir),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STATUS: COMPLETED" in p3.stdout
    assert "LEDGER_WRITTEN: True" in p3.stdout


def test_reexecution_trap_counts_double_vs_single_call() -> None:
    from experiments.reexecution_trap import (
        CountingLLM,
        run_naive_single_node,
        run_separated_two_nodes,
    )
    from hitl_agent.store import get_order

    order = get_order("ORD-4821")
    msg = "Monitor arrived cracked. Refund $185."

    naive = run_naive_single_node(CountingLLM(MockSupportLLM()), order, msg)
    separated = run_separated_two_nodes(CountingLLM(MockSupportLLM()), order, msg)

    assert naive["calls_before_resume"] == 1
    assert naive["calls_after_resume"] == 2
    assert separated["calls_before_resume"] == 1
    assert separated["calls_after_resume"] == 1

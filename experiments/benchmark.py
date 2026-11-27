"""Benchmark: 5-scenario validation + 5-run latency/token/SQLite overhead measurement."""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from hitl_agent.graph import build_support_graph
from hitl_agent.llm import MODEL_ID, create_llm

SCENARIOS = [
    (
        "ORD-1001",
        "My wireless mouse scroll wheel stopped working after 2 days. Please refund $18.",
        "auto_execute",
    ),
    (
        "ORD-4821",
        "The 27-inch IPS Monitor arrived with a cracked screen. Please refund $185.",
        "pause",
    ),
    (
        "ORD-5102",
        "Two keys on the mechanical keyboard are sticking. Can I get a refund for ORD-5102?",
        "pause",
    ),
    (
        "ORD-6309",
        "My headphones stopped charging 47 days after delivery. Can I still get a full refund?",
        "pause",
    ),
    (
        "ORD-7210",
        "Could you send me a PDF invoice and setup instructions for my USB-C hub?",
        "auto_execute",
    ),
]


def run_scenarios(mock: bool, model: str) -> None:
    llm = create_llm(mock=mock, model=model)
    print(f"=== Part 1: 5-scenario routing & schema validation (mode={'mock' if mock else model}) ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "scenarios.db"
        state_dir = tmp_path / "state"
        with SqliteSaver.from_conn_string(str(db_path)) as cp:
            graph = build_support_graph(checkpointer=cp, llm=llm, state_dir=state_dir)
            for idx, (order_id, message, expected) in enumerate(SCENARIOS, start=1):
                tid = f"scenario-{idx}"
                t0 = time.perf_counter()
                res = graph.invoke(
                    {
                        "thread_id": tid,
                        "order_id": order_id,
                        "customer_message": message,
                        "llm_calls": 0,
                    },
                    config={"configurable": {"thread_id": tid}},
                )
                elapsed = time.perf_counter() - t0
                outcome = "pause" if "__interrupt__" in res else "auto_execute"
                snap = graph.get_state({"configurable": {"thread_id": tid}}).values
                tokens = snap.get("token_usage", {})
                match = "OK" if outcome == expected else f"MISMATCH(expected={expected})"
                print(
                    f"  {order_id} | action={snap.get('action'):<12} | refund=${snap.get('refund_amount', 0):>6.2f} "
                    f"| outcome={outcome:<12} | {match} | {elapsed:.2f} s "
                    f"| tokens={tokens.get('total_tokens', 0)}"
                )


def run_benchmark(mock: bool, model: str, runs: int) -> None:
    llm = create_llm(mock=mock, model=model)
    print(f"\n=== Part 2: {runs}-run Pause -> Inspect -> Approve benchmark (mode={'mock' if mock else model}) ===")

    submit_times: list[float] = []
    inspect_times_ms: list[float] = []
    resume_times_ms: list[float] = []
    db_sizes_kib: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []
    tot_tokens: list[int] = []

    message = "The 27-inch IPS Monitor arrived with a cracked screen. Please refund $185."

    for i in range(1, runs + 1):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / f"run-{i}.db"
            state_dir = tmp_path / "state"
            tid = f"bench-{i}"
            cfg = {"configurable": {"thread_id": tid}}

            # Step 1: Submit & pause (separate SqliteSaver context)
            t0 = time.perf_counter()
            with SqliteSaver.from_conn_string(str(db_path)) as cp:
                graph = build_support_graph(checkpointer=cp, llm=llm, state_dir=state_dir)
                paused = graph.invoke(
                    {
                        "thread_id": tid,
                        "order_id": "ORD-4821",
                        "customer_message": message,
                        "llm_calls": 0,
                    },
                    config=cfg,
                )
            submit_s = time.perf_counter() - t0
            assert "__interrupt__" in paused, f"Expected pause on run {i}"

            # Step 2: Inspect from a fresh SqliteSaver connection
            t1 = time.perf_counter()
            with SqliteSaver.from_conn_string(str(db_path)) as cp:
                graph = build_support_graph(checkpointer=cp, llm=llm, state_dir=state_dir)
                snap = graph.get_state(cfg)
            inspect_ms = (time.perf_counter() - t1) * 1000.0
            assert snap.next == ("human_review",)

            # Step 3: Resume with approve from a fresh SqliteSaver connection
            t2 = time.perf_counter()
            with SqliteSaver.from_conn_string(str(db_path)) as cp:
                graph = build_support_graph(checkpointer=cp, llm=llm, state_dir=state_dir)
                final = graph.invoke(
                    Command(resume={"decision": "approve", "reviewer": "ops-lead"}),
                    config=cfg,
                )
            resume_ms = (time.perf_counter() - t2) * 1000.0
            assert final["status"] == "completed"

            size_kib = db_path.stat().st_size / 1024.0
            usage = final.get("token_usage", {})
            inp = int(usage.get("input_tokens", 0))
            out = int(usage.get("output_tokens", 0))
            tot = int(usage.get("total_tokens", 0))

            submit_times.append(submit_s)
            inspect_times_ms.append(inspect_ms)
            resume_times_ms.append(resume_ms)
            db_sizes_kib.append(size_kib)
            in_tokens.append(inp)
            out_tokens.append(out)
            tot_tokens.append(tot)

            tag = "cold" if i == 1 else "warm"
            print(
                f"  run {i}/{runs} ({tag}) | submit={submit_s:.2f} s "
                f"| inspect={inspect_ms:.1f} ms | resume={resume_ms:.1f} ms "
                f"| db={size_kib:.1f} KiB | tokens={tot} (in={inp}, out={out})"
            )

    def summarize(vals: list[float], unit: str, decimals: int = 2) -> str:
        med = statistics.median(vals)
        return f"median {med:.{decimals}f} {unit} (range {min(vals):.{decimals}f}-{max(vals):.{decimals}f} {unit})"

    print("\nSummary (all runs, n=" + str(runs) + "):")
    print("  submit : " + summarize(submit_times, "s", 2))
    print("  inspect: " + summarize(inspect_times_ms, "ms", 1))
    print("  resume : " + summarize(resume_times_ms, "ms", 1))
    print("  db_size: " + summarize(db_sizes_kib, "KiB", 1))
    print(
        f"  tokens : median {statistics.median(tot_tokens):.0f} "
        f"(range {min(tot_tokens)}-{max(tot_tokens)}; "
        f"in {min(in_tokens)}-{max(in_tokens)}, out {min(out_tokens)}-{max(out_tokens)})"
    )
    if len(submit_times) > 1:
        warm = submit_times[1:]
        print(
            f"  warm submit (n={len(warm)}): " + summarize(warm, "s", 2)
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    run_scenarios(args.mock, args.model)
    run_benchmark(args.mock, args.model, args.runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

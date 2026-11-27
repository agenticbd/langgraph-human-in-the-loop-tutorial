# LangGraph Human-in-the-Loop Support Refund Agent

A minimal Python project demonstrating **Pause**, **Approve**, **Edit**, **Reject**, and **Resume** in LangGraph (`interrupt()`, `Command(resume=...)`, and `SqliteSaver`) using **Gemini 3.5 Flash Lite** (`gemini-3.5-flash-lite`).

## Quick start

```bash
uv sync
uv run pytest -v
```

## Run the cross-process CLI

Set `GOOGLE_API_KEY` in your environment (or pass `--mock` to run offline):

```bash
# 1. Submit a high-risk refund ticket (pauses and exits)
uv run hitl-agent submit \
  --thread ticket-4821 \
  --order ORD-4821 \
  --message "My 27-inch IPS Monitor arrived with a cracked screen. Please refund $185."

# 2. Inspect pending interrupts in a separate process
uv run hitl-agent inspect --thread ticket-4821

# 3. Resume with approve, edit, or reject
uv run hitl-agent resume --thread ticket-4821 --decision approve --reviewer ops-lead
```

## Reproduce all results

```bash
# Offline deterministic verification (used by clean_rerun.sh)
bash ./reproduce.sh

# Include live Gemini 3.5 Flash Lite experiments (requires GOOGLE_API_KEY)
GOOGLE_API_KEY=... bash ./reproduce.sh --live
```

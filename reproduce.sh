#!/usr/bin/env bash
set -euo pipefail

LIVE=0
if [[ "${1:-}" == "--live" ]]; then
  LIVE=1
fi

uv sync --quiet

echo "=== 1. Automated test suite ==="
uv run pytest -v

echo ""
echo "=== 2. Re-execution trap experiment (mock) ==="
uv run python experiments/reexecution_trap.py --mock

echo ""
echo "=== 3. Cross-process CLI Pause -> Inspect -> Approve / Edit / Reject (mock) ==="
DEMO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hitl-demo.XXXXXX")"
trap 'rm -rf "$DEMO_DIR"' EXIT
DB="$DEMO_DIR/checkpoints.db"

uv run hitl-agent submit --thread demo-approve --order ORD-4821 \
  --message "My 27-inch IPS Monitor arrived with a cracked screen. Please refund \$185." \
  --db "$DB" --state-dir "$DEMO_DIR" --mock
uv run hitl-agent inspect --thread demo-approve --db "$DB" --state-dir "$DEMO_DIR"
uv run hitl-agent resume --thread demo-approve --decision approve --reviewer ops-lead \
  --db "$DB" --state-dir "$DEMO_DIR" --mock

uv run hitl-agent submit --thread demo-edit --order ORD-5102 \
  --message "Two keys on my mechanical keyboard are sticking. Please refund." \
  --db "$DB" --state-dir "$DEMO_DIR" --mock
uv run hitl-agent resume --thread demo-edit --decision edit --amount 60.00 \
  --email "Hi Nadia, we approved a \$60.00 partial refund so you can keep the keyboard." \
  --reviewer ops-lead --db "$DB" --state-dir "$DEMO_DIR" --mock

uv run hitl-agent submit --thread demo-reject --order ORD-6309 \
  --message "My headphones stopped charging 47 days after delivery. Refund please." \
  --db "$DB" --state-dir "$DEMO_DIR" --mock
uv run hitl-agent resume --thread demo-reject --decision reject \
  --reason "Delivered 47 days ago, outside our 30-day return window." \
  --reviewer ops-lead --db "$DB" --state-dir "$DEMO_DIR" --mock

uv run hitl-agent ledger --state-dir "$DEMO_DIR"

if [[ $LIVE -eq 1 ]]; then
  echo ""
  echo "=== 4. Live Gemini 3.5 Flash Lite experiments ==="
  uv run python experiments/reexecution_trap.py
  uv run python experiments/benchmark.py --runs 5
fi

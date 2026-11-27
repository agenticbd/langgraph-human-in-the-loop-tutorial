"""Local JSON order catalog, refund ledger, and sent-email log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ORDERS_PATH = Path(__file__).resolve().parents[2] / "data" / "orders.json"


def load_orders(orders_path: Path = DEFAULT_ORDERS_PATH) -> dict[str, dict[str, Any]]:
    raw = json.loads(orders_path.read_text(encoding="utf-8"))
    return {item["order_id"]: item for item in raw}


def get_order(order_id: str, orders_path: Path = DEFAULT_ORDERS_PATH) -> dict[str, Any]:
    orders = load_orders(orders_path)
    if order_id not in orders:
        raise KeyError(f"Unknown order_id: {order_id}")
    return orders[order_id]


def _append_json_list(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    if path.exists():
        items = json.loads(path.read_text(encoding="utf-8"))
    items.append(record)
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def record_refund(
    state_dir: Path,
    *,
    thread_id: str,
    order_id: str,
    customer_email: str,
    amount: float,
    approval_status: str,
    reviewer: str,
) -> dict[str, Any]:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": thread_id,
        "order_id": order_id,
        "customer_email": customer_email,
        "refund_amount": round(float(amount), 2),
        "approval_status": approval_status,
        "reviewer": reviewer,
    }
    _append_json_list(state_dir / "ledger.json", entry)
    return entry


def log_sent_email(
    state_dir: Path,
    *,
    thread_id: str,
    order_id: str,
    to_email: str,
    body: str,
    status: str,
) -> dict[str, Any]:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": thread_id,
        "order_id": order_id,
        "to_email": to_email,
        "status": status,
        "body": body,
    }
    _append_json_list(state_dir / "sent_emails.json", entry)
    return entry


def read_ledger(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "ledger.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def read_sent_emails(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "sent_emails.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))

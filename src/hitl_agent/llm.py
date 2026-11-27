"""LLM wrappers for Gemini 3.5 Flash Lite and deterministic offline tests."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from hitl_agent.models import RejectionDraft, TriageDecision

MODEL_ID = "gemini-3.5-flash-lite"

TRIAGE_SYSTEM_PROMPT = (
    "You are a customer support triage assistant for an electronics store. "
    "Evaluate the order record and customer message carefully.\n"
    "Policy rules:\n"
    "- Standard return/refund window is 30 days from delivery.\n"
    "- If the customer is only asking for an invoice, tracking, or setup help, "
    "choose action='reply_only' and refund_amount=0.0.\n"
    "- If the item is damaged/defective within the return window, choose "
    "action='issue_refund' and set refund_amount to the order amount (never exceed order amount).\n"
    "- If the request is outside the return window or asks for a policy exception, "
    "choose action='escalate' and set refund_amount to the requested or order amount "
    "so a human reviewer can decide.\n"
    "Keep the draft_email concise (3-4 sentences), polite, and specific to the order."
)

REJECTION_SYSTEM_PROMPT = (
    "You are a customer support assistant. A human reviewer rejected a refund request. "
    "Write a concise (3-4 sentences), empathetic email explaining the reviewer's reason "
    "without promising a refund."
)


@dataclass
class LLMResult:
    parsed: Any
    input_tokens: int
    output_tokens: int
    total_tokens: int


class SupportLLM(Protocol):
    def triage(self, order: dict[str, Any], customer_message: str) -> LLMResult: ...
    def draft_rejection(
        self, order: dict[str, Any], customer_message: str, rejection_reason: str
    ) -> LLMResult: ...


def _extract_usage(raw_message: Any) -> tuple[int, int, int]:
    meta = getattr(raw_message, "usage_metadata", None) or {}
    inp = int(meta.get("input_tokens", 0))
    out = int(meta.get("output_tokens", 0))
    tot = int(meta.get("total_tokens", inp + out))
    return inp, out, tot


def _load_api_key_if_missing() -> None:
    if os.environ.get("GOOGLE_API_KEY"):
        return
    # Search cwd and parent directories for a local .env file during development.
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidate = parent / ".env"
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            if os.environ.get("GOOGLE_API_KEY"):
                return


class GeminiSupportLLM:
    """Live Gemini 3.5 Flash Lite client using langchain-google-genai."""

    def __init__(self, model: str = MODEL_ID) -> None:
        _load_api_key_if_missing()
        if not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Export GOOGLE_API_KEY or pass --mock."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model = model
        self._client = ChatGoogleGenerativeAI(model=model)
        self._triage_chain = self._client.with_structured_output(
            TriageDecision, include_raw=True
        )
        self._rejection_chain = self._client.with_structured_output(
            RejectionDraft, include_raw=True
        )

    def triage(self, order: dict[str, Any], customer_message: str) -> LLMResult:
        user_prompt = (
            f"Order record:\n"
            f"- order_id: {order['order_id']}\n"
            f"- customer_name: {order['customer_name']}\n"
            f"- item: {order['item']}\n"
            f"- amount_usd: {order['amount']:.2f}\n"
            f"- days_since_delivery: {order['days_since_delivery']}\n"
            f"- return_window_days: {order['return_window_days']}\n\n"
            f"Customer message:\n{customer_message}"
        )
        response = self._triage_chain.invoke(
            [("system", TRIAGE_SYSTEM_PROMPT), ("human", user_prompt)]
        )
        if response.get("parsing_error"):
            raise ValueError(f"Structured output parsing failed: {response['parsing_error']}")
        inp, out, tot = _extract_usage(response.get("raw"))
        return LLMResult(
            parsed=response["parsed"],
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
        )

    def draft_rejection(
        self, order: dict[str, Any], customer_message: str, rejection_reason: str
    ) -> LLMResult:
        user_prompt = (
            f"Customer: {order['customer_name']}\n"
            f"Order: {order['order_id']} ({order['item']}, ${order['amount']:.2f})\n"
            f"Customer message: {customer_message}\n"
            f"Reviewer rejection reason: {rejection_reason}"
        )
        response = self._rejection_chain.invoke(
            [("system", REJECTION_SYSTEM_PROMPT), ("human", user_prompt)]
        )
        if response.get("parsing_error"):
            raise ValueError(f"Structured output parsing failed: {response['parsing_error']}")
        inp, out, tot = _extract_usage(response.get("raw"))
        return LLMResult(
            parsed=response["parsed"],
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
        )


class MockSupportLLM:
    """Deterministic offline LLM used by pytest and clean_rerun.sh."""

    def triage(self, order: dict[str, Any], customer_message: str) -> LLMResult:
        lower = customer_message.lower()
        name = order["customer_name"]
        oid = order["order_id"]
        item = order["item"]
        amount = float(order["amount"])
        days = int(order["days_since_delivery"])
        window = int(order["return_window_days"])

        if "invoice" in lower or "receipt" in lower or "setup" in lower:
            decision = TriageDecision(
                action="reply_only",
                refund_amount=0.0,
                reason=f"Customer requested documentation/help for {oid}; no refund needed.",
                draft_email=(
                    f"Hi {name}, thanks for reaching out about order {oid} ({item}). "
                    f"We have attached your PDF invoice and setup guide to this message."
                ),
            )
        elif days > window:
            decision = TriageDecision(
                action="escalate",
                refund_amount=amount,
                reason=(
                    f"Order {oid} (${amount:.2f}) was delivered {days} days ago, "
                    f"exceeding the {window}-day return window."
                ),
                draft_email=(
                    f"Hi {name}, we received your refund request for order {oid} ({item}). "
                    f"Because it was delivered {days} days ago, a support lead is reviewing it."
                ),
            )
        else:
            decision = TriageDecision(
                action="issue_refund",
                refund_amount=amount,
                reason=(
                    f"Order {oid} (${amount:.2f}) reported defective within the "
                    f"{window}-day window ({days} days since delivery)."
                ),
                draft_email=(
                    f"Hi {name}, sorry your {item} from order {oid} arrived with an issue. "
                    f"We have issued a refund of ${amount:.2f} back to your original payment method."
                ),
            )
        return LLMResult(parsed=decision, input_tokens=180, output_tokens=72, total_tokens=252)

    def draft_rejection(
        self, order: dict[str, Any], customer_message: str, rejection_reason: str
    ) -> LLMResult:
        draft = RejectionDraft(
            final_email=(
                f"Hi {order['customer_name']}, thank you for contacting us about order "
                f"{order['order_id']} ({order['item']}). After review, we cannot approve "
                f"a refund because: {rejection_reason}. Please reply if we can help with "
                f"troubleshooting or a replacement discount."
            )
        )
        return LLMResult(parsed=draft, input_tokens=120, output_tokens=48, total_tokens=168)


def create_llm(*, mock: bool = False, model: str = MODEL_ID) -> SupportLLM:
    if mock:
        return MockSupportLLM()
    return GeminiSupportLLM(model=model)

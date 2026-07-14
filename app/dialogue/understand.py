"""Per-turn intent + slot extraction via Claude."""
import json
import time
from dataclasses import replace
from typing import Any

from anthropic import AsyncAnthropic
from loguru import logger

from app.config import get_settings
from app.dialogue.state import ConversationState, add_turn

MODEL = "claude-sonnet-5"
CLAUDE_TIMEOUT_SECS = 10.0

# Placeholder intent/slot schema for the customer-support domain. Confirm the
# real supported intents and their required slots against the orchestrator
# (customer-support-agent) before treating this as final -- see the
# "Orchestrator handoff contract" note in CLAUDE.md.
REQUIRED_SLOTS_BY_INTENT: dict[str, list[str]] = {
    "order_status": ["order_id"],
    "billing_issue": ["account_id", "issue_description"],
    "cancel_subscription": ["account_id", "reason"],
    "general_support": ["issue_description"],
}
UNKNOWN_INTENT = "unknown"

_EXTRACT_TOOL = {
    "name": "record_understanding",
    "description": (
        "Record the caller's support intent and any slot values extracted so "
        "far from the whole conversation transcript."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": [*REQUIRED_SLOTS_BY_INTENT.keys(), UNKNOWN_INTENT],
                "description": (
                    f"The caller's intent, or '{UNKNOWN_INTENT}' if it isn't "
                    "clear yet."
                ),
            },
            "slots": {
                "type": "object",
                "description": (
                    "Slot values the caller has actually stated so far, keyed "
                    "by slot name. Only include slots relevant to the chosen "
                    "intent."
                ),
                "additionalProperties": {"type": "string"},
            },
            "confidence": {
                "type": "number",
                "description": "Confidence in the extracted intent, from 0 to 1.",
            },
        },
        "required": ["intent", "slots", "confidence"],
    },
}

_SYSTEM_PROMPT = (
    "You are the understanding module of a phone customer-support voice "
    "agent. You are given the transcript of a call so far. Extract the "
    "caller's intent and any slot values they have mentioned, then call the "
    "record_understanding tool with your result. Only fill in a slot if the "
    "caller has actually stated it -- never guess or invent values."
)


def _build_transcript_text(turns: list[dict]) -> str:
    return "\n".join(f"{turn['role']}: {turn['text']}" for turn in turns)


async def _call_claude(state: ConversationState) -> dict[str, Any]:
    """Call Claude once with the running transcript and return its structured result."""
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key, timeout=CLAUDE_TIMEOUT_SECS)

    extra_context = ""
    if state.orchestrator_requested_slots:
        extra_context = (
            "\n\nThe support system asked for more information on these fields: "
            f"{', '.join(state.orchestrator_requested_slots)}. Extract them into "
            "slots if the caller has provided them."
        )

    message = await client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        tools=[_EXTRACT_TOOL],
        tool_choice={"type": "tool", "name": "record_understanding"},
        messages=[
            {
                "role": "user",
                "content": (
                    "Transcript so far:\n"
                    f"{_build_transcript_text(state.turns)}\n\n"
                    f"Previously known slots: {json.dumps(state.slots)}"
                    f"{extra_context}"
                ),
            }
        ],
    )

    tool_use = next(block for block in message.content if block.type == "tool_use")
    return tool_use.input


def merge_extraction(state: ConversationState, extraction: dict[str, Any]) -> ConversationState:
    """Merge one turn's Claude extraction into the conversation state.

    Pure function (no I/O) so it can be unit tested without mocking the
    Anthropic client -- `understand_turn` is the thin async wrapper that
    fetches `extraction` from Claude and appends the turn.
    """
    raw_intent = extraction.get("intent")
    new_intent = None if raw_intent in (None, UNKNOWN_INTENT) else raw_intent
    # A turn where Claude is unsure this time shouldn't erase an intent we
    # already locked in from an earlier, clearer turn.
    effective_intent = new_intent if new_intent is not None else state.intent

    merged_slots = {
        **state.slots,
        **{k: v for k, v in extraction.get("slots", {}).items() if v not in (None, "")},
    }

    # Required-by-intent slots, plus anything the orchestrator separately
    # asked for that isn't already in that list (carried forward until
    # filled -- see ConversationState.orchestrator_requested_slots).
    required = list(REQUIRED_SLOTS_BY_INTENT.get(effective_intent, []))
    for slot in state.orchestrator_requested_slots:
        if slot not in required:
            required.append(slot)
    missing = [slot for slot in required if not merged_slots.get(slot)]

    return replace(
        state,
        intent=effective_intent,
        slots=merged_slots,
        missing_slots=missing,
        confidence=float(extraction.get("confidence", 0.0)),
    )


async def understand_turn(transcript_text: str, state: ConversationState) -> ConversationState:
    """Append the caller's latest turn, call Claude once, and merge the result."""
    state = add_turn(state, role="caller", text=transcript_text)

    started_at = time.monotonic()
    extraction = await _call_claude(state)
    elapsed_ms = (time.monotonic() - started_at) * 1000
    logger.info(f"call_id={state.call_id} event=stage_latency stage=understand ms={elapsed_ms:.0f}")

    return merge_extraction(state, extraction)

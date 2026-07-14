"""Decides whether to ask a follow-up question or route to the orchestrator."""
import time
from dataclasses import replace

from loguru import logger

from app.dialogue.state import ConversationState
from app.mcp_client import resolve_issue

ASK_FOLLOWUP = "ask_followup"
ROUTE_TO_ORCHESTRATOR = "route_to_orchestrator"

# Placeholder phrase list for detecting an explicit request for a human.
# Deterministic substring match, not an LLM call -- this trigger needs to be
# fast and unambiguous (also checked on every turn before understand_turn
# runs, so a caller doesn't have to wait on a Claude round trip to escalate).
ESCALATION_PHRASES = (
    "talk to a person",
    "speak to a person",
    "talk to a human",
    "speak to a human",
    "human agent",
    "real person",
    "speak to someone",
    "talk to someone",
)


def wants_human_escalation(text: str) -> bool:
    """Deterministic check for an explicit request to talk to a human."""
    lowered = text.lower()
    return any(phrase in lowered for phrase in ESCALATION_PHRASES)


def apply_policy(state: ConversationState) -> ConversationState:
    """Set ready_to_route: true once we have an intent, no missing slots,
    haven't already gotten a resolved result from the orchestrator, and
    haven't been escalated to a human."""
    ready = (
        state.intent is not None
        and not state.missing_slots
        and not state.resolved
        and not state.escalated
    )
    if ready == state.ready_to_route:
        return state
    return replace(state, ready_to_route=ready)


async def route_if_ready(state: ConversationState) -> ConversationState:
    """If ready_to_route, call resolve_issue and fold the result back into state.

    - If the orchestrator reports missing fields, they're merged into
      missing_slots (via orchestrator_requested_slots) and ready_to_route
      flips back to False, so the dialogue manager asks the caller for them.
      The call naturally re-routes once understand_turn fills those slots
      and apply_policy sees missing_slots empty again.
    - Otherwise the result is stored on state and `resolved` is set so we
      don't call the orchestrator again on subsequent turns.
    """
    if not state.ready_to_route:
        return state

    logger.info(
        f"call_id={state.call_id} event=mcp_call_started intent={state.intent} slots={state.slots}"
    )
    started_at = time.monotonic()
    result = await resolve_issue(
        call_id=state.call_id,
        intent=state.intent,
        slots=state.slots,
        transcript=[turn["text"] for turn in state.turns],
    )
    elapsed_ms = (time.monotonic() - started_at) * 1000

    missing_fields = [field for field in result.get("missing_fields", []) if field]
    if missing_fields:
        logger.info(
            f"call_id={state.call_id} event=mcp_call_completed resolved=False "
            f"missing_fields={missing_fields}"
        )
        logger.info(
            f"call_id={state.call_id} event=stage_latency stage=mcp_call ms={elapsed_ms:.0f}"
        )
        combined_missing = list(state.missing_slots)
        for field in missing_fields:
            if field not in combined_missing:
                combined_missing.append(field)
        return replace(
            state,
            orchestrator_requested_slots=missing_fields,
            missing_slots=combined_missing,
            ready_to_route=False,
            orchestrator_result=result,
        )

    logger.info(f"call_id={state.call_id} event=mcp_call_completed resolved=True result={result}")
    logger.info(f"call_id={state.call_id} event=stage_latency stage=mcp_call ms={elapsed_ms:.0f}")
    return replace(
        state,
        ready_to_route=False,
        orchestrator_requested_slots=[],
        resolved=True,
        orchestrator_result=result,
    )


async def next_action(state: ConversationState) -> str:
    """Decide the next action for this turn based on ready_to_route."""
    state = apply_policy(state)
    return ROUTE_TO_ORCHESTRATOR if state.ready_to_route else ASK_FOLLOWUP


def build_followup_question(state: ConversationState) -> str:
    """Compose what to say back to the caller when we're not ready to route.

    Deterministic templating, not an LLM call -- this is a fixed handful of
    known shapes (intent unclear vs. specific fields missing), so a Claude
    round trip would only add latency and cost for no real benefit.
    """
    if state.intent is None:
        return "Sorry, could you tell me a bit more about what you need help with?"

    if state.missing_slots:
        return f"Could you tell me {_humanize_slots(state.missing_slots)}?"

    # Known intent, nothing missing, but not ready_to_route/resolved -- not
    # expected in normal flow (apply_policy would set ready_to_route True),
    # but keep a safe fallback rather than speaking nothing.
    return "Let me look into that for you."


def _humanize_slots(slots: list[str]) -> str:
    readable = [slot.replace("_", " ") for slot in slots]
    if len(readable) == 1:
        return f"your {readable[0]}"
    return "your " + ", ".join(readable[:-1]) + f", and {readable[-1]}"

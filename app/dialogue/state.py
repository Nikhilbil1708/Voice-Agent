"""Conversation state contract shared across dialogue modules."""
from dataclasses import dataclass, field, replace


@dataclass
class ConversationState:
    call_id: str
    turns: list[dict] = field(default_factory=list)
    intent: str | None = None
    slots: dict[str, object] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    confidence: float = 0.0
    ready_to_route: bool = False
    # Slot names the orchestrator asked for beyond the static
    # REQUIRED_SLOTS_BY_INTENT schema (see understand.py), carried forward so
    # they keep showing up in missing_slots until filled.
    orchestrator_requested_slots: list[str] = field(default_factory=list)
    # True once the orchestrator has returned a result with no missing
    # fields -- prevents apply_policy from re-triggering resolve_issue every
    # subsequent turn.
    resolved: bool = False
    # Last resolve_issue() result (reply_text/action/resolved/...), for
    # later phases (e.g. TTS) to consume.
    orchestrator_result: dict | None = None
    # True once a human-escalation trigger (DTMF 0 or an escalation phrase)
    # has fired -- stops apply_policy from routing to the orchestrator and
    # stops the dialogue manager from asking further follow-up questions.
    escalated: bool = False


def add_turn(state: ConversationState, role: str, text: str) -> ConversationState:
    """Return a new state with a transcript turn appended."""
    return replace(state, turns=[*state.turns, {"role": role, "text": text}])

"""Fixture transcripts + simulated Claude extractions for dialogue manager tests.

Each *_EXTRACTION dict is the shape merge_extraction() expects back from
Claude's record_understanding tool call (see app/dialogue/understand.py).
"""
from app.dialogue.state import ConversationState

# Turn 1: caller states a problem exists but gives no identifying detail yet.
FIRST_TURN_TRANSCRIPT = "Hi, I'm calling about a problem with my account."
FIRST_TURN_EXTRACTION = {"intent": "unknown", "slots": {}, "confidence": 0.2}

# Turn 2: caller names the issue type and gives one of two required slots.
ONE_SLOT_TRANSCRIPT = "It's a billing issue, my account id is ACC-123."
ONE_SLOT_EXTRACTION = {
    "intent": "billing_issue",
    "slots": {"account_id": "ACC-123"},
    "confidence": 0.75,
}

# Turn 3: caller supplies the remaining required slot for billing_issue.
ALL_SLOTS_TRANSCRIPT = "I was charged twice for my last order, that's the issue."
ALL_SLOTS_EXTRACTION = {
    "intent": "billing_issue",
    "slots": {"account_id": "ACC-123", "issue_description": "charged twice for last order"},
    "confidence": 0.95,
}


def fresh_state(call_id: str = "CA_test") -> ConversationState:
    return ConversationState(call_id=call_id)

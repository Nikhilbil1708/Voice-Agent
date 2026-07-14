"""Unit tests for app/dialogue/policy.py."""
import io
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from app.dialogue.policy import (
    ASK_FOLLOWUP,
    ROUTE_TO_ORCHESTRATOR,
    apply_policy,
    build_followup_question,
    next_action,
    route_if_ready,
    wants_human_escalation,
)
from app.dialogue.state import ConversationState


def test_ready_to_route_false_when_slots_missing():
    state = ConversationState(
        call_id="CA1", intent="billing_issue", missing_slots=["issue_description"]
    )

    result = apply_policy(state)

    assert result.ready_to_route is False


def test_ready_to_route_false_when_no_intent_yet():
    state = ConversationState(call_id="CA1", intent=None, missing_slots=[])

    result = apply_policy(state)

    assert result.ready_to_route is False


def test_ready_to_route_true_when_intent_and_no_missing_slots():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=[])

    result = apply_policy(state)

    assert result.ready_to_route is True


@pytest.mark.asyncio
async def test_next_action_asks_followup_when_slots_missing():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=["account_id"])

    action = await next_action(state)

    assert action == ASK_FOLLOWUP


@pytest.mark.asyncio
async def test_next_action_routes_when_ready():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=[])

    action = await next_action(state)

    assert action == ROUTE_TO_ORCHESTRATOR


def test_ready_to_route_false_once_already_resolved():
    state = ConversationState(
        call_id="CA1", intent="billing_issue", missing_slots=[], resolved=True
    )

    result = apply_policy(state)

    assert result.ready_to_route is False


@pytest.mark.asyncio
async def test_route_if_ready_does_nothing_when_not_ready():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=["account_id"])

    with patch("app.dialogue.policy.resolve_issue", new=AsyncMock()) as mock_resolve:
        result = await route_if_ready(state)

    mock_resolve.assert_not_awaited()
    assert result is state


@pytest.mark.asyncio
async def test_route_if_ready_resolved_result_marks_resolved():
    state = ConversationState(
        call_id="CA1",
        intent="billing_issue",
        slots={"account_id": "ACC-123", "issue_description": "charged twice"},
        missing_slots=[],
        ready_to_route=True,
    )
    orchestrator_result = {"resolved": True, "reply_text": "Refund issued.", "action": "refund"}

    with patch(
        "app.dialogue.policy.resolve_issue", new=AsyncMock(return_value=orchestrator_result)
    ) as mock_resolve:
        result = await route_if_ready(state)

    mock_resolve.assert_awaited_once_with(
        call_id="CA1",
        intent="billing_issue",
        slots={"account_id": "ACC-123", "issue_description": "charged twice"},
        transcript=[],
    )
    assert result.resolved is True
    assert result.ready_to_route is False
    assert result.orchestrator_result == orchestrator_result


@pytest.mark.asyncio
async def test_route_if_ready_missing_fields_reopens_missing_slots():
    state = ConversationState(
        call_id="CA1",
        intent="billing_issue",
        slots={"account_id": "ACC-123", "issue_description": "charged twice"},
        missing_slots=[],
        ready_to_route=True,
    )
    orchestrator_result = {"resolved": False, "missing_fields": ["preferred_resolution"]}

    with patch(
        "app.dialogue.policy.resolve_issue", new=AsyncMock(return_value=orchestrator_result)
    ):
        result = await route_if_ready(state)

    assert result.ready_to_route is False
    assert result.resolved is False
    assert result.missing_slots == ["preferred_resolution"]
    assert result.orchestrator_requested_slots == ["preferred_resolution"]


@pytest.mark.asyncio
async def test_route_if_ready_logs_mcp_call_stage_latency():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=[], ready_to_route=True)
    orchestrator_result = {"resolved": True, "reply_text": "done", "action": "info"}

    log_buffer = io.StringIO()
    sink_id = logger.add(log_buffer, format="{message}")
    try:
        with patch(
            "app.dialogue.policy.resolve_issue", new=AsyncMock(return_value=orchestrator_result)
        ):
            await route_if_ready(state)
    finally:
        logger.remove(sink_id)

    lines = [
        line
        for line in log_buffer.getvalue().splitlines()
        if "event=stage_latency" in line and "stage=mcp_call" in line
    ]
    assert len(lines) == 1
    assert "call_id=CA1" in lines[0]
    assert "ms=" in lines[0]


# ── build_followup_question ─────────────────────────────────────────────────

def test_followup_question_when_intent_unclear():
    state = ConversationState(call_id="CA1", intent=None)

    question = build_followup_question(state)

    assert "what you need help with" in question


def test_followup_question_names_single_missing_slot():
    state = ConversationState(
        call_id="CA1", intent="order_status", missing_slots=["order_id"]
    )

    question = build_followup_question(state)

    assert "your order id" in question


def test_followup_question_names_multiple_missing_slots():
    state = ConversationState(
        call_id="CA1",
        intent="billing_issue",
        missing_slots=["account_id", "issue_description"],
    )

    question = build_followup_question(state)

    assert "your account id, and issue description" in question


def test_followup_question_fallback_when_nothing_missing():
    state = ConversationState(call_id="CA1", intent="billing_issue", missing_slots=[])

    question = build_followup_question(state)

    assert question


# ── wants_human_escalation ───────────────────────────────────────────────────

@pytest.mark.parametrize(
    "text",
    [
        "I want to talk to a person",
        "Can I speak to a human please",
        "let me talk to a human agent",
        "TALK TO A PERSON",
        "I need a real person to help me",
    ],
)
def test_wants_human_escalation_detects_phrases(text):
    assert wants_human_escalation(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "I have a billing issue",
        "my account id is ACC-123",
        "what is your refund policy",
    ],
)
def test_wants_human_escalation_no_false_positive(text):
    assert wants_human_escalation(text) is False


# ── escalated gates apply_policy ─────────────────────────────────────────────

def test_ready_to_route_false_once_escalated():
    state = ConversationState(
        call_id="CA1", intent="billing_issue", missing_slots=[], escalated=True
    )

    result = apply_policy(state)

    assert result.ready_to_route is False

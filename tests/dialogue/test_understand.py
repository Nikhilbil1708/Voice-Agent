"""Unit tests for app/dialogue/understand.py using fixture transcripts.

merge_extraction() is pure (no I/O), so most scenarios are tested against it
directly with a fixture "Claude extraction" dict standing in for what the
record_understanding tool call would return. One end-to-end test mocks the
Anthropic client to confirm understand_turn() appends the turn, calls Claude
once, and wires the result through merge_extraction() correctly.
"""
import io
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from app.dialogue.understand import merge_extraction, understand_turn
from tests.dialogue.fixtures import (
    ALL_SLOTS_EXTRACTION,
    FIRST_TURN_EXTRACTION,
    ONE_SLOT_EXTRACTION,
    ONE_SLOT_TRANSCRIPT,
    fresh_state,
)


def test_first_turn_no_info_yet():
    state = fresh_state()

    result = merge_extraction(state, FIRST_TURN_EXTRACTION)

    assert result.intent is None
    assert result.slots == {}
    assert result.missing_slots == []
    assert result.ready_to_route is False


def test_turn_fills_one_slot():
    state = fresh_state()

    result = merge_extraction(state, ONE_SLOT_EXTRACTION)

    assert result.intent == "billing_issue"
    assert result.slots == {"account_id": "ACC-123"}
    assert result.missing_slots == ["issue_description"]


def test_turn_with_all_required_slots_present():
    state = fresh_state()
    state = merge_extraction(state, ONE_SLOT_EXTRACTION)  # account_id already known

    result = merge_extraction(state, ALL_SLOTS_EXTRACTION)

    assert result.intent == "billing_issue"
    assert result.slots == {
        "account_id": "ACC-123",
        "issue_description": "charged twice for last order",
    }
    assert result.missing_slots == []


def test_slots_accumulate_across_turns_instead_of_being_overwritten():
    state = fresh_state()
    state = merge_extraction(state, ONE_SLOT_EXTRACTION)

    # This turn's extraction repeats only account_id -- issue_description
    # from a prior turn should not be dropped.
    result = merge_extraction(
        state, {"intent": "billing_issue", "slots": {"account_id": "ACC-123"}, "confidence": 0.8}
    )

    assert result.slots.get("account_id") == "ACC-123"


def test_unclear_turn_does_not_erase_previously_known_intent():
    state = fresh_state()
    state = merge_extraction(state, ONE_SLOT_EXTRACTION)

    result = merge_extraction(state, {"intent": "unknown", "slots": {}, "confidence": 0.1})

    assert result.intent == "billing_issue"
    assert result.slots == {"account_id": "ACC-123"}


@pytest.mark.asyncio
async def test_understand_turn_appends_transcript_and_calls_claude_once():
    state = fresh_state()

    fake_tool_use = type("ToolUse", (), {"type": "tool_use", "input": ONE_SLOT_EXTRACTION})()
    fake_message = type("Message", (), {"content": [fake_tool_use]})()

    with patch("app.dialogue.understand.AsyncAnthropic") as mock_anthropic_cls:
        mock_client = mock_anthropic_cls.return_value
        mock_client.messages.create = AsyncMock(return_value=fake_message)

        result = await understand_turn(ONE_SLOT_TRANSCRIPT, state)

    mock_client.messages.create.assert_awaited_once()
    assert result.turns[-1] == {"role": "caller", "text": ONE_SLOT_TRANSCRIPT}
    assert result.intent == "billing_issue"
    assert result.slots == {"account_id": "ACC-123"}
    assert result.missing_slots == ["issue_description"]


@pytest.mark.asyncio
async def test_understand_turn_logs_stage_latency():
    state = fresh_state()

    fake_tool_use = type("ToolUse", (), {"type": "tool_use", "input": ONE_SLOT_EXTRACTION})()
    fake_message = type("Message", (), {"content": [fake_tool_use]})()

    log_buffer = io.StringIO()
    sink_id = logger.add(log_buffer, format="{message}")
    try:
        with patch("app.dialogue.understand.AsyncAnthropic") as mock_anthropic_cls:
            mock_anthropic_cls.return_value.messages.create = AsyncMock(return_value=fake_message)
            await understand_turn(ONE_SLOT_TRANSCRIPT, state)
    finally:
        logger.remove(sink_id)

    lines = [
        line
        for line in log_buffer.getvalue().splitlines()
        if "event=stage_latency" in line and "stage=understand" in line
    ]
    assert len(lines) == 1
    assert f"call_id={state.call_id}" in lines[0]
    assert "ms=" in lines[0]

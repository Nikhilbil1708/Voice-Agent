"""Unit tests for app/mcp_client.py using a fake MCP session (no real network).

These exercise resolve_issue()'s session-reuse, result-parsing, and
reconnect-on-drop logic against a stand-in ClientSession, since there's no
real streamable-http orchestrator server to test against yet (see the note
at the top of app/mcp_client.py).
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import app.mcp_client as mcp_client


@pytest.fixture(autouse=True)
def reset_module_state():
    mcp_client._session = None
    mcp_client._exit_stack = None
    yield
    mcp_client._session = None
    mcp_client._exit_stack = None


def _fake_result(structured=None, content_text=None, is_error=False):
    content = []
    if content_text is not None:
        content = [SimpleNamespace(type="text", text=content_text)]
    return SimpleNamespace(structuredContent=structured, content=content, isError=is_error)


@pytest.mark.asyncio
async def test_resolve_issue_uses_existing_session_and_parses_structured_content():
    fake_session = SimpleNamespace(
        call_tool=AsyncMock(return_value=_fake_result(structured={"resolved": True}))
    )
    mcp_client._session = fake_session

    with patch.object(mcp_client, "_connect", new=AsyncMock()) as mock_connect:
        result = await mcp_client.resolve_issue(
            call_id="CA1", intent="billing_issue", slots={"account_id": "ACC-1"}, transcript=["hi"]
        )

    mock_connect.assert_not_awaited()
    fake_session.call_tool.assert_awaited_once()
    args, _kwargs = fake_session.call_tool.call_args
    assert args[0] == "resolve_issue"
    assert args[1] == {
        "call_id": "CA1",
        "intent": "billing_issue",
        "slots": {"account_id": "ACC-1"},
        "transcript": ["hi"],
    }
    assert result == {"resolved": True}


@pytest.mark.asyncio
async def test_resolve_issue_falls_back_to_text_content_json():
    fake_session = SimpleNamespace(
        call_tool=AsyncMock(
            return_value=_fake_result(content_text='{"resolved": false, "missing_fields": ["x"]}')
        )
    )
    mcp_client._session = fake_session

    result = await mcp_client.resolve_issue(call_id="CA1", intent="i", slots={}, transcript=[])

    assert result == {"resolved": False, "missing_fields": ["x"]}


@pytest.mark.asyncio
async def test_resolve_issue_raises_on_tool_error_without_retry():
    fake_session = SimpleNamespace(
        call_tool=AsyncMock(return_value=_fake_result(content_text="boom", is_error=True))
    )
    mcp_client._session = fake_session

    with pytest.raises(RuntimeError):
        await mcp_client.resolve_issue(call_id="CA1", intent="i", slots={}, transcript=[])

    fake_session.call_tool.assert_awaited_once()


@pytest.mark.asyncio
async def test_resolve_issue_reconnects_once_after_broken_connection():
    broken_session = SimpleNamespace(call_tool=AsyncMock(side_effect=ConnectionError("dropped")))
    healthy_session = SimpleNamespace(
        call_tool=AsyncMock(return_value=_fake_result(structured={"resolved": True}))
    )
    mcp_client._session = broken_session
    mcp_client._exit_stack = None  # real _disconnect() is a harmless no-op with no stack to close

    async def fake_connect():
        mcp_client._session = healthy_session
        return healthy_session

    with patch.object(mcp_client, "_connect", new=AsyncMock(side_effect=fake_connect)) as mock_connect:
        result = await mcp_client.resolve_issue(call_id="CA1", intent="i", slots={}, transcript=[])

    assert result == {"resolved": True}
    mock_connect.assert_awaited_once()
    broken_session.call_tool.assert_awaited_once()
    healthy_session.call_tool.assert_awaited_once()


@pytest.mark.asyncio
async def test_resolve_issue_gives_up_after_max_attempts():
    broken_session = SimpleNamespace(call_tool=AsyncMock(side_effect=ConnectionError("dropped")))
    mcp_client._session = broken_session
    mcp_client._exit_stack = None

    async def fake_reconnect():
        mcp_client._session = broken_session
        return broken_session

    with patch.object(mcp_client, "_connect", new=AsyncMock(side_effect=fake_reconnect)) as mock_connect:
        with pytest.raises(ConnectionError):
            await mcp_client.resolve_issue(call_id="CA1", intent="i", slots={}, transcript=[])

    assert broken_session.call_tool.await_count == mcp_client.MAX_ATTEMPTS
    # First attempt reuses the pre-set session; every attempt after a
    # disconnect must go through _connect() again.
    assert mock_connect.await_count == mcp_client.MAX_ATTEMPTS - 1

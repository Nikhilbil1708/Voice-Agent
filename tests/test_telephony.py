"""Unit tests for app/telephony.py's human-escalation call transfer.

Mocks the Twilio async REST client so these stay offline/fast.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import get_settings
from app.telephony import transfer_to_human


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_transfer_to_human_returns_false_when_no_number_configured(monkeypatch):
    monkeypatch.delenv("HUMAN_ESCALATION_NUMBER", raising=False)

    result = await transfer_to_human("CA1")

    assert result is False


@pytest.mark.asyncio
async def test_transfer_to_human_calls_twilio_update_async(monkeypatch):
    monkeypatch.setenv("HUMAN_ESCALATION_NUMBER", "+15551234567")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tokentest")

    mock_call_context = MagicMock()
    mock_call_context.update_async = AsyncMock()
    mock_client = MagicMock()
    mock_client.calls.return_value = mock_call_context

    with patch("app.telephony.Client", return_value=mock_client):
        result = await transfer_to_human("CA1")

    assert result is True
    mock_client.calls.assert_called_once_with("CA1")
    mock_call_context.update_async.assert_awaited_once()
    _args, kwargs = mock_call_context.update_async.call_args
    assert "+15551234567" in kwargs["twiml"]
    assert "<Dial>" in kwargs["twiml"]


@pytest.mark.asyncio
async def test_transfer_to_human_returns_false_on_twilio_error(monkeypatch):
    monkeypatch.setenv("HUMAN_ESCALATION_NUMBER", "+15551234567")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tokentest")

    mock_call_context = MagicMock()
    mock_call_context.update_async = AsyncMock(side_effect=RuntimeError("boom"))
    mock_client = MagicMock()
    mock_client.calls.return_value = mock_call_context

    with patch("app.telephony.Client", return_value=mock_client):
        result = await transfer_to_human("CA1")

    assert result is False

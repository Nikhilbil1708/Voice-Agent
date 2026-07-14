"""Unit tests for app/tts/__init__.py's provider factory.

Mocks the actual pipecat TTS service classes so these stay fast/offline --
constructing a real PiperTTSService downloads a voice model, and
ElevenLabsTTSService needs a real API key.
"""
import os
from unittest.mock import MagicMock, patch

import pytest

from app.config import get_settings
from app.tts import build_tts_service


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_build_tts_service_piper_uses_configured_voice(monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_PROVIDER", "piper")
    monkeypatch.setenv("PIPER_VOICE_ID", "en_US-ryan-high")
    voices_dir = tmp_path / "piper_voices"
    monkeypatch.setenv("PIPER_VOICES_DIR", str(voices_dir))

    mock_service_cls = MagicMock()
    mock_settings_cls = MagicMock()
    with patch("pipecat.services.piper.tts.PiperTTSService", mock_service_cls), patch(
        "pipecat.services.piper.tts.PiperTTSSettings", mock_settings_cls
    ):
        build_tts_service()

    mock_settings_cls.assert_called_once_with(voice="en_US-ryan-high")
    _args, kwargs = mock_service_cls.call_args
    assert kwargs["download_dir"] == voices_dir
    assert kwargs["settings"] is mock_settings_cls.return_value
    assert voices_dir.is_dir()  # build_tts_service creates it if missing


def test_build_tts_service_elevenlabs_uses_configured_key_and_voice(monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-test")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-123")

    mock_service_cls = MagicMock()
    with patch("pipecat.services.elevenlabs.tts.ElevenLabsTTSService", mock_service_cls):
        build_tts_service()

    mock_service_cls.assert_called_once_with(api_key="sk-test", voice_id="voice-123")


def test_build_tts_service_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "not-a-real-provider")

    with pytest.raises(ValueError, match="not-a-real-provider"):
        build_tts_service()

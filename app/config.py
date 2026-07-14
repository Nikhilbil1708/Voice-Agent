"""Environment variable loading and provider selection."""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Piper auto-downloads its voice model here on first use (default cwd would
# scatter a ~60MB .onnx file at the repo root). Gitignored -- see .gitignore.
DEFAULT_PIPER_VOICES_DIR = str(Path(__file__).resolve().parent.parent / ".piper_voices")


@dataclass(frozen=True)
class Settings:
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_phone_number: str
    deepgram_api_key: str
    anthropic_api_key: str
    tts_provider: str
    elevenlabs_api_key: str | None
    elevenlabs_voice_id: str | None
    piper_voice: str
    piper_voices_dir: str
    orchestrator_base_url: str
    human_escalation_number: str | None
    silence_timeout_secs: float


@lru_cache
def get_settings() -> Settings:
    return Settings(
        twilio_account_sid=os.environ.get("TWILIO_ACCOUNT_SID", ""),
        twilio_auth_token=os.environ.get("TWILIO_AUTH_TOKEN", ""),
        twilio_phone_number=os.environ.get("TWILIO_PHONE_NUMBER", ""),
        deepgram_api_key=os.environ.get("DEEPGRAM_API_KEY", ""),
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        tts_provider=os.environ.get("TTS_PROVIDER", "piper"),
        elevenlabs_api_key=os.environ.get("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=os.environ.get("ELEVENLABS_VOICE_ID"),
        piper_voice=os.environ.get("PIPER_VOICE_ID", "en_US-lessac-medium"),
        piper_voices_dir=os.environ.get("PIPER_VOICES_DIR", DEFAULT_PIPER_VOICES_DIR),
        orchestrator_base_url=os.environ.get("ORCHESTRATOR_BASE_URL", ""),
        human_escalation_number=os.environ.get("HUMAN_ESCALATION_NUMBER"),
        silence_timeout_secs=float(os.environ.get("SILENCE_TIMEOUT_SECS", "5")),
    )

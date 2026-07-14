"""TTS provider selection, driven by the TTS_PROVIDER env flag.

pipeline.py only ever calls build_tts_service() and gets back a pipecat
TTSService -- swapping providers (e.g. piper -> elevenlabs) is a config
change here, not a pipeline change.
"""
from pathlib import Path

from pipecat.services.tts_service import TTSService

from app.config import get_settings


def build_tts_service() -> TTSService:
    settings = get_settings()

    if settings.tts_provider == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

        return ElevenLabsTTSService(
            api_key=settings.elevenlabs_api_key or "",
            voice_id=settings.elevenlabs_voice_id,
        )

    if settings.tts_provider == "piper":
        from pipecat.services.piper.tts import PiperTTSService, PiperTTSSettings

        # First call for a given voice downloads the .onnx model into
        # download_dir (blocking file/network I/O) -- callers should run
        # this off the event loop, e.g. via asyncio.to_thread.
        download_dir = Path(settings.piper_voices_dir)
        download_dir.mkdir(parents=True, exist_ok=True)
        return PiperTTSService(
            download_dir=download_dir,
            settings=PiperTTSSettings(voice=settings.piper_voice),
        )

    raise ValueError(f"Unknown TTS_PROVIDER: {settings.tts_provider!r}")

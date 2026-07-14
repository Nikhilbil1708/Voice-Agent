"""Pipecat pipeline assembly (VAD/STT/TTS wiring).

Phase 2: Twilio Media Stream -> Silero VAD (turn detection) -> Deepgram STT.
Phase 3: each finalized transcript is fed into the dialogue manager
(understand.py + policy.py) to keep ConversationState up to date.
Phase 4: once ready_to_route, policy.route_if_ready calls the orchestrator
over MCP (app/mcp_client.py) and folds the result back into state.
Phase 5: the dialogue manager speaks back the orchestrator's reply_text (once
resolved) or a policy.build_followup_question() prompt (while info is still
missing) via a TTSSpeakFrame, picked up by whichever TTSService
app.tts.build_tts_service() returns for TTS_PROVIDER.
Phase 6:
  - Barge-in: VADProcessor doesn't emit an interruption on its own (pipecat
    1.5's turn-taking system normally does this via UserTurnProcessor, which
    pulls in a heavier ML turn-analysis model we don't need here). Instead
    DialogueManager reacts to VADUserStartedSpeakingFrame directly and calls
    self.broadcast_interruption(), which TTSService and the output transport
    already handle: they stop/clear in-flight synthesis and, for Twilio,
    send a `clear` event so already-buffered audio stops playing immediately.
  - Silence timeout: PipelineTask's built-in idle_timeout_secs/on_idle_timeout
    (cancel_on_idle_timeout=False so it re-prompts instead of ending the
    call). idle_timeout_frames default (BotSpeakingFrame, UserSpeakingFrame)
    already resets correctly off our existing VADProcessor/TTS frames.
  - Human escalation: DTMF "0" or an escalation phrase (policy.py) both route
    through DialogueManager.escalate(), which speaks an acknowledgment and
    calls app.telephony.transfer_to_human() to redirect the live call.
Phase 7: latency logging per stage, all tagged event=stage_latency with
call_id so a call's full timing can be reconstructed from logs:
  - stt: VADUserStoppedSpeakingFrame (caller stopped talking) -> finalized
    TranscriptionFrame reaching DialogueManager.
  - understand: the Claude call in understand.py.
  - mcp_call: the resolve_issue call in policy.py (only when actually made).
  - stt/tts TTFB: pipecat's own built-in metrics (enabled via
    PipelineParams(enable_metrics=True)), surfaced by MetricsLogger below --
    STT and TTS already track this internally, no manual timing needed.
  - round_trip_to_reply: VADUserStoppedSpeakingFrame -> TTSSpeakFrame pushed,
    i.e. everything except TTS synthesis itself. Add the tts stage's TTFB
    metric to this for the full CLAUDE.md "caller stops speaking -> agent
    audio starts" number -- they're logged separately rather than fused into
    one line because TTS synthesis happens in a different processor,
    asynchronously, off DialogueManager's own call stack.
"""
import asyncio
import time
from dataclasses import replace

from loguru import logger
from starlette.websockets import WebSocket

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputDTMFFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from app.config import get_settings
from app.dialogue.policy import (
    apply_policy,
    build_followup_question,
    route_if_ready,
    wants_human_escalation,
)
from app.dialogue.state import ConversationState
from app.dialogue.understand import understand_turn
from app.telephony import transfer_to_human
from app.tts import build_tts_service

TWILIO_SAMPLE_RATE = 8000

INTERNAL_ERROR_APOLOGY = "Sorry, I'm having trouble processing that. Could you say that again?"
ESCALATION_ACKNOWLEDGMENT = "Sure, let me connect you with a member of our team. Please hold."
ESCALATION_UNAVAILABLE = (
    "I'm sorry, I'm not able to transfer you to a live agent right now. "
    "Let me see if I can help you here instead."
)


class MetricsLogger(FrameProcessor):
    """Surfaces pipecat's own TTFB metrics (enabled via
    PipelineParams(enable_metrics=True)) as our standard stage_latency log
    line, then passes every frame through unchanged. One instance per
    service stage (e.g. "stt", "tts") since a MetricsFrame doesn't say which
    stage it came from beyond the processor name in its data."""

    def __init__(self, call_id: str, stage: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._call_id = call_id
        self._stage = stage

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, MetricsFrame):
            for data in frame.data:
                if isinstance(data, TTFBMetricsData):
                    logger.info(
                        f"call_id={self._call_id} event=stage_latency stage={self._stage} "
                        f"metric=ttfb ms={data.value * 1000:.0f}"
                    )

        await self.push_frame(frame, direction)


class DialogueManager(FrameProcessor):
    """Feeds finalized transcripts into the dialogue manager, updates state,
    and speaks the result back. Also owns barge-in, silence re-prompts, and
    human-escalation triggers (DTMF 0 / escalation phrase)."""

    def __init__(self, call_id: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._call_id = call_id
        self._state = ConversationState(call_id=call_id)
        self._turn_started_at: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            logger.info(f"call_id={self._call_id} event=barge_in")
            await self.broadcast_interruption()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            # Round-trip clock start: CLAUDE.md's target metric is "caller
            # stops speaking -> agent audio starts".
            self._turn_started_at = time.monotonic()
        elif isinstance(frame, InputDTMFFrame):
            if frame.button == KeypadEntry.ZERO:
                logger.info(f"call_id={self._call_id} event=escalation_triggered reason=dtmf_0")
                await self.escalate()
        elif isinstance(frame, TranscriptionFrame):
            await self._handle_transcript(frame)

        await self.push_frame(frame, direction)

    async def _handle_transcript(self, frame: TranscriptionFrame) -> None:
        logger.info(f"call_id={self._call_id} event=turn_received text={frame.text!r}")

        if self._turn_started_at is not None:
            stt_ms = (time.monotonic() - self._turn_started_at) * 1000
            logger.info(f"call_id={self._call_id} event=stage_latency stage=stt ms={stt_ms:.0f}")

        if self._state.escalated:
            # Waiting for Twilio to cut over to the human transfer -- nothing
            # more for the automated flow to do.
            return

        if wants_human_escalation(frame.text):
            logger.info(
                f"call_id={self._call_id} event=escalation_triggered reason=phrase text={frame.text!r}"
            )
            await self.escalate()
            return

        was_resolved = self._state.resolved
        try:
            self._state = await understand_turn(frame.text, self._state)
            logger.info(
                f"call_id={self._call_id} event=intent_extracted intent={self._state.intent} "
                f"slots={self._state.slots} missing_slots={self._state.missing_slots}"
            )
            self._state = apply_policy(self._state)
            self._state = await route_if_ready(self._state)
        except Exception:
            logger.exception(f"call_id={self._call_id} event=turn_processing_failed")
            await self._speak(INTERNAL_ERROR_APOLOGY)
        else:
            logger.info(
                f"call_id={self._call_id} event=turn_completed intent={self._state.intent} "
                f"missing_slots={self._state.missing_slots} ready_to_route={self._state.ready_to_route} "
                f"resolved={self._state.resolved}"
            )
            if self._turn_started_at is not None:
                round_trip_ms = (time.monotonic() - self._turn_started_at) * 1000
                logger.info(
                    f"call_id={self._call_id} event=stage_latency stage=round_trip_to_reply "
                    f"ms={round_trip_ms:.0f}"
                )
            await self._speak_response(was_resolved)

    async def _speak_response(self, was_resolved: bool) -> None:
        if self._state.resolved:
            if not was_resolved:
                reply_text = (self._state.orchestrator_result or {}).get("reply_text") or (
                    "All done."
                )
                await self._speak(reply_text)
            # Already spoke the resolution on an earlier turn -- nothing more to say.
            return

        await self._speak(build_followup_question(self._state))

    async def escalate(self) -> None:
        """Acknowledge and attempt to transfer the live call to a human."""
        if self._state.escalated:
            return
        self._state = replace(self._state, escalated=True, ready_to_route=False)

        await self._speak(ESCALATION_ACKNOWLEDGMENT)

        transferred = await transfer_to_human(self._call_id)
        if not transferred:
            await self._speak(ESCALATION_UNAVAILABLE)

    async def reprompt(self) -> None:
        """Called on silence timeout: repeat whatever we're waiting on."""
        if self._state.resolved or self._state.escalated:
            return
        logger.info(f"call_id={self._call_id} event=silence_timeout")
        await self._speak(build_followup_question(self._state))

    async def _speak(self, text: str) -> None:
        logger.info(f"call_id={self._call_id} event=reply_spoken text={text!r}")
        await self.push_frame(TTSSpeakFrame(text=text), FrameDirection.DOWNSTREAM)


async def run_pipeline(websocket: WebSocket, stream_sid: str, call_id: str) -> None:
    """Build and run the VAD -> STT -> dialogue manager -> TTS pipeline for one call."""
    settings = get_settings()

    serializer = TwilioFrameSerializer(
        stream_sid=stream_sid,
        call_sid=call_id,
        account_sid=settings.twilio_account_sid,
        auth_token=settings.twilio_auth_token,
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            serializer=serializer,
        ),
    )

    stt = DeepgramSTTService(api_key=settings.deepgram_api_key)
    # Off the event loop: Piper loads (and, on first use, downloads) an ONNX
    # voice model synchronously in its constructor.
    tts = await asyncio.to_thread(build_tts_service)
    dialogue_manager = DialogueManager(call_id=call_id)

    pipeline = Pipeline(
        [
            transport.input(),
            VADProcessor(vad_analyzer=SileroVADAnalyzer()),
            stt,
            MetricsLogger(call_id=call_id, stage="stt"),
            dialogue_manager,
            tts,
            MetricsLogger(call_id=call_id, stage="tts"),
            transport.output(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=TWILIO_SAMPLE_RATE,
            audio_out_sample_rate=TWILIO_SAMPLE_RATE,
            enable_metrics=True,
            # Without this, every service emits one bogus ttfb=0 MetricsFrame
            # at pipeline start (before it's processed anything), which would
            # otherwise show up as a fake near-instant stage_latency line.
            send_initial_empty_metrics=False,
        ),
        idle_timeout_secs=settings.silence_timeout_secs,
        cancel_on_idle_timeout=False,
    )

    @task.event_handler("on_idle_timeout")
    async def on_idle_timeout(_task) -> None:
        await dialogue_manager.reprompt()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client) -> None:
        logger.info(f"call_id={call_id} media stream disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)

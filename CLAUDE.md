# Voice Agent for Customer Support — Project Memory

## What this is
A real-time phone voice agent that:
1. Answers an inbound call
2. Holds a natural conversation with the caller
3. Extracts intent and required slots/fields turn by turn
4. Once enough information is collected, hands off a structured request to our
   existing multi-agent customer support system
5. Speaks the resolution/response back to the caller
6. Can escalate to a human agent on request or after repeated failure

This repo is ONLY the voice layer (telephony + STT + dialogue manager + TTS).
The multi-agent orchestrator itself lives in a separate repo (customer-support-agent)
and is treated as a black box, reached by calling a tool on its MCP server over
streamable-http — do not reimplement agent logic here.

## Tech stack
- Language: Python 3.11+
- Voice orchestration framework: Pipecat (github.com/pipecat-ai/pipecat)
- Telephony: Twilio (Media Streams over WebSocket)
- VAD: Silero VAD
- STT: Deepgram (streaming) — swappable for faster-whisper later
- TTS: Piper (default, open source) — swappable for ElevenLabs via env flag
- Package/dependency manager: uv (fallback: pip + venv)
- Local tunnel for Twilio webhook testing: ngrok

## Directory structure
```
voice-agent/
  app/
    main.py                 # FastAPI app, Twilio webhook + WebSocket endpoint
    pipeline.py              # Pipecat pipeline assembly (VAD/STT/TTS wiring)
    dialogue/
      state.py               # ConversationState dataclass
      understand.py          # LLM call: intent + slot extraction per turn
      policy.py               # Decides: ask follow-up vs. route to orchestrator
    mcp_client.py            # MCP client calling resolve_issue on the customer-support-agent's MCP server
    telephony.py             # Twilio REST call control (human-escalation transfer)
    tts/
      __init__.py             # build_tts_service(): TTS_PROVIDER (piper|elevenlabs) -> pipecat TTSService
    stt/
    config.py                # Env var loading, provider selection
  tests/
  .env.example
  requirements.txt (or pyproject.toml)
  README.md
```

## Conversation state contract
Every turn, `dialogue/state.py` maintains a `ConversationState`:
```python
{
  "call_id": str,
  "turns": [...],                        # transcript history
  "intent": str | None,
  "slots": {"field_name": value},        # collected so far
  "missing_slots": [str],                # required fields not yet filled
  "confidence": float,
  "ready_to_route": bool,
  "orchestrator_requested_slots": [str], # extra fields the orchestrator asked for,
                                          # carried forward into missing_slots until filled
  "resolved": bool,                      # true once the orchestrator has returned a
                                          # final (non-missing-fields) result
  "orchestrator_result": dict | None,    # last resolve_issue() result
  "escalated": bool,                     # true once a human-escalation trigger fired
                                          # (DTMF 0 or an escalation phrase)
}
```
`understand.py` calls Claude once per turn with the transcript + current state
and returns an updated state (intent, slots, missing_slots — including any
carried-forward `orchestrator_requested_slots`). `policy.py`'s `apply_policy`
sets `ready_to_route` (true once we have an intent, no missing slots, aren't
already `resolved`, and aren't `escalated`); `route_if_ready` calls the
orchestrator when `ready_to_route` is true and folds the result back into
state.

## Barge-in, silence timeout, human escalation
All three live in `pipeline.py`'s `DialogueManager` (plus `policy.py` for the
escalation-phrase check and `telephony.py` for the actual transfer):

- **Barge-in**: pipecat 1.5's `VADProcessor` does NOT emit an interruption on
  its own -- that's normally the job of the newer `UserTurnProcessor` turn
  system, which by default pulls in a smart-turn ML model we don't need here.
  Instead, `DialogueManager` reacts to `VADUserStartedSpeakingFrame` directly
  and calls `self.broadcast_interruption()`. That reaches `TTSService`
  (stops/clears in-flight synthesis) and the Twilio serializer (sends a
  `clear` event so already-buffered audio stops playing on the caller's
  phone) with no further wiring needed.
- **Silence timeout**: `PipelineTask(idle_timeout_secs=SILENCE_TIMEOUT_SECS,
  cancel_on_idle_timeout=False)` + an `on_idle_timeout` event handler calling
  `DialogueManager.reprompt()`. `idle_timeout_frames` defaults to
  `(BotSpeakingFrame, UserSpeakingFrame)`, both already emitted by our
  existing VAD/TTS/output-transport frames, so this only fires on genuine
  silence (neither party producing audio) -- no extra wiring needed there
  either. `cancel_on_idle_timeout=False` means the timeout re-prompts
  instead of ending the call, and fires again every `SILENCE_TIMEOUT_SECS`
  if the caller stays silent.
- **Human escalation**: triggered by DTMF `0` (`InputDTMFFrame`, checked in
  `DialogueManager.process_frame`) or an escalation phrase in the transcript
  (`policy.wants_human_escalation` -- deterministic substring match, checked
  *before* `understand_turn` so escalating doesn't cost a Claude call).
  `DialogueManager.escalate()` speaks an acknowledgment, then
  `telephony.transfer_to_human()` redirects the live call via Twilio's REST
  API (`calls(call_id).update_async(twiml=<Dial>...)`) to
  `HUMAN_ESCALATION_NUMBER`. If that number isn't configured (or the API
  call fails), it speaks an apology instead of silently doing nothing. Once
  `escalated`, `DialogueManager` ignores all further transcripts (no more
  Claude calls, no more follow-up questions) -- it's just waiting for Twilio
  to cut over.

## Orchestrator handoff contract
The multi-agent customer support system lives in a separate repo
(customer-support-agent, https://github.com/Nikhilbil1708/Customer_Support)
and is meant to expose an MCP server — it is NOT a REST API.
`app/mcp_client.py` is an MCP client that connects to that server over
streamable-http (`ORCHESTRATOR_BASE_URL`), keeping one persistent
`ClientSession` across calls (basic reconnect-and-retry on a dropped
connection), and calls its `resolve_issue` tool once `ready_to_route ==
true`. Tool input shape:
```json
{
  "call_id": "string",
  "intent": "string",
  "slots": { "...": "..." },
  "transcript": ["..."]
}
```
Expected tool result (placeholder — confirm against the real MCP server's
tool schema before treating this as final):
```json
{
  "resolved": bool,
  "reply_text": "string",
  "action": "string",
  "missing_fields": ["string"]
}
```
A non-empty `missing_fields` means the orchestrator needs more info: those
names get merged into `missing_slots` (via `orchestrator_requested_slots`)
so the caller gets asked, and the call naturally re-routes once
`understand_turn` fills them in.

**Resolved (2026-07-15):** the customer-support-agent repo now also exposes
`mcp_servers/support_http_server.py` — a streamable-http MCP server (`FastMCP
(...).run(transport="streamable-http")`) with a `resolve_issue` tool matching
the contract above, default `http://127.0.0.1:8000/mcp`. It wraps
`run_support()`, building `customer_message` from the transcript + known
slots. The one "needs more info" signal it can currently detect is the
action agent's "Order not found." outcome, mapped to `missing_fields:
["order_id"]` — everything else (completed, denied for policy reasons,
pending_approval, escalated, or a plain knowledge/diagnostics answer) comes
back `resolved: true`. Verified end-to-end (real network round trip, session
reuse across calls, both the resolved and missing-fields paths) against a
local run with `MOCK_LLM=true`; not yet exercised with the real Claude Haiku
LLM or from an actual phone call. Point `ORCHESTRATOR_BASE_URL` at that
server's `/mcp` URL. The old stdio-only server (`support_server.py`,
`handle_customer_message`) still exists for local/same-machine callers but
is unrelated to this client.

## Environment variables (see .env.example)
- TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER
- DEEPGRAM_API_KEY
- ANTHROPIC_API_KEY
- TTS_PROVIDER=piper|elevenlabs
  - piper: PIPER_VOICE_ID (default en_US-lessac-medium), PIPER_VOICES_DIR
    (default .piper_voices/ at repo root, gitignored -- auto-downloaded local
    ONNX model, no external API)
  - elevenlabs: ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID
- ORCHESTRATOR_BASE_URL
- HUMAN_ESCALATION_NUMBER — E.164 number to `<Dial>` on escalation; blank ->
  speak an apology instead of transferring
- SILENCE_TIMEOUT_SECS — default 5

## Coding conventions
- All I/O (STT, TTS, orchestrator calls) is async — use `async`/`await` throughout.
- Type hints required on all function signatures.
- Log every state transition with the call_id so a full call can be
  reconstructed from logs — `event=` tags used consistently in
  `pipeline.py`/`policy.py`/`understand.py`: `turn_received`,
  `intent_extracted`, `mcp_call_started`/`mcp_call_completed`,
  `reply_spoken`, `stage_latency` (see below), plus `barge_in`,
  `silence_timeout`, `escalation_triggered`/`escalation_transfer_started`/
  `escalation_transfer_failed`.
- No blocking calls inside the Pipecat pipeline loop — anything slow goes
  through an async client with a timeout.

## Latency logging
`event=stage_latency stage=<name> ms=<elapsed>` lines, one per stage per
turn, call_id-tagged: `stt` (VAD-detected end of speech -> finalized
transcript, in `pipeline.py`), `understand` (the Claude call, in
`understand.py`), `mcp_call` (the resolve_issue call, in `policy.py`, only
when actually made), `round_trip_to_reply` (VAD-detected end of speech ->
reply decided, in `pipeline.py`), and `tts`/`metric=ttfb` (pipecat's own
built-in TTFB metric, enabled via `PipelineParams(enable_metrics=True)` and
surfaced by `pipeline.py`'s `MetricsLogger`). `round_trip_to_reply` + the
`tts` TTFB together approximate the "caller stops speaking -> agent audio
starts" target from Testing approach below -- logged as two lines rather
than one fused number since TTS synthesis happens in a separate pipeline
processor, asynchronously. Locally, Piper's own TTFB alone measured
~0.5-0.65s -- most of the 800ms budget on its own, worth knowing before
chasing latency elsewhere first.

## Testing approach
- Unit test `dialogue/understand.py` and `policy.py` with saved transcript
  fixtures (no live audio needed).
- Integration test the Twilio webhook + WebSocket flow using ngrok and a real
  test call before considering any phase "done."
- Track round-trip latency (caller stops speaking → agent audio starts) in
  logs; target under 800ms.

## Current build phase
(Update this section as you progress — tell Claude Code which phase you're on
so it doesn't redo or skip work.)
- [x] Phase 1: Project scaffold + Twilio webhook skeleton
- [ ] Phase 2: Pipecat pipeline with VAD + STT wired to Twilio audio
- [x] Phase 3: Dialogue manager (intent + slot extraction, policy)
- [ ] Phase 4: Orchestrator client + handoff (code complete, unit tested, and
      verified end-to-end against a local MOCK_LLM run of
      customer-support-agent's new streamable-http server; not yet tested
      with a real LLM or on a live phone call)
- [ ] Phase 5: TTS wired to pipeline output (code complete: DialogueManager
      speaks orchestrator reply_text or a policy.build_followup_question()
      via TTSSpeakFrame; TTS_PROVIDER=piper|elevenlabs via app/tts/. Verified
      with real synthesized audio for both response paths against a local
      Piper model; not yet tested with real caller audio over a live call)
- [ ] Phase 6: Interruption handling, silence timeout, human escalation
      (code complete; barge-in InterruptionFrame propagation, DTMF-0 and
      escalation-phrase triggers, and the silence-timeout reprompt all
      verified against a real pipeline + real Piper TTS with
      understand_turn/route_if_ready/transfer_to_human mocked; not yet
      tested with a real Twilio phone call, real DTMF tones, or an actual
      configured HUMAN_ESCALATION_NUMBER transfer)
- [ ] Phase 7: Logging, latency testing, deployment
      (per-stage latency logging done -- see "Latency logging" section;
      verified against real Claude/MCP timing + real Piper TTFB, not yet
      measured on a live call; deployment not started)

# Voice Agent

Real-time phone voice agent: answers an inbound call, holds a conversation,
extracts intent/slots, hands off to an existing multi-agent customer support
system, and speaks the response back. See `CLAUDE.md` for full architecture
and build phases.

## Setup

```
uv venv
uv pip install -r requirements.txt
cp .env.example .env   # fill in credentials
```

## Running the full stack locally

A live call touches three separate processes: this app, ngrok (so Twilio can
reach your laptop), and the customer-support-agent orchestrator. Start them
in this order.

### 1. Start customer-support-agent's MCP server

In a clone of `customer-support-agent`
(https://github.com/Nikhilbil1708/Customer_Support):

```
python mcp_servers/support_http_server.py
```

This runs the streamable-http MCP server (`resolve_issue` tool) on
`http://127.0.0.1:8000/mcp` by default (override with `SUPPORT_HTTP_HOST` /
`SUPPORT_HTTP_PORT` in that repo). It defaults to `MOCK_LLM=true` /
`MOCK_TOOLS=true`, so it's safe to run without spending real tokens or
touching real Shopify/Salesforce data — see that repo's `CLAUDE.md` if you
want it hitting real services instead.

### 2. Point this app at it

In this repo's `.env`:

```
ORCHESTRATOR_BASE_URL=http://127.0.0.1:8000/mcp
```

### 3. Start this app

```
uvicorn app.main:app --reload
```

At this point `/health` should return `{"status": "ok"}` and
`policy.route_if_ready` will be able to reach the orchestrator once a call
gets far enough to route. See CLAUDE.md's "Orchestrator handoff contract"
for what's been verified between the two repos so far.

## Live end-to-end test call via ngrok + Twilio

Twilio needs a public HTTPS URL to send webhooks and open the Media Stream
WebSocket to — ngrok tunnels that to your local `uvicorn` process.

1. Fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`,
   and `DEEPGRAM_API_KEY` in `.env` (plus `ANTHROPIC_API_KEY`, and steps 1-3
   above for the orchestrator).
2. Start ngrok, pointed at the port `uvicorn` is running on:
   ```
   ngrok http 8000
   ```
   Copy the `https://<random-id>.ngrok-free.app` URL it prints.
3. In the [Twilio console](https://console.twilio.com), open your phone
   number's configuration and set "A call comes in" to:
   - Webhook: `https://<ngrok-domain>/voice`
   - Method: `HTTP POST`
   (`app/main.py`'s `/voice` route returns `<Connect><Stream>` pointed back
   at `wss://<ngrok-domain>/ws`, derived automatically from the request's
   `Host` header — no separate WebSocket URL to configure.)
4. Call the Twilio number from a phone.
5. Confirm in the terminal running `uvicorn`:
   - `incoming call call_sid=...` (from `/voice`)
   - `media stream connected stream_id=...` (Twilio connected to `/ws`)
   - the call stays connected (doesn't hang up) while you talk
   - `event=turn_received text='...'` lines appear as you speak and pause
     (finalized Deepgram transcripts)
   - `event=intent_extracted` / `event=turn_completed` lines follow each
     transcript (the dialogue manager's per-turn state)
   - `event=stage_latency` lines — see "Latency logging" below
   - you should hear the agent speak back either a follow-up question
     (missing slots) or the orchestrator's reply (once resolved) — see
     "Text-to-speech" below
6. While the agent is speaking, start talking — the audio should stop
   immediately (barge-in). Look for `event=barge_in` in the logs.
7. Go quiet for `SILENCE_TIMEOUT_SECS` (default 5s) after the agent asks a
   question — it should repeat the question (`event=silence_timeout`).
8. Say "talk to a person" (or press `0` on the keypad) — the agent should
   acknowledge and, if `HUMAN_ESCALATION_NUMBER` is set, transfer the call;
   otherwise it apologizes and keeps going. Look for `event=escalation_*`.
9. Hang up and confirm `media stream disconnected` / `pipeline finished`
   logs appear and the process doesn't hang or crash.

ngrok's free tier rotates the domain every time you restart it, so you'll
need to update the Twilio webhook URL each new ngrok session (a paid ngrok
plan with a reserved domain avoids this).

## Latency logging

Every stage of a turn logs a `call_id=<id> event=stage_latency stage=<name>
... ms=<elapsed>` line, so a full turn's timing can be reconstructed by
grepping one `call_id` out of the logs. Stages:

| stage | what it measures | where |
|---|---|---|
| `stt` | caller stops speaking (`VADUserStoppedSpeakingFrame`) → finalized transcript reaches the dialogue manager | `app/pipeline.py` |
| `understand` | the Claude call in `understand_turn()` | `app/dialogue/understand.py` |
| `mcp_call` | the `resolve_issue` call to the orchestrator (only logged when actually called) | `app/dialogue/policy.py` |
| `round_trip_to_reply` | caller stops speaking → agent has decided what to say (everything above, combined) | `app/pipeline.py` |
| `tts` (`metric=ttfb`) | orchestrator/model handles it internally — TTS's own reported time-to-first-audio-byte, surfaced via pipecat's built-in metrics (`PipelineParams(enable_metrics=True)`) | `app/pipeline.py`, `MetricsLogger` |

`round_trip_to_reply` + the `tts`/`ttfb` metric together give CLAUDE.md's
target number: "caller stops speaking → agent audio starts." They're logged
as two separate lines rather than fused into one, because TTS synthesis runs
in a different pipeline processor, asynchronously, off the dialogue
manager's own call stack — correlating them precisely would mean threading
timing state across processor boundaries for not much benefit over just
adding the two numbers. In local testing, Piper's own TTFB alone measured
~0.5–0.65s on this machine — worth knowing since CLAUDE.md's target for the
*whole* round trip is under 800ms, and Piper's synthesis time alone is most
of that budget. If that's tight in practice, a smaller/faster Piper voice
(`PIPER_VOICE_ID`) or a lower-latency provider is the first thing to try.

## Text-to-speech

`TTS_PROVIDER=piper` (default) or `elevenlabs` in `.env` — see
`app/tts/__init__.py` and CLAUDE.md's "Environment variables" for the
provider-specific settings. Piper runs fully local/offline: the first call
downloads a voice model into `.piper_voices/` (gitignored, ~60MB), so expect
a one-time delay on first use. `DialogueManager` (`app/pipeline.py`) decides
*what* to say — the orchestrator's `reply_text` once resolved, or
`policy.build_followup_question()` while info is still missing — and pushes
it as a `TTSSpeakFrame`; swapping `TTS_PROVIDER` doesn't touch that logic.

## Tests

```
pytest
```

Unit tests for `app/dialogue/understand.py`, `app/dialogue/policy.py`,
`app/mcp_client.py`, `app/tts/__init__.py`, `app/telephony.py`, and the
`stage_latency`/metrics logging in `app/pipeline.py` run against fixture
transcripts / a fake MCP session / mocked TTS and Twilio classes / synthetic
metrics frames (no live audio, no real network calls, no model downloads
needed — all 43 tests run in a few seconds).

## Status

Phase 1: project scaffold + Twilio webhook skeleton — done.
Phase 2: Pipecat pipeline with VAD + STT wired to Twilio audio — code
complete, pending a live ngrok/Twilio test call (see above) to confirm.
Phase 3: dialogue manager (intent + slot extraction, policy) — done, unit
tested; wired into the pipeline but untested on a live call.
Phase 4: orchestrator client + handoff — code complete, unit tested, and
verified end-to-end against a real (MOCK_LLM) run of the orchestrator's new
streamable-http server; not yet tested with the real LLM or a live phone
call.
Phase 5: TTS wired to pipeline output — code complete; verified real audio
synthesis for both the resolved-reply and follow-up-question paths against a
local Piper model; not yet tested with real caller audio over a live call.
Phase 6: barge-in, silence timeout, human escalation — code complete;
barge-in interruption propagation, DTMF-0/phrase escalation triggers, and
the silence-timeout reprompt all verified against a real pipeline + real
Piper TTS; not yet tested with a live phone call, real DTMF tones, or an
actual escalation transfer.
Phase 7 (partial): per-stage latency logging — code complete, verified
against real Claude/MCP-call timing and real Piper TTFB metrics; not yet
measured on a live call, and deployment isn't addressed yet.
See `CLAUDE.md` for the full phase checklist.

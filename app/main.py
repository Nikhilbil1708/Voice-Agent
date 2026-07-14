"""FastAPI app: Twilio webhook + WebSocket endpoint."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pipecat.runner.utils import parse_telephony_websocket
from twilio.twiml.voice_response import Connect, VoiceResponse

from app import mcp_client
from app.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice_agent")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await mcp_client.aclose()


app = FastAPI(title="Voice Agent", lifespan=lifespan)


@app.post("/voice")
async def voice_webhook(request: Request) -> Response:
    """Twilio calls this to get TwiML when a call comes in.

    Answers the call and connects it to our WebSocket media stream endpoint,
    which is where the Pipecat pipeline (VAD/STT/TTS) picks up the audio.
    """
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    logger.info("incoming call call_sid=%s", call_sid)

    host = request.headers.get("host", request.url.hostname or "")
    stream_url = f"wss://{host}/ws"

    response = VoiceResponse()
    connect = Connect()
    connect.stream(url=stream_url)
    response.append(connect)

    return Response(content=str(response), media_type="application/xml")


@app.websocket("/ws")
async def media_stream(websocket: WebSocket) -> None:
    """Twilio Media Streams connects here once /voice returns <Connect><Stream>."""
    await websocket.accept()

    try:
        _transport_type, call_data = await parse_telephony_websocket(websocket)
    except ValueError:
        logger.warning("media stream closed before handshake completed")
        return

    logger.info(f"call_id={call_data.call_id} media stream connected stream_id={call_data.stream_id}")

    try:
        await run_pipeline(websocket, call_data.stream_id, call_data.call_id)
    except WebSocketDisconnect:
        logger.info(f"call_id={call_data.call_id} media stream disconnected")

    logger.info(f"call_id={call_data.call_id} pipeline finished")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

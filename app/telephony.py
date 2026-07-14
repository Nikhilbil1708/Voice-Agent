"""Live call control via the Twilio REST API (e.g. transferring to a human)."""
from loguru import logger
from twilio.http.async_http_client import AsyncTwilioHttpClient
from twilio.rest import Client
from twilio.twiml.voice_response import Dial, VoiceResponse

from app.config import get_settings

TRANSFER_TIMEOUT_SECS = 10.0


def _build_transfer_twiml(number: str) -> str:
    response = VoiceResponse()
    dial = Dial()
    dial.number(number)
    response.append(dial)
    return str(response)


async def transfer_to_human(call_id: str) -> bool:
    """Redirect the live call to HUMAN_ESCALATION_NUMBER via <Dial>.

    This replaces the call's current TwiML (our <Connect><Stream>) with a
    <Dial> to a human agent, which ends our media stream -- the existing
    on_client_disconnected handler in pipeline.py cleans up the pipeline
    normally once Twilio closes the WebSocket.

    Returns False (without raising) if no escalation number is configured or
    the Twilio API call fails, so callers can fall back to telling the
    caller a live agent isn't available right now instead of the call just
    silently going nowhere.
    """
    settings = get_settings()

    if not settings.human_escalation_number:
        logger.warning(f"call_id={call_id} event=escalation_transfer_skipped reason=no_number_configured")
        return False

    client = Client(
        settings.twilio_account_sid,
        settings.twilio_auth_token,
        http_client=AsyncTwilioHttpClient(timeout=TRANSFER_TIMEOUT_SECS),
    )
    twiml = _build_transfer_twiml(settings.human_escalation_number)

    try:
        await client.calls(call_id).update_async(twiml=twiml)
    except Exception:
        logger.exception(f"call_id={call_id} event=escalation_transfer_failed")
        return False

    logger.info(f"call_id={call_id} event=escalation_transfer_started number={settings.human_escalation_number}")
    return True

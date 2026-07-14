"""MCP client for the customer-support-agent orchestrator, over streamable-http.

NOTE: as of this writing, the customer-support-agent repo
(https://github.com/Nikhilbil1708/Customer_Support) only exposes a stdio MCP
server (mcp_servers/support_server.py, spawned as a local subprocess) with a
single tool `handle_customer_message(customer_message, customer_email)` --
there is no streamable-http transport and no `resolve_issue` tool there yet.
This client is built against the contract documented in CLAUDE.md's
"Orchestrator handoff contract". Wiring it up for real requires adding a
streamable-http entrypoint and a `resolve_issue` tool (call_id, intent,
slots, transcript) to that repo, pointed at by ORCHESTRATOR_BASE_URL here.
"""
import asyncio
import json
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any

import anyio
import httpx
from loguru import logger
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

from app.config import get_settings

TOOL_NAME = "resolve_issue"
CALL_TIMEOUT_SECS = 15.0
MAX_ATTEMPTS = 2  # first try + one reconnect-and-retry

# Transport/protocol-level failures worth reconnecting for. An application
# error from the tool itself (isError=True) is NOT in here -- retrying the
# same arguments against a fresh connection won't fix a bad request.
_RECONNECTABLE_ERRORS = (
    McpError,
    httpx.HTTPError,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    ConnectionError,
    TimeoutError,
    OSError,
)

_lock = asyncio.Lock()
_session: ClientSession | None = None
_exit_stack: AsyncExitStack | None = None


async def _connect() -> ClientSession:
    """Open a fresh streamable-http connection + MCP session."""
    global _session, _exit_stack

    settings = get_settings()
    exit_stack = AsyncExitStack()
    try:
        read, write, _get_session_id = await exit_stack.enter_async_context(
            streamablehttp_client(settings.orchestrator_base_url)
        )
        session = await exit_stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
    except Exception:
        await exit_stack.aclose()
        raise

    _session = session
    _exit_stack = exit_stack
    logger.info("mcp_client: connected to orchestrator MCP server")
    return session


async def _disconnect() -> None:
    """Tear down the current session, if any, so the next call reconnects."""
    global _session, _exit_stack

    stack, _exit_stack = _exit_stack, None
    _session = None
    if stack is not None:
        try:
            await stack.aclose()
        except Exception:
            logger.exception("mcp_client: error closing stale session")


async def aclose() -> None:
    """Close the persistent session. Call on app shutdown."""
    async with _lock:
        await _disconnect()


def _parse_result(result: Any) -> dict[str, Any]:
    if result.structuredContent is not None:
        return result.structuredContent
    for block in result.content:
        if getattr(block, "type", None) == "text":
            try:
                return json.loads(block.text)
            except (json.JSONDecodeError, ValueError):
                return {"reply_text": block.text}
    return {}


async def resolve_issue(
    call_id: str, intent: str, slots: dict[str, Any], transcript: list[str]
) -> dict[str, Any]:
    """Call the orchestrator's resolve_issue tool, reusing one persistent session.

    Expected result shape (placeholder -- confirm against the real
    customer-support-agent tool schema once it exists):
        {
          "resolved": bool,
          "reply_text": "string",
          "action": "string",
          "missing_fields": ["string"]   # present when more info is needed
        }

    Reconnects once and retries on a dropped/broken connection. A single
    module-level session is shared across calls/calls-in-progress; concurrent
    callers serialize on `_lock` rather than racing to reconnect.
    """
    arguments = {"call_id": call_id, "intent": intent, "slots": slots, "transcript": transcript}

    async with _lock:
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                session = _session or await _connect()
                result = await session.call_tool(
                    TOOL_NAME,
                    arguments,
                    read_timeout_seconds=timedelta(seconds=CALL_TIMEOUT_SECS),
                )
            except _RECONNECTABLE_ERRORS as exc:
                last_error = exc
                logger.warning(
                    f"mcp_client: {TOOL_NAME} call failed (attempt {attempt}/{MAX_ATTEMPTS}): "
                    f"{exc!r}; reconnecting"
                )
                await _disconnect()
                continue

            if result.isError:
                raise RuntimeError(f"{TOOL_NAME} returned an error: {_parse_result(result)}")

            return _parse_result(result)

        raise ConnectionError(
            f"{TOOL_NAME} failed after {MAX_ATTEMPTS} attempts: {last_error!r}"
        ) from last_error

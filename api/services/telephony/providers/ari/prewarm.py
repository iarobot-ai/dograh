"""Set up an outbound ARI call's media while the callee's phone rings.

Without this, everything a call needs is built after the callee answers: the
external media channel, the pipeline and the realtime model session. That
takes seconds of silence the callee hears before the agent speaks.

With ``ARI_PREWARM_ON_RING`` on, the originating side creates the external
media channel right after the originate request. Asterisk connects its
websocket, the pipeline is built and the model connects while the phone
rings, and the conversation is held at a ring gate. When the callee answers,
the ari_manager bridges the waiting channel and records it here; the gate then
opens and the agent speaks.

Origination and ARI events run in different processes that share only Redis,
so the state lives there:

- ``run`` and ``caller`` keys map one call's channels to each other. They are
  written before the originate request, so an answer or a destruction can never
  arrive before them.
- ``bridged`` records which external media channel was bridged to the caller.
  A pipeline only opens its gate for its own channel: if the waiting channel
  had to be replaced, the stale pipeline keeps waiting until its channel is
  torn down, and then ends without touching the run.

A call that is never answered never leaves the ring gate. Its run stays
``initialized`` and keeps no external media in its context, so the existing
unanswered-call path records its outcome; that path also tears the waiting
channel down here.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import aiohttp
import redis.asyncio as aioredis
from loguru import logger

from api.constants import REDIS_URL
from api.services.telephony import ws_auth
from api.services.telephony.providers.ari.channel_registry import (
    CHANNEL_KEY_TTL,
    register_channel,
)

EXT_CHANNEL_KEY_PREFIX = "ari:ext_channel:"
_RUN_KEY_PREFIX = "ari:prewarm:run:"
_CALLER_KEY_PREFIX = "ari:prewarm:caller:"
_BRIDGED_KEY_PREFIX = "ari:prewarm:bridged:"

# Query parameter that marks the websocket of a channel set up while ringing.
PREWARM_QUERY_PARAM = "prewarm"

# How long a pipeline waits at the ring gate before giving up on the call.
RING_TIMEOUT_SECONDS = 180.0
_RING_POLL_SECONDS = 0.05

_TRUTHY = {"1", "true", "yes", "on"}

_redis_client: aioredis.Redis | None = None


def prewarm_enabled() -> bool:
    return os.getenv("ARI_PREWARM_ON_RING", "").strip().lower() in _TRUTHY


async def _get_redis() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = await aioredis.from_url(REDIS_URL, decode_responses=True)
    return _redis_client


@dataclass(frozen=True)
class PrewarmedCall:
    caller_channel_id: str
    ext_channel_id: str
    workflow_run_id: str

    @classmethod
    def new(cls, caller_channel_id: str, workflow_run_id: int | str) -> PrewarmedCall:
        return cls(
            caller_channel_id=caller_channel_id,
            ext_channel_id=f"dograh-ext-{uuid.uuid4()}",
            workflow_run_id=str(workflow_run_id),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "caller_channel_id": self.caller_channel_id,
                "ext_channel_id": self.ext_channel_id,
                "workflow_run_id": self.workflow_run_id,
            }
        )

    @classmethod
    def from_json(cls, raw: str | None) -> PrewarmedCall | None:
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return cls(
                caller_channel_id=data["caller_channel_id"],
                ext_channel_id=data["ext_channel_id"],
                workflow_run_id=str(data["workflow_run_id"]),
            )
        except (ValueError, KeyError, TypeError):
            return None


async def register(call: PrewarmedCall) -> None:
    client = await _get_redis()
    raw = call.to_json()
    async with client.pipeline(transaction=True) as pipe:
        pipe.set(f"{_RUN_KEY_PREFIX}{call.workflow_run_id}", raw, ex=CHANNEL_KEY_TTL)
        pipe.set(
            f"{_CALLER_KEY_PREFIX}{call.caller_channel_id}", raw, ex=CHANNEL_KEY_TTL
        )
        await pipe.execute()


async def for_caller(
    caller_channel_id: str, *, client: aioredis.Redis | None = None
) -> PrewarmedCall | None:
    client = client or await _get_redis()
    return PrewarmedCall.from_json(
        await client.get(f"{_CALLER_KEY_PREFIX}{caller_channel_id}")
    )


async def for_run(
    workflow_run_id: int | str, *, client: aioredis.Redis | None = None
) -> PrewarmedCall | None:
    client = client or await _get_redis()
    return PrewarmedCall.from_json(
        await client.get(f"{_RUN_KEY_PREFIX}{workflow_run_id}")
    )


async def forget(call: PrewarmedCall, *, client: aioredis.Redis | None = None) -> None:
    """Drop the call's ringing state, so later events use the normal path."""
    client = client or await _get_redis()
    await client.delete(
        f"{_RUN_KEY_PREFIX}{call.workflow_run_id}",
        f"{_CALLER_KEY_PREFIX}{call.caller_channel_id}",
    )


async def mark_bridged(
    call: PrewarmedCall, *, client: aioredis.Redis | None = None
) -> None:
    client = client or await _get_redis()
    await client.set(
        f"{_BRIDGED_KEY_PREFIX}{call.workflow_run_id}",
        call.to_json(),
        ex=CHANNEL_KEY_TTL,
    )


async def bridged_call(workflow_run_id: int | str) -> PrewarmedCall | None:
    client = await _get_redis()
    return PrewarmedCall.from_json(
        await client.get(f"{_BRIDGED_KEY_PREFIX}{workflow_run_id}")
    )


async def call_for_media(
    workflow_run_id: int | str, ext_channel_id: str
) -> PrewarmedCall | None:
    """The call a media channel set up while ringing belongs to, if still wanted.

    It is wanted while the call rings, and once the caller was bridged to it:
    the answer can land before the media's websocket reaches the pipeline.
    """
    for call in (await for_run(workflow_run_id), await bridged_call(workflow_run_id)):
        if call is not None and call.ext_channel_id == ext_channel_id:
            return call
    return None


def external_media_params(
    *,
    stasis_app_name: str,
    ws_client_name: str,
    workflow_id: int | str,
    organization_id: int | str,
    workflow_run_id: int | str,
    channel_id: str | None = None,
    prewarm: bool = False,
) -> dict:
    """ARI externalMedia parameters for a chan_websocket media channel.

    Routing params reach the websocket as URI query params through v(), with
    the same capability token the carrier providers use.
    """
    vparams = (
        f"workflow_id={workflow_id},"
        f"organization_id={organization_id},"
        f"workflow_run_id={workflow_run_id}"
    )
    ws_token = ws_auth.mint_ws_token(workflow_id, organization_id, workflow_run_id)
    if ws_token:
        vparams += f",token={ws_token}"
    if prewarm and channel_id:
        vparams += f",{PREWARM_QUERY_PARAM}={channel_id}"
    params = {
        "app": stasis_app_name,
        "external_host": ws_client_name,
        "format": "ulaw",
        "transport": "websocket",
        "encapsulation": "none",
        "connection_type": "client",
        "direction": "both",
        "transport_data": f"v({vparams})",
    }
    if channel_id:
        params["channelId"] = channel_id
    return params


async def start_external_media(
    call: PrewarmedCall,
    *,
    base_url: str,
    auth: aiohttp.BasicAuth,
    stasis_app_name: str,
    ws_client_name: str,
    workflow_id: int | str,
    organization_id: int | str,
) -> bool:
    """Create the call's external media channel while the phone rings.

    On failure the ringing state is dropped, so the answer takes the normal
    path and builds the media then.
    """
    try:
        client = await _get_redis()
        await client.set(
            f"{EXT_CHANNEL_KEY_PREFIX}{call.ext_channel_id}", "1", ex=CHANNEL_KEY_TTL
        )
        await register_channel(call.ext_channel_id, call.workflow_run_id)
        params = external_media_params(
            stasis_app_name=stasis_app_name,
            ws_client_name=ws_client_name,
            workflow_id=workflow_id,
            organization_id=organization_id,
            workflow_run_id=call.workflow_run_id,
            channel_id=call.ext_channel_id,
            prewarm=True,
        )
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                f"{base_url}/channels/externalMedia", params=params, auth=auth
            ) as response,
        ):
            body = await response.text()
            if response.status not in (200, 201):
                raise RuntimeError(f"externalMedia -> {response.status}: {body}")
            created = (json.loads(body) if body else {}).get("id")
            if created != call.ext_channel_id:
                raise RuntimeError(
                    f"Asterisk returned channel id {created!r}, "
                    f"not {call.ext_channel_id}"
                )
        logger.info(
            f"[ARI] Media for run {call.workflow_run_id} set up while ringing: "
            f"ext={call.ext_channel_id}"
        )
        return True
    except Exception as e:
        logger.warning(
            f"[ARI] Could not set up media while ringing for run "
            f"{call.workflow_run_id}: {e}; it will be set up on answer"
        )
        try:
            await forget(call)
        except Exception as forget_error:
            logger.warning(f"[ARI] Could not drop ringing state: {forget_error}")
        return False


class RingGate:
    """Holds a pipeline's conversation until its caller has answered."""

    def __init__(self, call: PrewarmedCall):
        self.call = call
        self.answered = False
        self._answer_callbacks: list[Callable[[], None]] = []

    def on_answer(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once, when the caller is found bridged."""
        if self.answered:
            callback()
        else:
            self._answer_callbacks.append(callback)

    async def was_answered(self) -> bool:
        """Whether the caller was bridged, even if the gate has not seen it yet."""
        if not self.answered:
            bridged = await bridged_call(self.call.workflow_run_id)
            if (
                bridged is not None
                and bridged.ext_channel_id == self.call.ext_channel_id
            ):
                self.answered = True
                callbacks, self._answer_callbacks = self._answer_callbacks, []
                for callback in callbacks:
                    callback()
        return self.answered

    async def wait_until_answered(
        self,
        should_stop: Callable[[], bool],
        *,
        timeout: float = RING_TIMEOUT_SECONDS,
    ) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            if should_stop():
                return False
            if await self.was_answered():
                return True
            await asyncio.sleep(_RING_POLL_SECONDS)
        return False

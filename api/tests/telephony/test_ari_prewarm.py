"""Outbound ARI calls set their media and agent up while the phone rings."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from api.enums import TelephonyCallStatus
from api.services.telephony import ari_manager
from api.services.telephony.providers.ari import channel_registry, prewarm
from api.services.telephony.providers.ari import provider as provider_module

RUN_ID = 123
WORKFLOW_ID = 42
ORG_ID = 1


class FakeRedis:
    def __init__(self):
        self.data: dict[str, str] = {}

    async def set(self, key, value, *, ex=None):
        self.data[key] = value

    async def get(self, key):
        return self.data.get(key)

    async def exists(self, key):
        return int(key in self.data)

    async def getdel(self, key):
        return self.data.pop(key, None)

    async def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)

    @asynccontextmanager
    async def pipeline(self, transaction=True):
        ops = []
        pipe = SimpleNamespace(
            set=lambda key, value, ex=None: ops.append((key, value)),
            execute=AsyncMock(
                side_effect=lambda: [self.data.__setitem__(k, v) for k, v in ops]
            ),
        )
        yield pipe


@pytest.fixture
def redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(prewarm, "_redis_client", fake)
    monkeypatch.setattr(channel_registry, "_redis_client", fake)
    return fake


def mapped(channel_id):
    return prewarm._redis_client.data.get(
        f"{channel_registry.CHANNEL_KEY_PREFIX}{channel_id}"
    )


def ringing_call(caller="dograh-call-1", ext="dograh-ext-1"):
    return prewarm.PrewarmedCall(caller, ext, str(RUN_ID))


# --- Origination ---------------------------------------------------------


def make_provider(monkeypatch, session):
    monkeypatch.setattr(
        provider_module.aiohttp, "ClientSession", MagicMock(return_value=session)
    )
    return provider_module.ARIProvider(
        {
            "ari_endpoint": "http://asterisk.test:8088",
            "app_name": "dograh",
            "app_password": "secret",
            "stasis_app_name": "dograh-config-10",
            "ws_client_name": "dograh_ws",
        }
    )


def response(status, body):
    return SimpleNamespace(status=status, text=AsyncMock(return_value=body))


async def originate_with(provider, **kwargs):
    result = await provider.initiate_call(
        "1001",
        "",
        workflow_run_id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        organization_id=ORG_ID,
        **kwargs,
    )
    await asyncio.gather(*list(provider_module._background_tasks))
    return result


@pytest.mark.asyncio
async def test_originate_sets_up_media_while_ringing(monkeypatch, redis):
    monkeypatch.setenv("ARI_PREWARM_ON_RING", "true")
    session = MagicMock()
    session.__aenter__.return_value = session
    posts = []

    @asynccontextmanager
    async def post(url, *, params, auth):
        posts.append((url, params))
        if url.endswith("/channels"):
            # The ringing state exists before Asterisk can answer or destroy.
            call = await prewarm.for_caller(params["channelId"])
            assert call is not None and call.workflow_run_id == str(RUN_ID)
            yield response(200, json.dumps({"id": params["channelId"]}))
        else:
            yield response(200, json.dumps({"id": params["channelId"]}))

    session.post.side_effect = post
    provider = make_provider(monkeypatch, session)

    result = await originate_with(provider)

    assert [url for url, _ in posts] == [
        "http://asterisk.test:8088/ari/channels",
        "http://asterisk.test:8088/ari/channels/externalMedia",
    ]
    call = await prewarm.for_run(RUN_ID)
    assert call.caller_channel_id == result.call_id
    media = posts[1][1]
    assert media["channelId"] == call.ext_channel_id
    assert media["external_host"] == "dograh_ws"
    assert f"prewarm={call.ext_channel_id}" in media["transport_data"]
    assert f"workflow_run_id={RUN_ID}" in media["transport_data"]
    assert redis.data[f"{prewarm.EXT_CHANNEL_KEY_PREFIX}{call.ext_channel_id}"]
    assert mapped(call.ext_channel_id) == str(RUN_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("media_status", [500, "wrong-id"])
async def test_media_failure_falls_back_to_setup_on_answer(
    monkeypatch, redis, media_status
):
    monkeypatch.setenv("ARI_PREWARM_ON_RING", "true")
    session = MagicMock()
    session.__aenter__.return_value = session

    @asynccontextmanager
    async def post(url, *, params, auth):
        if url.endswith("/channels"):
            yield response(200, json.dumps({"id": params["channelId"]}))
        elif media_status == "wrong-id":
            yield response(200, json.dumps({"id": "something-else"}))
        else:
            yield response(media_status, "boom")

    session.post.side_effect = post
    provider = make_provider(monkeypatch, session)

    result = await originate_with(provider)

    assert await prewarm.for_run(RUN_ID) is None
    assert await prewarm.for_caller(result.call_id) is None


@pytest.mark.asyncio
async def test_originate_error_drops_the_ringing_state(monkeypatch, redis):
    monkeypatch.setenv("ARI_PREWARM_ON_RING", "true")
    session = MagicMock()
    session.__aenter__.return_value = session
    seen = {}

    @asynccontextmanager
    async def post(url, *, params, auth):
        seen["caller"] = params["channelId"]
        raise ConnectionError("asterisk unreachable")
        yield  # pragma: no cover

    session.post.side_effect = post
    provider = make_provider(monkeypatch, session)

    with pytest.raises(ConnectionError):
        await originate_with(provider)

    assert await prewarm.for_caller(seen["caller"]) is None
    assert await prewarm.for_run(RUN_ID) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag,kwargs",
    [("", {}), ("true", {"organization_id": None})],
)
async def test_without_the_flag_or_routing_nothing_is_set_up_while_ringing(
    monkeypatch, redis, flag, kwargs
):
    monkeypatch.setenv("ARI_PREWARM_ON_RING", flag)
    session = MagicMock()
    session.__aenter__.return_value = session
    urls = []

    @asynccontextmanager
    async def post(url, *, params, auth):
        urls.append(url)
        yield response(200, json.dumps({"id": params["channelId"]}))

    session.post.side_effect = post
    provider = make_provider(monkeypatch, session)
    result = await provider.initiate_call(
        "1001",
        "",
        workflow_run_id=RUN_ID,
        workflow_id=WORKFLOW_ID,
        **({"organization_id": ORG_ID} | kwargs),
    )

    assert urls == ["http://asterisk.test:8088/ari/channels"]
    assert await prewarm.for_caller(result.call_id) is None


def test_stored_ari_configuration_reaches_the_provider_with_its_ws_client():
    from api.services.telephony.providers.ari import _config_loader

    config = _config_loader(
        {
            "ari_endpoint": "http://asterisk.test:8088",
            "app_name": "dograh",
            "app_password": "secret",
            "ws_client_name": "dograh_ws",
        }
    )

    assert provider_module.ARIProvider(config).ws_client_name == "dograh_ws"


# --- Answer, no answer and lost media in the ARI manager -----------------


@pytest.fixture
def connection(monkeypatch, redis):
    monkeypatch.setenv("ARI_PREWARM_ON_RING", "true")
    conn = ari_manager.ARIConnection(
        organization_id=ORG_ID,
        telephony_configuration_id=10,
        ari_endpoint="http://asterisk.test:8088",
        app_name="dograh",
        app_password="secret",
        ws_client_name="dograh_ws",
    )
    conn._redis_client = redis
    conn._create_bridge_and_add_channels = AsyncMock(return_value="bridge-1")
    conn._delete_channel = AsyncMock()
    conn._handle_stasis_start = AsyncMock()
    conn._get_transfer_id_for_channel = AsyncMock(return_value=None)
    db = SimpleNamespace(update_workflow_run=AsyncMock())
    monkeypatch.setattr(ari_manager, "db_client", db)
    conn.db = db
    return conn


async def register_ringing(call):
    await prewarm.register(call)
    await channel_registry.register_channel(call.caller_channel_id, RUN_ID)
    await channel_registry.register_channel(call.ext_channel_id, RUN_ID)
    await (await prewarm._get_redis()).set(
        f"{prewarm.EXT_CHANNEL_KEY_PREFIX}{call.ext_channel_id}", "1"
    )


def stasis_start(channel_id, state="Up", args=None):
    return json.dumps(
        {
            "type": "StasisStart",
            "channel": {"id": channel_id, "state": state},
            "args": args or [],
        }
    )


CALLER_ARGS = [f"workflow_run_id={RUN_ID},workflow_id={WORKFLOW_ID}"]


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_answer_bridges_the_media_set_up_while_ringing(connection):
    call = ringing_call()
    await register_ringing(call)
    await connection._handle_event(stasis_start(call.ext_channel_id))
    await settle()
    assert await prewarm.bridged_call(RUN_ID) is None

    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()

    connection._create_bridge_and_add_channels.assert_awaited_once_with(
        [call.caller_channel_id, call.ext_channel_id]
    )
    connection._handle_stasis_start.assert_not_awaited()
    assert await prewarm.bridged_call(RUN_ID) == call
    assert await prewarm.for_run(RUN_ID) is None
    contexts = [
        c.kwargs["gathered_context"]
        for c in connection.db.update_workflow_run.await_args_list
    ]
    assert {
        "ext_channel_id": call.ext_channel_id,
        "call_id": call.caller_channel_id,
    } in contexts
    assert {"ext_channel_id": call.ext_channel_id, "bridge_id": "bridge-1"} in contexts


@pytest.mark.asyncio
async def test_answer_before_the_media_is_ready_bridges_when_it_arrives(connection):
    call = ringing_call()
    await register_ringing(call)

    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()
    connection._create_bridge_and_add_channels.assert_not_awaited()

    await connection._handle_event(stasis_start(call.ext_channel_id))
    await settle()

    connection._create_bridge_and_add_channels.assert_awaited_once()
    assert await prewarm.bridged_call(RUN_ID) == call


@pytest.mark.asyncio
async def test_media_that_never_arrives_is_replaced_on_answer(connection, monkeypatch):
    monkeypatch.setattr(ari_manager, "_PREWARM_BRIDGE_GRACE_SECONDS", 0)
    call = ringing_call()
    await register_ringing(call)

    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()

    connection._delete_channel.assert_awaited_once_with(call.ext_channel_id)
    connection._handle_stasis_start.assert_awaited_once_with(
        call.caller_channel_id, "Up", str(RUN_ID), str(WORKFLOW_ID)
    )
    assert await prewarm.for_run(RUN_ID) is None
    assert mapped(call.ext_channel_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause,status",
    [
        (18, TelephonyCallStatus.NO_ANSWER),
        (17, TelephonyCallStatus.BUSY),
        (16, TelephonyCallStatus.CANCELED),
    ],
)
async def test_unanswered_call_tears_its_media_down_and_keeps_its_outcome(
    connection, monkeypatch, cause, status
):
    call = ringing_call()
    await register_ringing(call)
    await connection._handle_event(stasis_start(call.ext_channel_id))
    run = SimpleNamespace(
        mode="ari",
        call_type="outbound",
        initial_context={"telephony_configuration_id": 10},
        gathered_context={"call_id": call.caller_channel_id},
        state="initialized",
        is_completed=False,
    )
    connection.db.get_workflow_run = AsyncMock(return_value=run)
    process_status = AsyncMock()
    monkeypatch.setattr(ari_manager, "_process_status_update", process_status)

    await connection._release_destroyed_channel(
        call.caller_channel_id, cause, "gone", entered_stasis=False
    )

    connection._delete_channel.assert_awaited_once_with(call.ext_channel_id)
    assert await prewarm.for_run(RUN_ID) is None
    assert mapped(call.ext_channel_id) is None
    process_status.assert_awaited_once()
    assert process_status.await_args.args[1].status == status


@pytest.mark.asyncio
async def test_media_lost_while_ringing_does_not_hang_up_the_caller(
    connection, monkeypatch
):
    call = ringing_call()
    await register_ringing(call)
    unregister = AsyncMock()
    monkeypatch.setattr(
        ari_manager.call_concurrency, "unregister_active_call", unregister
    )

    await connection._handle_stasis_end(call.ext_channel_id, str(RUN_ID))

    connection._delete_channel.assert_not_awaited()
    unregister.assert_not_awaited()
    assert await prewarm.for_caller(call.caller_channel_id) is None
    assert mapped(call.caller_channel_id) == str(RUN_ID)


# --- The pipeline side -----------------------------------------------------


@pytest.mark.asyncio
async def test_the_recorded_ringing_state_decides_even_with_the_flag_off_here(
    connection, monkeypatch
):
    # The originating process set the call up while ringing; this process must
    # follow it even if its own setting differs, or the call would get two media.
    call = ringing_call()
    await register_ringing(call)
    await connection._handle_event(stasis_start(call.ext_channel_id))
    monkeypatch.setenv("ARI_PREWARM_ON_RING", "false")

    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()

    connection._handle_stasis_start.assert_not_awaited()
    connection._create_bridge_and_add_channels.assert_awaited_once()


@pytest.mark.asyncio
async def test_without_ringing_state_the_answer_sets_media_up_as_before(connection):
    await connection._handle_event(stasis_start("dograh-call-9", args=CALLER_ARGS))
    await settle()

    connection._handle_stasis_start.assert_awaited_once_with(
        "dograh-call-9", "Up", str(RUN_ID), str(WORKFLOW_ID)
    )


@pytest.mark.asyncio
async def test_caller_gone_during_the_grace_gets_no_new_media(connection, monkeypatch):
    monkeypatch.setattr(ari_manager, "_PREWARM_BRIDGE_GRACE_SECONDS", 0.05)
    call = ringing_call()
    await register_ringing(call)
    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()
    connection._stasis_channels.discard(call.caller_channel_id)
    await asyncio.sleep(0.1)

    connection._delete_channel.assert_awaited_once_with(call.ext_channel_id)
    connection._handle_stasis_start.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_bridge_sets_media_up_again(connection):
    connection._create_bridge_and_add_channels.return_value = None
    call = ringing_call()
    await register_ringing(call)
    await connection._handle_event(stasis_start(call.ext_channel_id))

    await connection._handle_event(
        stasis_start(call.caller_channel_id, args=CALLER_ARGS)
    )
    await settle()

    assert await prewarm.bridged_call(RUN_ID) is None
    connection._delete_channel.assert_awaited_once_with(call.ext_channel_id)
    connection._handle_stasis_start.assert_awaited_once_with(
        call.caller_channel_id, "Up", str(RUN_ID), str(WORKFLOW_ID)
    )


@pytest.mark.asyncio
async def test_ringing_media_destroyed_keeps_the_call_slot(connection, monkeypatch):
    call = ringing_call()
    await register_ringing(call)
    release = AsyncMock()
    monkeypatch.setattr(
        ari_manager.call_concurrency, "release_workflow_run_slot", release
    )
    connection.db.get_workflow_run = AsyncMock()

    await connection._release_destroyed_channel(
        call.ext_channel_id, 16, "Normal Clearing", entered_stasis=True
    )

    release.assert_not_awaited()
    connection.db.get_workflow_run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [False, True])
async def test_media_pipeline_releases_the_slot_only_once_answered(
    monkeypatch, answered
):
    from api.services.pipecat import run_pipeline

    monkeypatch.setattr(run_pipeline, "_run_pipeline_telephony_impl", AsyncMock())
    unregister = AsyncMock()
    monkeypatch.setattr(
        run_pipeline.call_concurrency, "unregister_active_call", unregister
    )
    gate = prewarm.RingGate(ringing_call())
    gate.answered = answered

    await run_pipeline.run_pipeline_telephony(
        SimpleNamespace(),
        provider_name="ari",
        workflow_id=WORKFLOW_ID,
        workflow_run_id=RUN_ID,
        organization_id=ORG_ID,
        call_id="dograh-call-1",
        transport_kwargs={},
        ring_gate=gate,
    )

    assert unregister.await_count == (1 if answered else 0)


@pytest.mark.asyncio
async def test_ring_gate_opens_only_for_its_own_media(redis):
    stale = prewarm.RingGate(ringing_call(ext="dograh-ext-old"))
    current = prewarm.RingGate(ringing_call(ext="dograh-ext-new"))
    waiter = asyncio.create_task(current.wait_until_answered(lambda: False, timeout=2))
    await asyncio.sleep(0.06)
    assert not waiter.done()

    await prewarm.mark_bridged(current.call)

    assert await asyncio.wait_for(waiter, 1)
    assert current.answered
    assert not await stale.wait_until_answered(lambda: False, timeout=0.1)
    assert not await stale.was_answered()


@pytest.mark.asyncio
async def test_ring_gate_stops_when_the_call_ends(redis):
    gate = prewarm.RingGate(ringing_call())
    assert not await gate.wait_until_answered(lambda: True, timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["ringing", "bridged", "superseded"])
async def test_media_websocket_runs_the_pipeline_behind_a_ring_gate(
    monkeypatch, redis, state
):
    call = ringing_call()
    if state == "ringing":
        await prewarm.register(call)
    elif state == "bridged":
        await prewarm.mark_bridged(call)
    else:
        await prewarm.register(ringing_call(ext="dograh-ext-replacement"))
    run_pipeline = AsyncMock()
    monkeypatch.setattr(
        "api.services.pipecat.run_pipeline.run_pipeline_telephony", run_pipeline
    )
    websocket = SimpleNamespace(
        query_params={prewarm.PREWARM_QUERY_PARAM: call.ext_channel_id},
        close=AsyncMock(),
    )
    provider = provider_module.ARIProvider({"ari_endpoint": "http://a.test:8088"})

    await provider.handle_websocket(websocket, WORKFLOW_ID, ORG_ID, RUN_ID)

    if state == "superseded":
        websocket.close.assert_awaited_once()
        run_pipeline.assert_not_awaited()
        return
    websocket.close.assert_not_awaited()
    kwargs = run_pipeline.await_args.kwargs
    assert kwargs["call_id"] == call.caller_channel_id
    gate = kwargs["ring_gate"]
    assert gate.call == call
    assert kwargs["transport_kwargs"] == {
        "channel_id": call.caller_channel_id,
        "ring_gate": gate,
    }


@pytest.mark.asyncio
async def test_media_set_up_while_ringing_hangs_up_the_caller_only_once_answered(
    monkeypatch, redis
):
    from api.services.telephony.providers.ari import transport as ari_transport

    monkeypatch.setattr(
        ari_transport,
        "load_credentials_for_transport",
        AsyncMock(
            return_value={
                "ari_endpoint": "http://a.test:8088",
                "app_name": "dograh",
                "app_password": "secret",
            }
        ),
    )
    monkeypatch.setattr(
        ari_transport, "build_audio_out_mixer", AsyncMock(return_value=None)
    )
    created = {}

    def transport(*, websocket, params):
        created["serializer"] = params.serializer
        return SimpleNamespace()

    monkeypatch.setattr(ari_transport, "FastAPIWebsocketTransport", transport)
    call = ringing_call()
    gate = prewarm.RingGate(call)
    audio = SimpleNamespace(
        transport_in_sample_rate=8000,
        pipeline_sample_rate=16000,
        transport_out_sample_rate=8000,
    )

    await ari_transport.create_transport(
        SimpleNamespace(),
        RUN_ID,
        audio,
        ORG_ID,
        channel_id=call.caller_channel_id,
        ring_gate=gate,
    )
    params = created["serializer"]._params
    assert params.auto_hang_up is False

    await prewarm.mark_bridged(call)
    assert await gate.was_answered()
    assert params.auto_hang_up is True

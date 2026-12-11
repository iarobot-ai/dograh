"""Hanging up a ringing or connected phone call through its workflow run."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.enums import TelephonyCallStatus
from api.routes.workflow import router
from api.services.auth.depends import get_user
from api.services.telephony import ari_manager
from api.services.telephony.providers.ari import provider as provider_module

ORG_ID = 11
WORKFLOW_ID = 4
RUN_ID = 321
CHANNEL_ID = "dograh-call-abc"


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_user] = lambda: SimpleNamespace(
        id=1, selected_organization_id=ORG_ID
    )
    return TestClient(app)


def _run(**overrides) -> SimpleNamespace:
    values = {
        "id": RUN_ID,
        "workflow_id": WORKFLOW_ID,
        "mode": "ari",
        "is_completed": False,
        "gathered_context": {"call_id": CHANNEL_ID},
        "initial_context": {"telephony_configuration_id": 10},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _hangup(run, provider=None):
    provider = provider or SimpleNamespace(
        hangup_channel=AsyncMock(return_value="hung_up")
    )
    resolve = AsyncMock(return_value=provider)
    with (
        patch("api.routes.workflow.db_client") as db,
        patch("api.routes.workflow.get_telephony_provider_for_run", resolve),
    ):
        db.get_workflow_run = AsyncMock(return_value=run)
        response = _client().post(f"/workflow/{WORKFLOW_ID}/runs/{RUN_ID}/hangup")
    return response, provider, resolve, db


def test_live_call_hangs_up_its_channel():
    response, provider, resolve, db = _hangup(_run())

    assert response.status_code == 200
    assert response.json() == {"workflow_run_id": RUN_ID, "status": "hangup_requested"}
    db.get_workflow_run.assert_awaited_once_with(RUN_ID, organization_id=ORG_ID)
    resolve.assert_awaited_once()
    provider.hangup_channel.assert_awaited_once_with(CHANNEL_ID)


def test_finished_run_answers_without_touching_the_provider():
    response, provider, resolve, _ = _hangup(_run(is_completed=True))

    assert response.status_code == 200
    assert response.json() == {"workflow_run_id": RUN_ID, "status": "already_ended"}
    resolve.assert_not_awaited()
    provider.hangup_channel.assert_not_awaited()


@pytest.mark.parametrize("run", [None, _run(workflow_id=99)])
def test_unknown_run_or_other_workflow_is_not_found(run):
    response, provider, _, _ = _hangup(run)

    assert response.status_code == 404
    provider.hangup_channel.assert_not_awaited()


@pytest.mark.parametrize(
    ("run", "detail"),
    [
        (_run(mode="twilio"), "Hanging up is only supported for ARI calls"),
        (_run(gathered_context={}), "The call has not started yet"),
        (_run(gathered_context=None), "The call has not started yet"),
    ],
)
def test_run_without_an_ari_channel_is_a_conflict(run, detail):
    response, provider, _, _ = _hangup(run)

    assert response.status_code == 409
    assert response.json()["detail"] == detail
    provider.hangup_channel.assert_not_awaited()


def test_channel_already_gone_means_the_call_ended_on_its_own():
    # The call just ended and its run is still finishing (is_completed false).
    provider = SimpleNamespace(hangup_channel=AsyncMock(return_value="gone"))
    response, _, _, _ = _hangup(_run(), provider)

    assert response.status_code == 200
    assert response.json() == {"workflow_run_id": RUN_ID, "status": "already_ended"}


def test_failed_hangup_is_reported():
    provider = SimpleNamespace(hangup_channel=AsyncMock(return_value="failed"))
    response, _, _, _ = _hangup(_run(), provider)

    assert response.status_code == 502


@pytest.fixture
def ari_provider(monkeypatch):
    provider = provider_module.ARIProvider(
        {
            "ari_endpoint": "http://asterisk.test:8088",
            "app_name": "dograh",
            "app_password": "secret",
        }
    )
    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(
        provider_module.aiohttp, "ClientSession", MagicMock(return_value=session)
    )
    return SimpleNamespace(provider=provider, session=session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "result"), [(204, "hung_up"), (404, "gone"), (500, "failed")]
)
async def test_hangup_channel_says_what_happened_to_the_channel(
    ari_provider, status, result
):
    calls = []

    @asynccontextmanager
    async def delete(url, *, params, auth):
        calls.append((url, params))
        yield SimpleNamespace(status=status, text=AsyncMock(return_value="error"))

    ari_provider.session.delete.side_effect = delete

    assert await ari_provider.provider.hangup_channel(CHANNEL_ID) == result
    assert calls == [
        (
            f"http://asterisk.test:8088/ari/channels/{CHANNEL_ID}",
            {"reason_code": "normal"},
        )
    ]


@pytest.mark.asyncio
async def test_hanging_up_while_ringing_finalizes_the_run_as_canceled(monkeypatch):
    connection = ari_manager.ARIConnection(
        organization_id=1,
        telephony_configuration_id=10,
        ari_endpoint="http://asterisk.test:8088",
        app_name="dograh",
        app_password="secret",
    )
    monkeypatch.setattr(
        connection, "_get_channel_run", AsyncMock(return_value=str(RUN_ID))
    )
    monkeypatch.setattr(connection, "_delete_channel_run", AsyncMock())
    run = SimpleNamespace(
        mode="ari",
        call_type="outbound",
        initial_context={"telephony_configuration_id": 10},
        gathered_context={"call_id": CHANNEL_ID},
        state="initialized",
        is_completed=False,
    )
    monkeypatch.setattr(
        ari_manager,
        "db_client",
        SimpleNamespace(get_workflow_run=AsyncMock(return_value=run)),
    )
    process_status = AsyncMock()
    monkeypatch.setattr(ari_manager, "_process_status_update", process_status)

    # What Asterisk sends after DELETE /channels/{id} with reason_code=normal.
    await connection._release_destroyed_channel(
        CHANNEL_ID, 16, "Normal Clearing", entered_stasis=False
    )

    process_status.assert_awaited_once()
    run_id, update = process_status.await_args.args
    assert run_id == RUN_ID
    assert update.status == TelephonyCallStatus.CANCELED
    assert json.loads(json.dumps(update.extra)) == {
        "ari_cause": 16,
        "ari_cause_txt": "Normal Clearing",
    }

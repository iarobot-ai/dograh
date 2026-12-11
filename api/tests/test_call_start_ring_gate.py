"""A call set up while the phone rings speaks only once it is answered."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.utils.enums import EndTaskReason

from api.services.pipecat import event_handlers
from api.services.pipecat.event_handlers import register_event_handlers
from api.services.pipecat.termination_funnel_processor import TerminationFunnelProcessor
from api.services.workflow.pipecat_engine import PipecatEngine


class EventSource:
    def __init__(self):
        self.handlers = {}

    def event_handler(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register


class FakeGate:
    def __init__(self):
        self.answer = asyncio.Event()
        self.stop_seen = asyncio.Event()
        self.answered = False
        self.give_up = False

    async def wait_until_answered(self, should_stop):
        while not self.answer.is_set():
            if self.give_up or should_stop():
                self.stop_seen.set()
                return False
            await asyncio.sleep(0.01)
        self.answered = True
        return True

    async def was_answered(self):
        return self.answered


class RingingCall:
    def __init__(self, monkeypatch):
        self.gate = FakeGate()
        self.task, self.transport = EventSource(), EventSource()
        self.engine = PipecatEngine(workflow=None, call_context_vars={})
        self.engine.active_agent.workflow = SimpleNamespace(
            start_node_id="start", nodes={}
        )
        self.engine.set_node = AsyncMock()
        self.engine.queue_node_opening = AsyncMock()
        self.engine.call_monitor = Mock()
        self.engine.start_initial_agent = AsyncMock(return_value=True)
        self.engine.finalize_initial_agent = Mock()
        self.engine.is_call_disposed = Mock(return_value=False)
        self.engine.end_call_with_reason = AsyncMock()
        self.engine.cleanup = AsyncMock()
        self.capture = AsyncMock()
        monkeypatch.setattr(event_handlers, "_capture_call_event", self.capture)
        monkeypatch.setattr(
            event_handlers.db_client, "update_workflow_run", AsyncMock()
        )
        self.mark_running = AsyncMock(return_value=True)
        monkeypatch.setattr(
            event_handlers.db_client, "mark_workflow_run_running", self.mark_running
        )
        self.recording = SimpleNamespace(
            start_recording=AsyncMock(), stop_recording=AsyncMock()
        )
        register_event_handlers(
            task=self.task,
            transport=self.transport,
            workflow_run_id=1,
            engine=self.engine,
            audio_buffer=self.recording,
            in_memory_logs_buffer=SimpleNamespace(),
            transcript_log_coordinator=SimpleNamespace(),
            pipeline_metrics_aggregator=SimpleNamespace(),
            termination_funnel=TerminationFunnelProcessor(),
            audio_config=SimpleNamespace(pipeline_sample_rate=16000),
            pre_call_fetch_task=None,
            workflow_run=SimpleNamespace(id=1),
            organization_id=7,
            run_model_configuration="config",
            ring_gate=self.gate,
        )

    async def connect(self) -> asyncio.Task:
        await self.task.handlers["on_pipeline_started"](self.task, None)
        return asyncio.create_task(
            self.transport.handlers["on_client_connected"](self.transport, None)
        )


async def until(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


@pytest.mark.asyncio
async def test_agent_is_ready_while_ringing_and_speaks_on_answer(monkeypatch):
    call = RingingCall(monkeypatch)
    connected = await call.connect()
    try:
        await until(lambda: call.engine.set_node.await_count == 1)
        await asyncio.sleep(0.05)
        # Ready, but nothing of the call has started.
        call.engine.start_initial_agent.assert_awaited_once()
        call.engine.queue_node_opening.assert_not_awaited()
        call.recording.start_recording.assert_not_awaited()
        call.mark_running.assert_not_awaited()
        assert call.engine.opening.deadline.armed_at is None
        call.capture.assert_not_awaited()

        answered_at = asyncio.get_running_loop().time()
        call.gate.answer.set()
        await asyncio.wait_for(connected, 1)
    finally:
        connected.cancel()
    call.mark_running.assert_awaited_once_with(1, 7)
    call.recording.start_recording.assert_awaited_once()
    # The opening window counts from the answer, not from when media connected.
    assert call.engine.opening.deadline.armed_at >= answered_at
    call.engine.queue_node_opening.assert_awaited_once()
    call.engine.end_call_with_reason.assert_not_awaited()


@pytest.mark.asyncio
async def test_unanswered_call_ends_without_an_outcome_of_its_own(monkeypatch):
    call = RingingCall(monkeypatch)
    connected = await call.connect()
    await until(lambda: call.engine.set_node.await_count == 1)
    call.gate.give_up = True
    await asyncio.wait_for(connected, 1)

    assert call.engine.never_connected
    call.engine.end_call_with_reason.assert_awaited_once_with(
        EndTaskReason.USER_HANGUP.value, abort_immediately=True
    )
    call.engine.queue_node_opening.assert_not_awaited()
    call.mark_running.assert_not_awaited()
    call.recording.start_recording.assert_not_awaited()

    finished = call.task.handlers["on_pipeline_finished"]
    await finished(call.task, None)
    call.engine.cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_hangup_while_ringing_leaves_the_outcome_to_the_unanswered_path(
    monkeypatch,
):
    call = RingingCall(monkeypatch)
    connected = await call.connect()
    await until(lambda: call.engine.set_node.await_count == 1)
    call.engine.is_call_disposed.return_value = True
    await asyncio.wait_for(connected, 1)

    call.engine.end_call_with_reason.assert_not_awaited()
    call.engine.queue_node_opening.assert_not_awaited()
    call.mark_running.assert_not_awaited()

"""A realtime agent must not stay silent after the caller talks over its greeting."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import LLMMessagesAppendFrame, OutputAudioRawFrame

from api.services.pipecat.speech_playback import PlaybackOutcome
from api.services.workflow.pipecat_engine import (
    PipecatEngine,
    _greeting_recovery_seconds,
)

RECOVERY = 0.2


@pytest.fixture
def engine(three_node_workflow_no_variable_extraction, monkeypatch):
    monkeypatch.setattr(
        "api.services.workflow.pipecat_engine.GREETING_RECOVERY_SECONDS", RECOVERY
    )
    workflow = three_node_workflow_no_variable_extraction
    engine = PipecatEngine(
        task=SimpleNamespace(queue_frame=AsyncMock()),
        workflow=workflow,
        call_context_vars={},
        is_realtime=True,
    )
    engine.active_agent.current_node = workflow.nodes["start"]
    engine.call_monitor.user_aggregator = SimpleNamespace(
        push_frame=AsyncMock(),
        user_turn_controller=SimpleNamespace(has_active_user_turn=False),
    )
    return engine


def agent_audio(engine):
    engine.speech_playback.after_output(
        None, OutputAudioRawFrame(audio=b"\1\0" * 160, sample_rate=8000, num_channels=1)
    )


def interrupt_greeting(engine):
    """The caller's "¿Hola?" cuts the greeting right after it starts."""
    greeting = engine.speech_playback.create(greeting=True)
    greeting.finish(PlaybackOutcome.INTERRUPTED)
    return engine._greeting_recovery_task


def pushed_prompts(engine):
    push = engine.call_monitor.user_aggregator.push_frame
    return [
        call.args[0]
        for call in push.await_args_list
        if isinstance(call.args[0], LLMMessagesAppendFrame)
    ]


@pytest.mark.asyncio
async def test_silent_agent_is_asked_to_reply_after_an_interrupted_greeting(engine):
    task = interrupt_greeting(engine)
    assert task is not None

    await asyncio.wait_for(task, timeout=2)

    [prompt] = pushed_prompts(engine)
    assert prompt.run_llm is True
    assert "spoke over your greeting" in prompt.messages[0]["content"]


@pytest.mark.asyncio
async def test_agent_that_replies_is_left_alone(engine, monkeypatch):
    monkeypatch.setattr(
        "api.services.workflow.pipecat_engine.GREETING_RECOVERY_SECONDS", 1.0
    )
    task = interrupt_greeting(engine)
    # Past the greeting's own tail, which must not count as a reply.
    await asyncio.sleep(0.6)
    agent_audio(engine)

    await asyncio.wait_for(task, timeout=2)

    assert pushed_prompts(engine) == []


@pytest.mark.asyncio
async def test_caller_still_talking_postpones_the_prompt(engine):
    controller = engine.call_monitor.user_aggregator.user_turn_controller
    controller.has_active_user_turn = True
    task = interrupt_greeting(engine)
    started = asyncio.get_running_loop().time()

    await asyncio.sleep(0.4)
    assert pushed_prompts(engine) == []
    controller.has_active_user_turn = False
    await asyncio.wait_for(task, timeout=2)

    assert len(pushed_prompts(engine)) == 1
    # The quiet window restarts when the caller stops (polled every 0.1 s).
    assert asyncio.get_running_loop().time() - started >= 0.4 + RECOVERY - 0.1


@pytest.mark.asyncio
async def test_model_already_answering_postpones_the_prompt(engine):
    engine.active_agent.llm = SimpleNamespace(_bot_is_responding=True)
    task = interrupt_greeting(engine)

    await asyncio.sleep(0.4)
    assert pushed_prompts(engine) == []
    agent_audio(engine)
    await asyncio.wait_for(task, timeout=2)

    assert pushed_prompts(engine) == []


@pytest.mark.asyncio
async def test_ending_call_cancels_the_recovery(engine):
    task = interrupt_greeting(engine)
    engine._mute_pipeline = True

    await asyncio.wait_for(task, timeout=2)

    assert pushed_prompts(engine) == []


@pytest.mark.asyncio
async def test_played_greeting_starts_no_recovery(engine):
    greeting = engine.speech_playback.create(greeting=True)
    greeting.has_output = True
    greeting.finish(PlaybackOutcome.PLAYED)

    assert engine._greeting_recovery_task is None


@pytest.mark.asyncio
async def test_cascaded_pipelines_start_no_recovery(engine):
    engine._is_realtime = False

    assert interrupt_greeting(engine) is None


@pytest.mark.parametrize(
    "raw, expected", [("", 2.5), ("1", 1.0), ("0", 0.0), ("-1", 2.5), ("x", 2.5)]
)
def test_greeting_recovery_reads_env(monkeypatch, raw, expected):
    monkeypatch.setenv("GREETING_RECOVERY_SECONDS", raw)
    assert _greeting_recovery_seconds() == expected

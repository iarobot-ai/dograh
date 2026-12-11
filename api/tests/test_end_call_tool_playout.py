"""The end-call tool hangs up only after the agent's last words reach the caller."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import OutputAudioRawFrame

from api.enums import ToolCategory
from api.services.pipecat.speech_playback import PlaybackOutcome
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_custom_tools import CustomToolManager


def end_call_tool(messages):
    return SimpleNamespace(
        tool_uuid="end-call-uuid",
        name="End Call",
        description="End the current call",
        category=ToolCategory.END_CALL.value,
        definition={
            "schema_version": 1,
            "type": "end_call",
            "messages": messages,
            "config": {},
        },
    )


async def run_handler(messages, speech):
    order = []
    engine = SimpleNamespace(
        _gathered_context={},
        wait_for_agent_audio_to_reach_caller=AsyncMock(
            side_effect=lambda: order.append("played")
        ),
        end_call_with_reason=AsyncMock(
            side_effect=lambda *a, **k: order.append("hangup")
        ),
    )
    manager = CustomToolManager.__new__(CustomToolManager)
    manager._engine = engine
    manager._play_tool_message = AsyncMock(return_value=speech)
    handler = manager._create_end_call_handler(end_call_tool(messages), "end_call")
    await handler(SimpleNamespace(arguments={}, result_callback=AsyncMock()))
    return order


@pytest.mark.asyncio
async def test_goodbye_said_before_the_tool_plays_before_the_hangup():
    # A realtime model says goodbye and then calls the tool, with no message.
    assert await run_handler([], None) == ["played", "hangup"]


@pytest.mark.asyncio
async def test_tool_message_plays_before_the_hangup():
    speech = SimpleNamespace(outcome=None, wait=AsyncMock())
    messages = [{"event": "start", "type": "text", "text": "Chau"}]

    assert await run_handler(messages, speech) == ["played", "hangup"]
    speech.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_tool_message_still_waits_for_earlier_speech():
    speech = SimpleNamespace(outcome=PlaybackOutcome.FAILED, wait=AsyncMock())
    messages = [{"event": "start", "type": "text", "text": "Chau"}]

    assert await run_handler(messages, speech) == ["played", "hangup"]


@pytest.mark.asyncio
async def test_wait_covers_the_audio_still_playing_and_the_tail(
    three_node_workflow_no_variable_extraction, monkeypatch
):
    monkeypatch.setattr(
        "api.services.workflow.pipecat_engine.END_NODE_PLAYOUT_TAIL_SECONDS", 0.3
    )
    engine = PipecatEngine(
        task=SimpleNamespace(queue_frame=AsyncMock()),
        workflow=three_node_workflow_no_variable_extraction,
        call_context_vars={},
    )

    def agent_audio():
        engine.speech_playback.after_output(
            None,
            OutputAudioRawFrame(audio=b"\1\0" * 160, sample_rate=8000, num_channels=1),
        )

    agent_audio()
    waiting = asyncio.create_task(engine.wait_for_agent_audio_to_reach_caller())
    for _ in range(3):
        await asyncio.sleep(0.1)
        agent_audio()
        assert not waiting.done()
    last_audio = asyncio.get_running_loop().time()

    await asyncio.wait_for(waiting, timeout=2)

    assert asyncio.get_running_loop().time() - last_audio >= 0.4

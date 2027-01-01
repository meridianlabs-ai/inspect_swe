"""Conversion of Claude Code session events to Inspect events."""

from typing import Any

import pytest
from inspect_ai.event import Event, ModelEvent
from inspect_swe._claude_code._events import claude_code_events, process_parsed_events
from inspect_swe._claude_code._events.extraction import sum_scout_tokens
from inspect_swe._claude_code._events.models import (
    consolidate_assistant_events,
    parse_events,
)
from inspect_swe._claude_code._events.tree import (
    build_event_tree,
    flatten_tree_chronological,
)

USAGE = {
    "input_tokens": 2,
    "output_tokens": 226,
    "cache_read_input_tokens": 43004,
    "cache_creation_input_tokens": 0,
}


def _assistant(
    uuid: str, parent: str, tool_id: str, usage: bool = True
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "model": "claude-opus-4-5",
        "id": "msg_1",
        "content": [
            {
                "type": "tool_use",
                "id": tool_id,
                "name": "Read",
                "input": {"file_path": f"{tool_id}.txt"},
            }
        ],
        "stop_reason": "tool_use",
    }
    if usage:
        message["usage"] = USAGE
    return {
        "type": "assistant",
        "uuid": uuid,
        "parentUuid": parent,
        "timestamp": "2026-11-11T18:51:40.000Z",
        "sessionId": "s1",
        "message": message,
    }


def _tool_result(uuid: str, parent: str, tool_id: str) -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "parentUuid": parent,
        "timestamp": "2026-11-11T18:51:41.000Z",
        "sessionId": "s1",
        "message": {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}
            ],
        },
    }


# One API response (msg_1) with two tool calls: Claude Code runs the first tool
# before the second tool_use has streamed, so the tool result splits the
# response's fragments, and each fragment carries the whole response's usage.
def _split_response(first_usage: bool = True) -> list[dict[str, Any]]:
    return [
        {
            "type": "user",
            "uuid": "u0",
            "parentUuid": None,
            "timestamp": "2026-11-11T18:51:39.000Z",
            "sessionId": "s1",
            "message": {"role": "user", "content": "Read a.txt and b.txt"},
        },
        _assistant("a1", "u0", "toolu_A", usage=first_usage),
        _tool_result("u1", "a1", "toolu_A"),
        _assistant("a2", "u1", "toolu_B"),
        _tool_result("u2", "a2", "toolu_B"),
    ]


async def _convert_batch(raw: list[dict[str, Any]]) -> list[Event]:
    events = consolidate_assistant_events(parse_events(raw))
    return [e async for e in process_parsed_events(events)]


async def _convert_stream(raw: list[dict[str, Any]]) -> list[Event]:
    return [e async for e in claude_code_events(raw)]


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
async def test_split_response_usage_counted_once(convert: Any) -> None:
    events = await convert(_split_response())

    model_events = [e for e in events if isinstance(e, ModelEvent)]
    # One model event per assistant line is kept ...
    assert len(model_events) == 2
    first, second = model_events
    assert first.output.usage is not None
    assert first.output.usage.total_tokens == sum(USAGE.values())
    # ... but the response's usage is only attached once.
    assert second.output.usage is None
    assert sum_scout_tokens(events) == sum(USAGE.values())


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
async def test_split_response_usage_kept_when_first_fragment_has_none(
    convert: Any,
) -> None:
    events = await convert(_split_response(first_usage=False))

    model_events = [e for e in events if isinstance(e, ModelEvent)]
    assert len(model_events) == 2
    first, second = model_events
    assert first.output.usage is None
    assert second.output.usage is not None
    assert sum_scout_tokens(events) == sum(USAGE.values())


def _queued_message(uuid: str, parent: str, prompt: Any) -> dict[str, Any]:
    """A message typed while Claude Code was working, as a session file stores it."""
    return {
        "type": "attachment",
        "uuid": uuid,
        "parentUuid": parent,
        "timestamp": "2026-11-11T18:51:42.000Z",
        "sessionId": "s1",
        "attachment": {
            "type": "queued_command",
            "prompt": prompt,
            "commandMode": "prompt",
        },
    }


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
@pytest.mark.parametrize(
    "prompt",
    [
        "Also run the tests.",
        [{"type": "text", "text": "Also run the tests."}],
    ],
    ids=["string", "blocks"],
)
async def test_message_sent_while_working_is_a_user_message(
    convert: Any, prompt: Any
) -> None:
    second = _assistant("a2", "q1", "t2")
    second["message"]["id"] = "msg_2"

    events = await convert(
        [
            _assistant("a1", "u0", "t1"),
            _tool_result("u1", "a1", "t1"),
            _queued_message("q1", "u1", prompt),
            second,
            _tool_result("u2", "a2", "t2"),
        ]
    )

    first_call, second_call = [e for e in events if isinstance(e, ModelEvent)]
    assert [m.role for m in first_call.input] == []
    assert [m.role for m in second_call.input] == ["assistant", "tool", "user"]
    assert second_call.input[-1].text == "Also run the tests."


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
async def test_other_attachments_are_not_messages(convert: Any) -> None:
    reminder = _queued_message("q1", "u1", "")
    reminder["attachment"] = {"type": "total_tokens_reminder", "used": 10}
    second = _assistant("a2", "q1", "t2")
    second["message"]["id"] = "msg_2"

    events = await convert(
        [
            _assistant("a1", "u0", "t1"),
            _tool_result("u1", "a1", "t1"),
            reminder,
            second,
        ]
    )

    second_call = [e for e in events if isinstance(e, ModelEvent)][-1]
    assert [m.role for m in second_call.input] == ["assistant", "tool"]


@pytest.mark.anyio
async def test_message_sent_while_working_keeps_parallel_tool_results_together() -> (
    None
):
    call = _assistant("a1", "u0", "t1")
    call["message"]["content"] += _assistant("a1", "u0", "t2")["message"]["content"]
    first = _tool_result("u1", "a1", "t1")
    second = _tool_result("u2", "a1", "t2")
    second["timestamp"] = "2026-11-11T18:51:41.500Z"
    # The attachment line hangs off the first of the two results, and is stamped
    # with when the message was typed rather than when it was delivered.
    queued = _queued_message("q1", "u1", "Also run the tests.")
    queued["timestamp"] = "2026-11-11T18:51:40.500Z"
    reply = _assistant("a2", "q1", "t3")
    reply["timestamp"] = "2026-11-11T18:51:43.000Z"
    reply["message"]["id"] = "msg_2"

    parsed = parse_events([call, first, second, queued, reply])
    ordered = flatten_tree_chronological(
        build_event_tree(consolidate_assistant_events(parsed))
    )

    assert [event.uuid for event in ordered] == ["a1", "u1", "q1-queued", "u2", "a2"]


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
async def test_message_sent_while_working_is_not_in_an_earlier_call(
    convert: Any,
) -> None:
    second = _assistant("a2", "u1", "t2")
    second["timestamp"] = "2026-11-11T18:51:46.000Z"
    second["message"]["id"] = "msg_2"
    result = _tool_result("u2", "a2", "t2")
    result["timestamp"] = "2026-11-11T18:51:47.000Z"
    # Typed before the second call went out, delivered after its tool result.
    # Its parent is another kind of attachment, which is not converted.
    queued = _queued_message("q1", "other-attachment", "Also run the tests.")
    queued["timestamp"] = "2026-11-11T18:51:45.000Z"
    third = _assistant("a3", "q1", "t3")
    third["timestamp"] = "2026-11-11T18:51:48.000Z"
    third["message"]["id"] = "msg_3"

    events = await convert(
        [
            _assistant("a1", "u0", "t1"),
            _tool_result("u1", "a1", "t1"),
            second,
            result,
            queued,
            third,
        ]
    )

    calls = [e for e in events if isinstance(e, ModelEvent)]
    assert [sum(m.role == "user" for m in call.input) for call in calls] == [0, 0, 1]


@pytest.mark.anyio
@pytest.mark.parametrize("convert", [_convert_batch, _convert_stream])
@pytest.mark.parametrize("prompt", [5, ["text"], {"text": "a"}, "", None])
async def test_unreadable_queued_message_does_not_stop_the_conversion(
    convert: Any, prompt: Any
) -> None:
    unreadable = _queued_message("q1", "u1", prompt)
    no_uuid = _queued_message("q2", "u1", "Also run the tests.")
    del no_uuid["uuid"]

    events = await convert(
        [
            _assistant("a1", "u0", "t1"),
            _tool_result("u1", "a1", "t1"),
            unreadable,
            no_uuid,
        ]
    )

    assert len([e for e in events if isinstance(e, ModelEvent)]) == 1

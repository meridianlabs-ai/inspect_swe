"""Unit tests for codex rollout → scout event conversion."""

import asyncio
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any

import pytest
from inspect_ai.event import (
    CompactionEvent,
    Event,
    InfoEvent,
    ModelEvent,
    SpanBeginEvent,
    SpanEndEvent,
    ToolEvent,
)
from inspect_ai.model import (
    ContentData,
    ContentImage,
    ContentReasoning,
    ContentText,
    ContentToolUse,
)
from inspect_ai.model._chat_message import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.model._generate_config import GenerateConfig
from inspect_ai.model._model_output import ModelOutput
from inspect_swe._codex_cli._events.detection import SUMMARY_PREFIX
from inspect_swe._codex_cli._events.rollout import (
    process_rollout_events,
    review_thread_ids,
)
from inspect_swe._codex_cli._events.rollout_extraction import (
    is_context_message,
    output_to_result,
    parse_arguments,
    reasoning_to_content,
    usage_from_token_info,
)
from inspect_swe._codex_cli._events.rollout_models import (
    ResponseReasoning,
    parse_rollout_events,
)


def _line(
    type_: str, payload: dict[str, Any], ts: str = "2026-08-01T10:00:00Z"
) -> dict[str, Any]:
    return {"timestamp": ts, "type": type_, "payload": payload}


def _user(text: str) -> dict[str, Any]:
    return _line(
        "response_item",
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    )


def _assistant(text: str) -> dict[str, Any]:
    return _line(
        "response_item",
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        },
    )


def _function_call(name: str, arguments: str, call_id: str) -> dict[str, Any]:
    return _line(
        "response_item",
        {
            "type": "function_call",
            "name": name,
            "arguments": arguments,
            "call_id": call_id,
        },
    )


def _call_output(call_id: str, output: Any) -> dict[str, Any]:
    return _line(
        "response_item",
        {"type": "function_call_output", "call_id": call_id, "output": output},
    )


def _turn_context(model: str = "gpt-5.1-codex") -> dict[str, Any]:
    return _line("turn_context", {"model": model, "cwd": "/x"})


def _convert(raw_lines: list[dict[str, Any]]) -> list[Event]:
    async def collect() -> list[Event]:
        events = parse_rollout_events(raw_lines)
        return [e async for e in process_rollout_events(events)]

    return asyncio.run(collect())


# ── model event grouping ─────────────────────────────────────────────────


def test_consecutive_assistant_items_become_one_model_event() -> None:
    """Reasoning + message + two tool calls = one model response."""
    scout_events = _convert(
        [
            _turn_context(),
            _user("do two things"),
            _line(
                "response_item",
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Planning"}],
                    "encrypted_content": "opaque",
                },
            ),
            _assistant("Doing both now."),
            _function_call("shell", '{"command": ["a"]}', "c1"),
            _function_call("shell", '{"command": ["b"]}', "c2"),
            _call_output("c1", "out a"),
            _call_output("c2", "out b"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert len(model_events) == 1
    message = model_events[0].output.choices[0].message
    assert message.tool_calls is not None and len(message.tool_calls) == 2
    assert [tc.id for tc in message.tool_calls] == ["c1", "c2"]
    assert isinstance(message.content, list)
    assert isinstance(message.content[0], ContentReasoning)
    assert isinstance(message.content[1], ContentText)
    assert model_events[0].output.choices[0].stop_reason == "tool_calls"
    assert model_events[0].model == "gpt-5.1-codex"

    # both tool spans emitted
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert [t.id for t in tool_events] == ["c1", "c2"]
    assert tool_events[0].result == "out a"


def test_model_event_input_accumulates_context() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("<environment_context>cwd: /x</environment_context>"),
            _user("real question"),
            _assistant("answer one"),
            _line("event_msg", {"type": "token_count", "info": None}),
            _user("second question"),
            _assistant("answer two"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert len(model_events) == 2
    # first call saw the injected context and the question
    assert [m.role for m in model_events[0].input] == ["system", "user"]
    # second call saw everything before it
    assert [m.role for m in model_events[1].input] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_injected_context_blocks_are_system_messages() -> None:
    agents_md = (
        "# AGENTS.md instructions for /x\n\n<INSTRUCTIONS>\nbe nice\n</INSTRUCTIONS>"
    )
    environment = "<environment_context>cwd: /x</environment_context>"
    scout_events = _convert(
        [
            _turn_context(),
            _user(agents_md),
            _user(environment),
            _user("real question"),
            _assistant("answer"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [(m.role, m.text) for m in model_events[0].input] == [
        ("system", agents_md),
        ("system", environment),
        ("user", "real question"),
    ]


def test_injected_context_in_replacement_history_is_a_system_message() -> None:
    environment = "<environment_context>cwd: /x</environment_context>"
    scout_events = _convert(
        [
            _turn_context(),
            _user(environment),
            _user("q1"),
            _assistant("a1"),
            _line(
                "compacted",
                {
                    "message": "Summary.",
                    "replacement_history": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": environment}],
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Summary."}],
                        },
                    ],
                },
            ),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [(m.role, m.text) for m in model_events[1].input] == [
        ("system", environment),
        ("user", "Summary."),
        ("user", "q2"),
    ]


def test_usage_attached_from_token_count() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _assistant("a"),
            _line(
                "event_msg",
                {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "total_tokens": 120,
                        },
                        "last_token_usage": {
                            "input_tokens": 100,
                            "cached_input_tokens": 80,
                            "cache_write_input_tokens": 5,
                            "output_tokens": 20,
                            "reasoning_output_tokens": 8,
                            "total_tokens": 120,
                        },
                    },
                },
            ),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    usage = model_events[0].output.usage
    assert usage is not None
    assert usage.input_tokens == 15  # excludes cache reads and writes
    assert usage.input_tokens_cache_read == 80
    assert usage.input_tokens_cache_write == 5
    assert usage.output_tokens == 20
    assert usage.reasoning_tokens == 8
    assert usage.total_tokens == 120


# ── extraction units ─────────────────────────────────────────────────────


def test_is_context_message() -> None:
    assert is_context_message("<environment_context>\n<cwd>/x</cwd>")
    assert is_context_message("  <user_instructions>be nice</user_instructions>")
    assert not is_context_message("fix the tests")
    # bundled genuine user text is user speech
    assert not is_context_message(
        "<environment_context>...</environment_context>\n\n## My request for Codex:\nfix it"
    )


def test_output_to_result_polymorphism() -> None:
    # plain string
    result, exit_code = output_to_result("Exit code: 0\nOutput:\nok")
    assert result == "Exit code: 0\nOutput:\nok" and exit_code is None

    # legacy JSON-encoded form with metadata
    result, exit_code = output_to_result(
        '{"output": "boom", "metadata": {"exit_code": 2, "duration_seconds": 1.5}}'
    )
    assert result == "boom" and exit_code == 2

    # content-item array with an image
    result, exit_code = output_to_result(
        [
            {"type": "output_text", "text": "see image"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ]
    )
    assert isinstance(result, list)
    assert isinstance(result[0], ContentText)
    assert isinstance(result[1], ContentImage)

    # text-only array collapses to a string
    result, _ = output_to_result([{"type": "output_text", "text": "just text"}])
    assert result == "just text"

    assert output_to_result(None) == ("", None)

    # a damaged array entry is skipped, not fatal to the whole rollout
    result, _ = output_to_result([None, {"type": "output_text", "text": "kept"}])
    assert result == "kept"


def test_parse_arguments_tolerates_bad_json() -> None:
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("") == {}
    assert parse_arguments("not json") == {"arguments": "not json"}
    assert parse_arguments('"bare string"') == {"arguments": "bare string"}


def test_reasoning_to_content() -> None:
    # encrypted-only with summary: summary used, marked redacted
    encrypted = ResponseReasoning(
        summary=[{"type": "summary_text", "text": "**Thinking**"}],
        encrypted_content="opaque",
    )
    content = reasoning_to_content(encrypted)
    assert content is not None
    assert content.reasoning == "**Thinking**" and content.redacted

    # plaintext reasoning available: not redacted
    plaintext = ResponseReasoning(
        summary=[],
        content=[{"type": "reasoning_text", "text": "step by step"}],
        encrypted_content="opaque",
    )
    content = reasoning_to_content(plaintext)
    assert content is not None
    assert content.reasoning == "step by step" and not content.redacted

    # encrypted only, no summary: empty redacted block
    opaque = ResponseReasoning(summary=[], encrypted_content="opaque")
    content = reasoning_to_content(opaque)
    assert content is not None
    assert content.reasoning == "" and content.redacted

    assert reasoning_to_content(ResponseReasoning(summary=[])) is None


def test_usage_from_token_info_none_cases() -> None:
    assert usage_from_token_info({}) is None
    assert usage_from_token_info({"last_token_usage": {"total_tokens": 0}}) is None


# ── boundary behaviors ───────────────────────────────────────────────────


def test_rollback_truncates_accumulated_messages() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q1"),
            _assistant("a1"),
            _user("q2"),
            _assistant("a2"),
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
            _user("q3"),
            _assistant("a3"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert len(model_events) == 3
    third_input = model_events[2].input
    texts = [m.text for m in third_input]
    assert texts == ["q1", "a1", "q3"]
    info_events = [e for e in scout_events if isinstance(e, InfoEvent)]
    assert any(
        isinstance(e.data, dict) and e.data.get("type") == "thread_rolled_back"
        for e in info_events
    )


def test_compaction_resets_input_to_replacement_history() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q1"),
            _assistant("a1"),
            _line(
                "event_msg",
                {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {"total_tokens": 50000},
                        "last_token_usage": {
                            "input_tokens": 40,
                            "output_tokens": 10,
                            "total_tokens": 50,
                        },
                    },
                },
            ),
            _line(
                "compacted",
                {
                    "message": "Summary of q1/a1.",
                    "replacement_history": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "q1"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "Summary of q1/a1."}
                            ],
                        },
                    ],
                },
            ),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    compactions = [e for e in scout_events if isinstance(e, CompactionEvent)]
    assert len(compactions) == 1
    # the context's size at the last response, not the thread's running total
    assert compactions[0].tokens_before == 50
    assert compactions[0].type == "summary"
    assert compactions[0].metadata == {"message": "Summary of q1/a1."}

    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    second_input = model_events[1].input
    assert [m.text for m in second_input] == ["q1", "Summary of q1/a1.", "q2"]


def test_remote_compaction_clears_messages() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q1"),
            _assistant("a1"),
            _line("response_item", {"type": "compaction", "encrypted_content": "xyz"}),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    compactions = [e for e in scout_events if isinstance(e, CompactionEvent)]
    assert len(compactions) == 1
    assert compactions[0].metadata == {"encrypted": True}
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [m.text for m in model_events[1].input] == ["q2"]


def test_turn_aborted_flushes_dangling_call_with_error() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _function_call("shell", '{"command": ["sleep"]}', "c9"),
            _line("event_msg", {"type": "turn_aborted", "reason": "interrupted"}),
        ]
    )
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].error is not None
    assert "interrupted" in tool_events[0].error.message
    info_events = [e for e in scout_events if isinstance(e, InfoEvent)]
    assert any(
        isinstance(e.data, dict) and e.data.get("type") == "turn_aborted"
        for e in info_events
    )


def test_dangling_call_flushed_at_end_without_error() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _function_call("shell", '{"command": ["x"]}', "c1"),
        ]
    )
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].result == "" and tool_events[0].error is None


def _web_searches(scout_events: list[Event]) -> list[ContentToolUse]:
    return [
        block
        for event in scout_events
        if isinstance(event, ModelEvent)
        and isinstance(event.output.message.content, list)
        for block in event.output.message.content
        if isinstance(block, ContentToolUse)
    ]


def test_hosted_web_search_is_server_tool_use_in_the_response() -> None:
    # The API runs a hosted search inside the response, so no tool message
    # answers it. Inspect's OpenAI provider stores it the same way.
    scout_events = _convert(
        [
            _turn_context(),
            _user("look this up"),
            _line(
                "response_item",
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "action": {"type": "search", "query": "météo"},
                },
            ),
            _assistant("It is sunny."),
            _user("thanks"),
            _assistant("Any time."),
        ]
    )
    assert _web_searches(scout_events) == [
        ContentToolUse(
            tool_type="web_search",
            id="ws_1",
            name="search",
            arguments='{"type": "search", "query": "météo"}',
            result="",
        )
    ]
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    first = model_events[0].output
    assert first.message.tool_calls is None
    assert first.stop_reason == "stop"
    assert first.message.text == "It is sunny."
    assert not any(isinstance(e, (ToolEvent, SpanBeginEvent)) for e in scout_events)
    # the later request holds the search and nothing waits for an answer
    assert first.message in model_events[1].input


@pytest.mark.parametrize(
    ("item", "name", "arguments", "error"),
    [
        ({"status": "completed"}, "search", '{"type": "search", "query": ""}', None),
        (
            {"status": "failed", "action": {"type": "open_page", "url": "u"}},
            "open_page",
            '{"type": "open_page", "url": "u"}',
            "failed",
        ),
    ],
)
def test_hosted_web_search_without_an_action_or_that_failed(
    item: dict[str, Any], name: str, arguments: str, error: str | None
) -> None:
    scout_events = _convert(
        [_user("q"), _line("response_item", {"type": "web_search_call", **item})]
    )
    (search,) = _web_searches(scout_events)
    assert (search.name, search.arguments, search.error) == (name, arguments, error)


def test_local_shell_call_pairs_with_output() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _line(
                "response_item",
                {
                    "type": "local_shell_call",
                    "call_id": "lsc_1",
                    "status": "completed",
                    "action": {"type": "exec", "command": ["ls"], "timeout_ms": 1000},
                },
            ),
            _call_output("lsc_1", "file.txt"),
        ]
    )
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].function == "local_shell"
    assert tool_events[0].arguments == {"command": ["ls"], "timeout_ms": 1000}
    assert tool_events[0].result == "file.txt"


def test_legacy_output_exit_code_sets_error() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _function_call("shell", '{"command": ["false"]}', "c1"),
            _call_output(
                "c1", '{"output": "command failed", "metadata": {"exit_code": 1}}'
            ),
        ]
    )
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert tool_events[0].result == "command failed"
    assert tool_events[0].error is not None


def test_spawn_agent_span_with_child_loader() -> None:
    child_model_event_calls: list[tuple[str, int]] = []
    child_ended = datetime(2026, 8, 1, 10, 0, 9, tzinfo=timezone.utc)

    async def fake_loader(thread_id: str, max_depth: int) -> list[Event]:
        child_model_event_calls.append((thread_id, max_depth))
        return [
            ModelEvent(
                model="child-model",
                input=[ChatMessageUser(content="child task")],
                tools=[],
                tool_choice="auto",
                config=GenerateConfig(),
                output=ModelOutput.from_content("child-model", "child answer"),
                timestamp=datetime(2026, 8, 1, 10, 0, 5, tzinfo=timezone.utc),
                completed=child_ended,
            )
        ]

    events = parse_rollout_events(
        [
            _turn_context(),
            _user("spawn a helper"),
            _function_call(
                "spawn_agent",
                '{"agent_type": "explorer", "message": "explore"}',
                "call_sp",
            ),
            _call_output(
                "call_sp", '{"agent_id": "child-thread-id", "nickname": "zippy"}'
            ),
        ]
    )

    async def collect() -> list[Event]:
        return [
            e async for e in process_rollout_events(events, child_loader=fake_loader)
        ]

    scout_events = asyncio.run(collect())

    assert child_model_event_calls == [("child-thread-id", 4)]
    agent_spans = [
        e for e in scout_events if isinstance(e, SpanBeginEvent) and e.type == "agent"
    ]
    assert len(agent_spans) == 1
    assert agent_spans[0].name == "zippy"
    assert agent_spans[0].metadata is not None
    assert agent_spans[0].metadata["thread_id"] == "child-thread-id"

    # child ModelEvent nested (re-parented onto the agent span)
    child_events = [
        e
        for e in scout_events
        if isinstance(e, ModelEvent) and e.model == "child-model"
    ]
    assert len(child_events) == 1
    assert child_events[0].span_id == agent_spans[0].id
    # the span lasts until the child's last model call ends
    (agent_end,) = [
        e
        for e in scout_events
        if isinstance(e, SpanEndEvent) and e.id == agent_spans[0].id
    ]
    assert agent_end.timestamp == child_ended

    # the spawn ToolEvent lives inside the agent span
    tool_events = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert tool_events[0].function == "spawn_agent"
    assert tool_events[0].agent_span_id == agent_spans[0].id


def test_developer_message_becomes_system() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _line(
                "response_item",
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "dev instructions"}],
                },
            ),
            _user("q"),
            _assistant("a"),
        ]
    )
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [m.role for m in model_events[0].input] == ["system", "user"]


def test_output_without_matching_call_is_accumulated() -> None:
    scout_events = _convert(
        [
            _turn_context(),
            _call_output("orphan", "orphan output"),
            _user("q"),
            _assistant("a"),
        ]
    )
    # no tool span, but message accumulated for fidelity
    assert not [e for e in scout_events if isinstance(e, ToolEvent)]
    model_events = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [(m.role, m.text) for m in model_events[0].input] == [
        ("tool", "orphan output"),
        ("user", "q"),
    ]


def test_a_further_output_of_an_answered_call_keeps_its_tool() -> None:
    # A code mode script's notify() adds an output to its exec call, which
    # codex writes with the tool's name.
    notified = _call_output("c1", "progress")
    notified["payload"]["name"] = "exec"
    scout_events = _convert(
        [
            _user("q"),
            _function_call("exec", "{}", "c1"),
            _call_output("c1", "Script running"),
            notified,
            _assistant("a"),
        ]
    )
    (tool_event,) = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert tool_event.result == "Script running"
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert [(m.text, m.function) for m in last.input if m.role == "tool"] == [
        ("Script running", "exec"),
        ("progress", "exec"),
    ]


# ── message and model call ids ───────────────────────────────────────────


def _session_meta(thread_id: str) -> dict[str, Any]:
    return _line("session_meta", {"id": thread_id})


def _with_id(line: dict[str, Any], item_id: str) -> dict[str, Any]:
    line["payload"]["id"] = item_id
    return line


def _conversation_ids(event: ModelEvent) -> list[str | None]:
    return [message.id for message in [*event.input, event.output.message]]


def test_messages_and_model_calls_take_the_rollout_item_ids() -> None:
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _turn_context(),
            _with_id(_user("list files"), "msg_user"),
            _with_id(_function_call("shell", "{}", "call_1"), "fc_1"),
            _with_id(_call_output("call_1", "a.txt"), "fco_1"),
            _with_id(_line("response_item", {"type": "reasoning"}), "rs_2"),
            _with_id(_assistant("One file."), "msg_answer"),
        ]
    )
    first, second = [e for e in scout_events if isinstance(e, ModelEvent)]
    # A model call and its output message are named by the response's first
    # item; the other messages by their own items.
    assert first.uuid == "thread-1-fc_1"
    assert _conversation_ids(first) == ["msg_user", "thread-1-fc_1"]
    assert second.uuid == "thread-1-rs_2"
    assert _conversation_ids(second) == [
        "msg_user",
        "thread-1-fc_1",
        "fco_1",
        "thread-1-rs_2",
    ]


def test_items_without_ids_are_named_by_thread_and_position() -> None:
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _turn_context(),
            _user("list files"),
            _function_call("shell", "{}", "call_1"),
            _call_output("call_1", "a.txt"),
            _assistant("One file."),
        ]
    )
    first, second = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert first.uuid == "thread-1-3"
    assert _conversation_ids(first) == ["thread-1-2", "thread-1-3"]
    assert second.uuid == "thread-1-5"
    assert _conversation_ids(second) == [
        "thread-1-2",
        "thread-1-3",
        "thread-1-4",
        "thread-1-5",
    ]


@pytest.mark.parametrize(
    ("compacted", "expected_ids"),
    [
        pytest.param(
            {
                "message": "Summary.",
                "replacement_history": [
                    {
                        "type": "message",
                        "id": "msg_q1",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "q1"}],
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Summary."}],
                    },
                ],
            },
            ["thread-1-4-0", "thread-1-4-1", "thread-1-msg_a2"],
            id="replacement-history",
        ),
        pytest.param(
            {"message": "Summary."},
            ["thread-1-4", "thread-1-msg_a2"],
            id="summary-only",
        ),
    ],
)
def test_messages_a_compaction_adds_get_their_own_ids(
    compacted: dict[str, Any], expected_ids: list[str]
) -> None:
    # A retained message is sent again after the compaction. The copy is a
    # separate entry of the transcript's messages, so it can't share the id
    # of the original (here msg_q1).
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _turn_context(),
            _with_id(_user("q1"), "msg_q1"),
            _with_id(_assistant("a1"), "msg_a1"),
            _line("compacted", compacted),
            _with_id(_assistant("a2"), "msg_a2"),
        ]
    )
    _, after = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _conversation_ids(after) == expected_ids


def test_a_child_that_repeats_its_parents_items_gets_its_own_call_ids() -> None:
    # A forked child's rollout starts with a copy of its parent's history,
    # item ids included, and its events land in the parent's transcript.
    child_lines = [
        _session_meta("child-thread"),
        _turn_context(),
        _with_id(_user("question"), "msg_q"),
        _with_id(_assistant("parent answer"), "msg_parent"),
        _with_id(_user("child task"), "msg_task"),
        _with_id(_assistant("child answer"), "msg_child"),
    ]

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        child_events = parse_rollout_events(child_lines)
        return [e async for e in process_rollout_events(child_events)]

    parent_events = parse_rollout_events(
        [
            _session_meta("parent-thread"),
            _turn_context(),
            _with_id(_user("question"), "msg_q"),
            _with_id(_assistant("parent answer"), "msg_parent"),
            _with_id(_user("delegate"), "msg_delegate"),
            _with_id(_function_call("spawn_agent", "{}", "call_sp"), "fc_sp"),
            _call_output("call_sp", '{"agent_id": "child-thread"}'),
        ]
    )

    async def collect() -> list[Event]:
        return [
            e
            async for e in process_rollout_events(
                parent_events, child_loader=load_child
            )
        ]

    model_events = [e for e in asyncio.run(collect()) if isinstance(e, ModelEvent)]
    assert [e.uuid for e in model_events] == [
        "parent-thread-msg_parent",
        "parent-thread-fc_sp",
        "child-thread-msg_parent",
        "child-thread-msg_child",
    ]
    assert [e.output.message.id for e in model_events] == [e.uuid for e in model_events]


@pytest.mark.parametrize("event_type", ["task_complete", "turn_complete"])
def test_a_turn_that_ends_in_an_error_is_recorded(event_type: str) -> None:
    # codex writes the event as task_complete and reads turn_complete too
    scout_events = _convert(
        [
            _turn_context(),
            _user("q"),
            _line("event_msg", {"type": event_type, "error": {"message": "boom"}}),
        ]
    )
    assert [e.data for e in scout_events if isinstance(e, InfoEvent)] == [
        {"type": "turn_error", "error": {"message": "boom"}}
    ]


def test_web_searches_without_ids_stay_distinct_across_threads() -> None:
    def lines(thread_id: str, *more: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            _session_meta(thread_id),
            _turn_context(),
            _user("look this up"),
            _line("response_item", {"type": "web_search_call", "status": "completed"}),
            *more,
        ]

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        child_events = parse_rollout_events(lines("child-thread"))
        return [e async for e in process_rollout_events(child_events)]

    parent_events = parse_rollout_events(
        lines(
            "parent-thread",
            _function_call("spawn_agent", "{}", "call_sp"),
            _call_output("call_sp", '{"agent_id": "child-thread"}'),
        )
    )

    async def collect() -> list[Event]:
        return [
            e
            async for e in process_rollout_events(
                parent_events, child_loader=load_child
            )
        ]

    searches = [search.id for search in _web_searches(asyncio.run(collect()))]
    assert len(searches) == 2 and len(set(searches)) == 2


# ── paginated threads ────────────────────────────────────────────────────


def _usage_record(total_tokens: int, model: str = "gpt-record") -> dict[str, Any]:
    return _line(
        "token_usage_record",
        {
            "model": model,
            "usage": {
                "input_tokens": total_tokens - 10,
                "output_tokens": 10,
                "total_tokens": total_tokens,
            },
        },
    )


def _token_count(
    last_total_tokens: int, thread_total: int | None = None
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "last_token_usage": {
            "input_tokens": last_total_tokens - 10,
            "output_tokens": 10,
            "total_tokens": last_total_tokens,
        }
    }
    if thread_total is not None:
        info["total_token_usage"] = {"total_tokens": thread_total}
    return _line("event_msg", {"type": "token_count", "info": info})


def _item_completed(
    item: dict[str, Any], thread_id: str = "thread-1"
) -> dict[str, Any]:
    return _line(
        "event_msg", {"type": "item_completed", "thread_id": thread_id, "item": item}
    )


def _agent_message(text: str, author: str, recipient: str) -> dict[str, Any]:
    return _line(
        "response_item",
        {
            "type": "agent_message",
            "author": author,
            "recipient": recipient,
            "content": [{"type": "input_text", "text": text}],
        },
    )


def _numbered(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give each line its position as the ordinal, as a paginated thread does."""
    return [{**line, "ordinal": ordinal} for ordinal, line in enumerate(lines)]


def _child_model_event(at: datetime) -> ModelEvent:
    return ModelEvent(
        model="child-model",
        input=[ChatMessageUser(content="child task")],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=ModelOutput.from_content("child-model", "child answer"),
        timestamp=at,
    )


def _roles_and_texts(event: ModelEvent) -> list[tuple[str, str]]:
    return [(message.role, message.text) for message in event.input]


def test_a_usage_record_ends_a_response_and_gives_its_usage() -> None:
    # Codex writes item events, and sometimes the previous token_count again,
    # between the items of one response.
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _turn_context("gpt-context"),
            _user("q"),
            _assistant("I will look."),
            _item_completed({"type": "AgentMessage", "id": "msg_1"}),
            _token_count(7),
            _function_call("exec", "{}", "call_1"),
            _usage_record(100),
            _call_output("call_1", "ok"),
            _token_count(100),
            _assistant("done"),
            _usage_record(120),
        ]
    )
    first, second = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert first.output.message.text == "I will look."
    assert [call.id for call in first.output.message.tool_calls or []] == ["call_1"]
    assert first.output.usage is not None and first.output.usage.total_tokens == 100
    assert first.model == "gpt-record"
    assert second.output.usage is not None and second.output.usage.total_tokens == 120


def test_a_response_cut_short_has_no_usage_in_a_thread_with_usage_records() -> None:
    # The token_count after it repeats the usage of the response before.
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q1"),
            _assistant("a1"),
            _usage_record(100),
            _user("q2"),
            _assistant("partial"),
            _line("event_msg", {"type": "turn_aborted", "reason": "interrupted"}),
            _token_count(100),
        ]
    )
    _, cut_short = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert cut_short.output.message.text == "partial"
    assert cut_short.output.usage is None


def test_a_paginated_spawn_is_linked_by_its_activity_item() -> None:
    loaded: list[str] = []
    child_time = datetime(2026, 8, 1, 10, 5, tzinfo=timezone.utc)

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        loaded.append(thread_id)
        return [_child_model_event(child_time)]

    # The activity item arrives while the response is still open, and the
    # call's result names a task, not a thread.
    events = parse_rollout_events(
        [
            _session_meta("thread-1"),
            _user("delegate"),
            _function_call("spawn_agent", '{"task_name": "counter"}', "call_sp"),
            _item_completed(
                {
                    "type": "SubAgentActivity",
                    "id": "call_sp",
                    "kind": "started",
                    "agent_thread_id": "child-thread",
                    "agent_path": "/root/counter",
                }
            ),
            _usage_record(100),
            _call_output("call_sp", '{"task_name": "/root/counter"}'),
            _item_completed(
                {
                    "type": "SubAgentActivity",
                    "id": "subagent-completed-1",
                    "kind": "completed",
                    "agent_thread_id": "child-thread",
                    "agent_path": "/root/counter",
                }
            ),
        ]
    )

    async def collect() -> list[Event]:
        return [
            e async for e in process_rollout_events(events, child_loader=load_child)
        ]

    scout_events = asyncio.run(collect())
    assert loaded == ["child-thread"]
    (span,) = [
        e for e in scout_events if isinstance(e, SpanBeginEvent) and e.type == "agent"
    ]
    assert span.metadata == {
        "task_name": "counter",
        "thread_id": "child-thread",
        "agent_path": "/root/counter",
    }
    # the child goes on working after the spawn call returns
    (span_end,) = [
        e for e in scout_events if isinstance(e, SpanEndEvent) and e.id == span.id
    ]
    assert span_end.timestamp == child_time


def test_a_sub_agents_inherited_history_is_input_not_events() -> None:
    loaded: list[str] = []

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        loaded.append(thread_id)
        return []

    # A sub-agent's rollout starts with its parent's lines, up to the call
    # that spawned it.
    events = parse_rollout_events(
        _numbered(
            [
                _line(
                    "session_meta",
                    {"id": "child-thread", "subagent_history_start_ordinal": 6},
                ),
                _session_meta("parent-thread"),
                _with_id(_user("question"), "msg_q"),
                _with_id(_assistant("parent answer"), "msg_parent"),
                _with_id(_function_call("spawn_agent", "{}", "call_sp"), "fc_sp"),
                _line("event_msg", {"type": "turn_aborted", "reason": "interrupted"}),
                _turn_context(),
                _agent_message("count the lines", "/root", "/root/helper"),
                _with_id(_assistant("three"), "msg_child"),
                _usage_record(100),
            ]
        )
    )

    async def collect() -> list[Event]:
        return [
            e async for e in process_rollout_events(events, child_loader=load_child)
        ]

    (model_event,) = asyncio.run(collect())
    assert isinstance(model_event, ModelEvent)
    assert model_event.uuid == "child-thread-msg_child"
    assert _roles_and_texts(model_event) == [
        ("user", "question"),
        ("assistant", "parent answer"),
        # what codex answers a call with when its turn is interrupted
        ("tool", "aborted"),
        ("user", "Agent message from /root:\ncount the lines"),
    ]
    answer = model_event.input[2]
    assert isinstance(answer, ChatMessageTool)
    assert (answer.tool_call_id, answer.function) == ("call_sp", "spawn_agent")
    task = model_event.input[-1]
    assert task.metadata == {"author": "/root", "recipient": "/root/helper"}
    assert loaded == []


def test_undo_stops_at_a_message_from_another_agent() -> None:
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            _agent_message("the count is three", "/root/helper", "/root"),
            _assistant("a2"),
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
            _user("q2"),
            _assistant("a3"),
        ]
    )
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [
        ("user", "q1"),
        ("assistant", "a1"),
        ("user", "q2"),
    ]


def _review_lines() -> list[dict[str, Any]]:
    """A review as its parent's paginated rollout records it."""
    return [
        _session_meta("thread-1"),
        _item_completed(
            {
                "type": "EnteredReviewMode",
                "id": "item-1",
                "target": {"type": "baseBranch", "branch": "main"},
                "user_facing_hint": "changes against 'main'",
            }
        ),
        # an item of the reviewed thread itself, then the reviewing thread's
        _item_completed({"type": "UserMessage", "id": "item-0"}),
        _item_completed({"type": "UserMessage", "id": "item-2"}, "review-thread"),
        _item_completed({"type": "Reasoning", "id": "rs_1"}, "review-thread"),
        _with_id(_user("<user_action>The review found nothing."), "msg_note"),
        _item_completed(
            {
                "type": "ExitedReviewMode",
                "id": "item-3",
                "review_output": {"overall_explanation": "Looks correct."},
            }
        ),
        _with_id(_assistant("Looks correct."), "msg_result"),
        _item_completed({"type": "AgentMessage", "id": "msg_result"}),
        _line("event_msg", {"type": "task_complete"}),
    ]


def test_a_review_is_an_agent_span_holding_the_reviewing_thread() -> None:
    loaded: list[str] = []
    child_time = datetime(2026, 8, 1, 10, 0, 0, 500000, tzinfo=timezone.utc)

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        loaded.append(thread_id)
        return [_child_model_event(child_time)]

    events = parse_rollout_events(
        [
            *_review_lines(),
            _with_id(_user("thanks"), "msg_thanks"),
            _with_id(_assistant("welcome"), "msg_welcome"),
            _usage_record(100),
        ]
    )

    async def collect() -> list[Event]:
        return [
            e async for e in process_rollout_events(events, child_loader=load_child)
        ]

    entered, span, child, span_end, exited, own = asyncio.run(collect())
    assert loaded == ["review-thread"]
    assert isinstance(entered, InfoEvent)
    assert entered.data == {
        "type": "entered_review_mode",
        "review": {
            "target": {"type": "baseBranch", "branch": "main"},
            "user_facing_hint": "changes against 'main'",
        },
    }
    assert isinstance(span, SpanBeginEvent)
    assert (span.type, span.name) == ("agent", "review")
    assert span.metadata == {"thread_id": "review-thread"}
    assert isinstance(child, ModelEvent) and child.span_id == span.id
    assert isinstance(span_end, SpanEndEvent) and span_end.id == span.id
    # the reviewing thread's last event is later than the line that ends the review
    assert span_end.timestamp == child_time
    assert isinstance(exited, InfoEvent)
    assert exited.data == {
        "type": "exited_review_mode",
        "review": {"review_output": {"overall_explanation": "Looks correct."}},
    }
    # The result is in the thread's history, and no model call of its made it.
    assert isinstance(own, ModelEvent)
    assert own.uuid == "thread-1-msg_welcome"
    assert _roles_and_texts(own) == [
        ("system", "<user_action>The review found nothing."),
        ("assistant", "Looks correct."),
        ("user", "thanks"),
    ]


def test_a_rollout_names_the_threads_whose_reviews_it_holds() -> None:
    assert review_thread_ids(parse_rollout_events(_review_lines())) == ["review-thread"]
    # A legacy thread's rollout records that a review ran, not which thread
    # ran it.
    legacy = parse_rollout_events(
        [
            _session_meta("thread-1"),
            _line("event_msg", {"type": "entered_review_mode"}),
            _line("event_msg", {"type": "exited_review_mode"}),
        ]
    )
    assert review_thread_ids(legacy) == []


def test_undo_removes_a_review_turn() -> None:
    # Codex counts the result it records for a review as a user turn.
    _, review_lines = _review_lines()[0], _review_lines()[1:]
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q1"),
            _assistant("a1"),
            *review_lines,
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [
        ("user", "q1"),
        ("assistant", "a1"),
        ("user", "q2"),
    ]


@pytest.mark.parametrize(
    ("kinds", "text", "role"),
    [
        (["user.text"], "<environment_context> is a tag I am asking about", "user"),
        (["environments.environment_context"], "cwd: /x", "system"),
        (["agents_md.instructions", "environments.environment_context"], "x", "system"),
        (["unknown"], "plain request", "user"),
        (["unknown"], "<user_action>The review found nothing.", "system"),
        # a goal the user set, which codex sends as context and not as a turn
        (["user.goal"], '<codex_internal_context source="user_goal">x', "system"),
        (None, "<turn_aborted>The user interrupted.</turn_aborted>", "system"),
        (None, "<subagent_notification>done</subagent_notification>", "system"),
        (None, '<hook_prompt hook_run_id="r1">Run the tests.</hook_prompt>', "system"),
    ],
)
def test_user_role_items_the_user_did_not_type_are_system_messages(
    kinds: list[str] | None, text: str, role: str
) -> None:
    # Where codex says what an item is, that decides. Where it does not, the
    # text's opening tag does.
    message = _user(text)
    if kinds is not None:
        message["payload"]["internal_chat_message_metadata_passthrough"] = {
            "content_item_kinds": kinds
        }
    scout_events = _convert([message, _assistant("ok")])
    (model_event,) = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _roles_and_texts(model_event) == [(role, text)]


def test_undo_reaches_a_user_turn_kept_across_a_compaction() -> None:
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            _line(
                "compacted",
                {
                    "message": "",
                    "replacement_history": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "q1"}],
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": f"{SUMMARY_PREFIX}\nq1 was answered.",
                                }
                            ],
                        },
                    ],
                },
            ),
            _user("q2"),
            _assistant("a2"),
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 2}),
            _user("q3"),
            _assistant("a3"),
        ]
    )
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [("user", "q3")]


def test_a_compaction_keeps_what_codex_says_a_kept_message_is() -> None:
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            _line(
                "compacted",
                {
                    "message": "",
                    "replacement_history": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "cwd: /x"}],
                            "internal_chat_message_metadata_passthrough": {
                                "content_item_kinds": [
                                    "environments.environment_context"
                                ]
                            },
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "q1"}],
                            "internal_chat_message_metadata_passthrough": {
                                "content_item_kinds": ["user.text"]
                            },
                        },
                    ],
                },
            ),
            _assistant("a2"),
        ]
    )
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [("system", "cwd: /x"), ("user", "q1")]


# ── spans ────────────────────────────────────────────────────────────────


def _at(line: dict[str, Any], ts: str) -> dict[str, Any]:
    return {**line, "timestamp": ts}


def _utc(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 8, 1, hour, minute, second, tzinfo=timezone.utc)


def _spawn_lines(thread_id: str, output: str) -> list[dict[str, Any]]:
    return [
        _session_meta(thread_id),
        _user("delegate"),
        _function_call("spawn_agent", "{}", "call_sp"),
        _call_output("call_sp", output),
    ]


def _convert_with_child(
    lines: list[dict[str, Any]], child_lines: list[dict[str, Any]], max_depth: int = 5
) -> list[Event]:
    """Convert ``lines``, with every child thread's rollout being ``child_lines``."""

    async def load_child(thread_id: str, max_depth: int) -> list[Event]:
        events = parse_rollout_events(child_lines)
        return [e async for e in process_rollout_events(events)]

    async def collect() -> list[Event]:
        events = parse_rollout_events(lines)
        return [
            e
            async for e in process_rollout_events(
                events, max_depth=max_depth, child_loader=load_child
            )
        ]

    return asyncio.run(collect())


def test_a_tool_call_starts_when_its_own_item_was_written() -> None:
    # A response's first item can come long before its tool call.
    scout_events = _convert(
        [
            _at(_user("q"), "2026-08-01T09:59:00Z"),
            _at(_assistant("I will look."), "2026-08-01T10:00:00Z"),
            _at(_function_call("shell", "{}", "c1"), "2026-08-01T10:05:00Z"),
            _at(_call_output("c1", "ok"), "2026-08-01T10:05:02Z"),
        ]
    )
    (model_event,) = [e for e in scout_events if isinstance(e, ModelEvent)]
    (tool_event,) = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert model_event.timestamp == _utc(10, 0)
    assert (tool_event.timestamp, tool_event.completed) == (
        _utc(10, 5),
        _utc(10, 5, 2),
    )


def test_a_forked_childs_spans_get_ids_of_their_own() -> None:
    # An older fork's rollout repeats its parent's spawn call, with a note to
    # the child as the call's output.
    scout_events = _convert_with_child(
        _spawn_lines("parent-thread", '{"agent_id": "child-thread"}'),
        [
            *_spawn_lines("child-thread", "You are the newly spawned agent."),
            _function_call("shell", "{}", "c1"),
            _call_output("c1", "ok"),
        ],
    )
    parent_span, child_span, tool_span = [
        e for e in scout_events if isinstance(e, SpanBeginEvent)
    ]
    assert len({parent_span.id, child_span.id, tool_span.id}) == 3
    # the child's top-level spans go under the span of the call that spawned it
    assert child_span.parent_id == parent_span.id
    assert tool_span.parent_id == parent_span.id
    (child_tool,) = [
        e for e in scout_events if isinstance(e, ToolEvent) and e.function == "shell"
    ]
    assert child_tool.span_id == tool_span.id


def test_no_child_thread_is_loaded_at_depth_zero() -> None:
    scout_events = _convert_with_child(
        _spawn_lines("parent-thread", '{"agent_id": "child-thread"}'),
        [_session_meta("child-thread"), _user("task"), _assistant("child answer")],
        max_depth=0,
    )
    assert [type(e) for e in scout_events] == [
        ModelEvent,
        SpanBeginEvent,
        ToolEvent,
        SpanEndEvent,
    ]


@pytest.mark.parametrize("activity_first", [True, False])
def test_a_spawn_made_inside_a_script_gets_an_agent_span(activity_first: bool) -> None:
    # Code mode's exec runs a script that spawns the agent, so no call has
    # the activity item's id. The item can arrive before the response ends.
    activity = _item_completed(
        {
            "type": "SubAgentActivity",
            "id": "exec-1",
            "kind": "started",
            "agent_thread_id": "child-thread",
            "agent_path": "/root/counter",
        }
    )
    scout_events = _convert_with_child(
        [
            _session_meta("thread-1"),
            _user("delegate"),
            _line(
                "response_item",
                {
                    "type": "custom_tool_call",
                    "name": "exec",
                    "input": "spawn()",
                    "call_id": "call_ex",
                },
            ),
            *(
                [activity, _usage_record(100)]
                if activity_first
                else [_usage_record(100), activity]
            ),
            _line(
                "response_item",
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_ex",
                    "output": "spawned",
                },
            ),
            _item_completed(
                {
                    "type": "SubAgentActivity",
                    "id": "subagent-completed-1",
                    "kind": "completed",
                    "agent_thread_id": "child-thread",
                    "agent_path": "/root/counter",
                }
            ),
        ],
        [
            _session_meta("child-thread"),
            _user("task"),
            _at(_assistant("child answer"), "2026-08-01T10:30:00Z"),
        ],
    )
    own, span, child, span_end, *exec_span = scout_events
    assert isinstance(own, ModelEvent)
    assert own.output.usage is not None and own.output.usage.total_tokens == 100
    assert isinstance(span, SpanBeginEvent)
    assert (span.type, span.name) == ("agent", "counter")
    assert span.metadata == {"thread_id": "child-thread", "agent_path": "/root/counter"}
    assert isinstance(child, ModelEvent) and child.span_id == span.id
    assert isinstance(span_end, SpanEndEvent)
    assert (span_end.id, span_end.timestamp) == (span.id, _utc(10, 30))
    assert [type(e) for e in exec_span] == [SpanBeginEvent, ToolEvent, SpanEndEvent]


def test_a_review_still_running_when_the_file_ends_has_its_span() -> None:
    scout_events = _convert_with_child(
        _review_lines()[:5],
        [_session_meta("review-thread"), _user("review"), _assistant("reviewing")],
    )
    assert [type(e) for e in scout_events] == [
        InfoEvent,
        SpanBeginEvent,
        ModelEvent,
        SpanEndEvent,
    ]


def test_a_review_codex_stopped_in_keeps_its_span_when_another_starts() -> None:
    entered = _review_lines()[1]
    lines = [
        _session_meta("thread-1"),
        entered,
        _item_completed({"type": "UserMessage", "id": "item-2"}, "review-1"),
        entered,
        _item_completed({"type": "UserMessage", "id": "item-5"}, "review-2"),
    ]
    assert review_thread_ids(parse_rollout_events(lines)) == ["review-1", "review-2"]
    scout_events = _convert_with_child(
        lines, [_session_meta("child"), _user("review"), _assistant("reviewing")]
    )
    spans = [e for e in scout_events if isinstance(e, SpanBeginEvent)]
    assert [s.metadata for s in spans] == [
        {"thread_id": "review-1"},
        {"thread_id": "review-2"},
    ]


def test_a_fork_does_not_take_the_thread_it_forked_from_for_a_reviewer() -> None:
    # A fork's rollout starts with the history of the thread it forked from,
    # whose items name that thread.
    lines = [_session_meta("fork-thread"), *_review_lines()[1:]]
    assert review_thread_ids(parse_rollout_events(lines)) == ["review-thread"]


# ── usage in older lines ─────────────────────────────────────────────────

_ABORTED = _line("event_msg", {"type": "turn_aborted", "reason": "interrupted"})


def _total_tokens(scout_events: list[Event]) -> list[int | None]:
    return [
        e.output.usage.total_tokens if e.output.usage else None
        for e in scout_events
        if isinstance(e, ModelEvent)
    ]


@pytest.mark.parametrize(
    ("lines", "total_tokens"),
    [
        # written after the tool's output
        (
            [
                _function_call("shell", "{}", "c1"),
                _call_output("c1", "ok"),
                _token_count(50),
                _assistant("done"),
                _token_count(60),
            ],
            [50, 60],
        ),
        # the next response starts first, and the usage after it is its own
        (
            [
                _function_call("shell", "{}", "c1"),
                _call_output("c1", "ok"),
                _assistant("done"),
                _token_count(60),
            ],
            [None, 60],
        ),
        # an interrupted response has none: the token_count repeats an older one
        (
            [
                _assistant("partial"),
                _ABORTED,
                _token_count(40),
                _user("q2"),
                _assistant("a2"),
                _token_count(80),
            ],
            [None, 80],
        ),
        # a response cut short adds nothing to the thread's total
        (
            [
                _assistant("a1"),
                _token_count(50, thread_total=50),
                _user("q2"),
                _assistant("partial"),
                _token_count(50, thread_total=50),
                _user("q3"),
                _assistant("a3"),
                _token_count(50, thread_total=100),
            ],
            [50, None, 50],
        ),
    ],
)
def test_a_response_without_a_usage_record_takes_the_usage_written_for_it(
    lines: list[dict[str, Any]], total_tokens: list[int | None]
) -> None:
    assert _total_tokens(_convert([_user("q"), *lines])) == total_tokens


def test_a_migrated_thread_keeps_the_usage_of_its_older_responses() -> None:
    # Codex migrates a legacy rollout to paginated history and keeps its
    # lines. Only the responses made since have a usage record.
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _turn_context("gpt-context"),
            _user("q1"),
            _function_call("shell", "{}", "c1"),
            _call_output("c1", "ok"),
            _token_count(50),
            _assistant("a1"),
            _token_count(60),
            _user("q2"),
            _assistant("I will look."),
            _token_count(60),
            _function_call("shell", "{}", "c2"),
            _usage_record(100),
        ]
    )
    assert _total_tokens(scout_events) == [50, 60, 100]
    assert [e.model for e in scout_events if isinstance(e, ModelEvent)] == [
        "gpt-context",
        "gpt-context",
        "gpt-record",
    ]


# ── messages from other agents ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ([{"type": "input_text", "text": "three"}], "three"),
        (
            [{"type": "encrypted_content", "encrypted_content": "abc"}],
            "[encrypted content: readable only by OpenAI]",
        ),
        ([], "[no readable content]"),
    ],
)
def test_a_message_from_another_agent_names_its_author(
    content: list[dict[str, Any]], text: str
) -> None:
    # The form inspect's agent bridge gives the item in a live run.
    message = _agent_message("", "/root/helper", "/root")
    message["payload"]["content"] = content
    (model_event,) = _convert([message, _assistant("ok")])
    assert isinstance(model_event, ModelEvent)
    (received,) = model_event.input
    assert (received.role, received.text) == (
        "user",
        f"Agent message from /root/helper:\n{text}",
    )
    assert received.metadata == {"author": "/root/helper", "recipient": "/root"}


# ── what a compaction keeps ──────────────────────────────────────────────

_KEPT_AGENT_MESSAGE = {
    "type": "agent_message",
    "author": "/root/helper",
    "recipient": "/root",
    "content": [{"type": "input_text", "text": "three"}],
}


def _history_message(role: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": role,
        "content": [{"type": "input_text", "text": text}],
    }


def _compacted(
    replacement_history: list[dict[str, Any]], **fields: Any
) -> dict[str, Any]:
    return _line(
        "compacted",
        {"message": "", "replacement_history": replacement_history, **fields},
    )


def test_a_compaction_keeps_agent_messages_tool_calls_and_its_encrypted_summary() -> (
    None
):
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            _compacted(
                [
                    _history_message("user", "q1"),
                    _KEPT_AGENT_MESSAGE,
                    _assistant("running")["payload"],
                    _function_call("shell", '{"command": ["ls"]}', "c1")["payload"],
                    {
                        "type": "custom_tool_call",
                        "name": "apply_patch",
                        "input": "*** Begin Patch",
                        "call_id": "c2",
                    },
                    {"type": "function_call_output", "call_id": "c1", "output": "kept"},
                    {"type": "compaction", "id": "cmp_1", "encrypted_content": "xyz"},
                ]
            ),
            _assistant("a2"),
        ]
    )
    (compaction,) = [e for e in scout_events if isinstance(e, CompactionEvent)]
    assert compaction.metadata == {"encrypted": True}
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    question, from_agent, response, output, summary = last.input
    assert (question.role, question.text) == ("user", "q1")
    assert (from_agent.role, from_agent.text) == (
        "user",
        "Agent message from /root/helper:\nthree",
    )
    # the kept calls are part of the response whose message comes before them
    assert isinstance(response, ChatMessageAssistant)
    assert response.text == "running"
    assert [
        (call.id, call.function, call.arguments, call.type)
        for call in response.tool_calls or []
    ] == [
        ("c1", "shell", {"command": ["ls"]}, "function"),
        ("c2", "apply_patch", {"input": "*** Begin Patch"}, "custom"),
    ]
    assert isinstance(output, ChatMessageTool)
    assert (output.tool_call_id, output.function, output.text) == (
        "c1",
        "shell",
        "kept",
    )
    # the form inspect holds an OpenAI compaction item in
    assert summary.role == "user"
    assert summary.content == [
        ContentData(
            data={
                "compaction_metadata": {
                    "type": "openai_compact",
                    "id": "cmp_1",
                    "encrypted_content": "xyz",
                }
            }
        )
    ]


@pytest.mark.parametrize(
    "kept",
    [
        _KEPT_AGENT_MESSAGE,
        _history_message("user", "<user_action>The review found nothing."),
    ],
)
def test_undo_stops_at_a_turn_codex_started_that_a_compaction_kept(
    kept: dict[str, Any],
) -> None:
    # A message from another agent and a review's result start a turn after
    # a compaction as they do before one.
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            _compacted([_history_message("user", "q1"), kept]),
            _assistant("a2"),
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
            _user("q2"),
            _assistant("a3"),
        ]
    )
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [("user", "q1"), ("user", "q2")]


_COMPACTION_OUTPUT = {
    **_assistant("the summary"),
    "metadata": {"compaction_output": True},
}


@pytest.mark.parametrize(
    ("record_response_id", "output_items", "is_the_compaction_call"),
    [
        ("resp_compact", [], True),
        # a compaction codex makes itself also writes what the call returned
        ("resp_compact", [_COMPACTION_OUTPUT], True),
        ("resp_before", [], False),
    ],
)
def test_the_call_that_made_a_compaction_is_a_model_event_with_its_usage(
    record_response_id: str,
    output_items: list[dict[str, Any]],
    is_the_compaction_call: bool,
) -> None:
    # The compacted line repeats the thread's latest usage record, which is
    # the compaction call's own when it names the same response.
    record = {
        "response_id": record_response_id,
        "model": "gpt-compact",
        "usage": {
            "input_tokens": 90,
            "cached_input_tokens": 50,
            "output_tokens": 10,
            "total_tokens": 100,
        },
    }
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q1"),
            _assistant("a1"),
            _usage_record(50),
            *output_items,
            _line("token_usage_record", record),
            _compacted(
                [{"type": "compaction", "id": "cmp_1", "encrypted_content": "xyz"}],
                compaction_response_id="resp_compact",
                latest_token_usage_record=record,
            ),
            _assistant("a2"),
            _usage_record(40),
        ]
    )
    (compaction,) = [e for e in scout_events if isinstance(e, CompactionEvent)]
    calls = [
        e
        for e in scout_events
        if isinstance(e, ModelEvent) and e.origin == "compaction"
    ]
    if not is_the_compaction_call:
        assert calls == []
        assert compaction.metadata == {"encrypted": True}
        # the size of the context at the thread's latest response
        assert compaction.tokens_before == 100
        return
    (call,) = calls
    # what the compaction call read, without the summary it wrote
    assert compaction.tokens_before == 90
    assert scout_events.index(call) == scout_events.index(compaction) - 1
    assert compaction.metadata == {"encrypted": True, "model_events": [call.uuid]}
    assert call.model == "gpt-compact"
    assert _roles_and_texts(call) == [("user", "q1"), ("assistant", "a1")]
    # what the model returned is not an assistant turn
    assert call.output.choices == []
    usage = call.output.usage
    assert usage is not None
    assert (usage.input_tokens, usage.input_tokens_cache_read) == (40, 50)
    assert _total_tokens(scout_events) == [50, 100, 40]


def test_a_sub_agent_carries_on_from_its_inherited_history() -> None:
    # The model in effect, the turns an undo can reach and the clock come
    # from the parent's lines too.
    events = parse_rollout_events(
        _numbered(
            [
                _line(
                    "session_meta",
                    {"id": "child-thread", "subagent_history_start_ordinal": 5},
                ),
                _session_meta("parent-thread"),
                _turn_context("gpt-parent"),
                _at(_user("question"), "2026-08-01T11:00:00Z"),
                _assistant("parent answer"),
                _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
                _at(_assistant("child answer"), "2026-08-01T10:30:00Z"),
            ]
        )
    )

    async def collect() -> list[Event]:
        return [e async for e in process_rollout_events(events)]

    _, model_event = asyncio.run(collect())
    assert isinstance(model_event, ModelEvent)
    assert model_event.model == "gpt-parent"
    assert model_event.input == []
    assert model_event.timestamp > _utc(11, 0)


# ── items that are no turn of the conversation ───────────────────────────


def test_what_a_compaction_call_returned_is_not_a_turn() -> None:
    # It has an assistant message's form, and its line says what it is.
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q"),
            _function_call("exec", "{}", "c1"),
            _usage_record(50),
            _COMPACTION_OUTPUT,
            _call_output("c1", "done"),
            _assistant("a"),
            _usage_record(60),
        ]
    )
    assert _total_tokens(scout_events) == [50, 60]
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [
        ("user", "q"),
        ("assistant", ""),
        ("tool", "done"),
    ]


def test_a_message_a_tool_delivered_is_its_calls_output_and_no_turn() -> None:
    # Codex also records the delivery in an assistant message's form, and
    # can write that record while the response is still arriving.
    delivered = "Continue?"
    record = {
        **_assistant(delivered),
        "metadata": {
            "delivered_assistant_message": "codex:code-mode-delivery:v1:complete"
        },
    }
    sent = {
        **_call_output("c1", "Sent."),
        "metadata": {"delivered_assistant_message": delivered},
    }
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q"),
            _function_call("send_message", '{"text": "Continue?"}', "c1"),
            record,
            _usage_record(50),
            sent,
            _assistant("a"),
            _usage_record(60),
        ]
    )
    assert _total_tokens(scout_events) == [50, 60]
    (tool_event,) = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert (tool_event.result, tool_event.error) == ("Sent.", None)
    last = [e for e in scout_events if isinstance(e, ModelEvent)][-1]
    assert _roles_and_texts(last) == [
        ("user", "q"),
        ("assistant", ""),
        ("tool", "Sent."),
    ]


@pytest.mark.parametrize(
    ("part", "text"),
    [
        ({"type": "input_image", "file_id": "file_1"}, "[image file: file_1]"),
        ({"type": "input_audio", "file_id": "file_2"}, "[audio]"),
    ],
)
def test_a_message_that_is_only_an_uploaded_file_keeps_its_turn(
    part: dict[str, Any], text: str
) -> None:
    upload = _user("")
    upload["payload"]["content"] = [part]
    scout_events = _convert(
        [
            _user("q1"),
            _assistant("a1"),
            upload,
            _assistant("a2"),
            _line("event_msg", {"type": "thread_rolled_back", "num_turns": 1}),
            _user("q3"),
            _assistant("a3"),
        ]
    )
    _, second, last = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _roles_and_texts(second)[-1] == ("user", text)
    # the undo removes the upload's turn, not the one before it
    assert _roles_and_texts(last) == [
        ("user", "q1"),
        ("assistant", "a1"),
        ("user", "q3"),
    ]


@pytest.mark.parametrize(
    ("fields", "text"),
    [
        ({"content": "three"}, "three"),
        (
            {"content": "", "encrypted_content": "abc"},
            "[encrypted content: readable only by OpenAI]",
        ),
    ],
)
def test_a_message_from_another_agent_written_as_a_line_of_its_own(
    fields: dict[str, Any], text: str
) -> None:
    # The form older codex wrote, before the agent_message item.
    line = _line(
        "inter_agent_communication",
        {"author": "/root/helper", "recipient": "/root", "trigger_turn": True} | fields,
    )
    (model_event,) = _convert([line, _assistant("ok")])
    assert isinstance(model_event, ModelEvent)
    assert _roles_and_texts(model_event) == [
        ("user", f"Agent message from /root/helper:\n{text}")
    ]


# ── what a request held, and when its response ended ─────────────────────


def _sequenced(
    line: dict[str, Any], sequence: int, sampled_through: int
) -> dict[str, Any]:
    """Give a line the history metadata a paginated thread records."""
    line["metadata"] = {
        "history_sequence": sequence,
        "sampled_through_sequence": sampled_through,
    }
    return line


def test_input_that_arrives_during_a_response_is_in_the_next_request() -> None:
    # The user typed "also this" while the first response was on its way.
    # Codex records it before the response's items.
    scout_events = _convert(
        [
            _sequenced(_user("q"), 1, 0),
            _sequenced(_user("also this"), 2, 0),
            _sequenced(_assistant("a"), 3, 1),
            _usage_record(100),
            _sequenced(_assistant("on it"), 4, 3),
            _usage_record(120),
        ]
    )
    first, second = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _roles_and_texts(first) == [("user", "q")]
    assert _roles_and_texts(second) == [
        ("user", "q"),
        ("user", "also this"),
        ("assistant", "a"),
    ]


@pytest.mark.parametrize(
    ("ending", "completed"),
    [
        pytest.param(
            [_line("token_usage_record", {"usage": {}}, "2026-08-01T10:00:09Z")],
            datetime(2026, 8, 1, 10, 0, 9, tzinfo=timezone.utc),
            id="usage-record",
        ),
        # a thread from before usage records ends a response at its last item
        pytest.param(
            [], datetime(2026, 8, 1, 10, 0, 5, tzinfo=timezone.utc), id="last-item"
        ),
    ],
)
def test_a_model_event_has_the_time_its_response_ended(
    ending: list[dict[str, Any]], completed: datetime
) -> None:
    reasoning = _line(
        "response_item", {"type": "reasoning", "summary": []}, "2026-08-01T10:00:02Z"
    )
    answer = _assistant("a")
    answer["timestamp"] = "2026-08-01T10:00:05Z"
    (model_event,) = _convert([_user("q"), reasoning, answer, *ending])
    assert isinstance(model_event, ModelEvent)
    assert model_event.timestamp == datetime(2026, 8, 1, 10, 0, 2, tzinfo=timezone.utc)
    assert model_event.completed == completed


def test_a_kept_tool_output_names_its_tool_when_its_call_was_not_kept() -> None:
    kept = {
        "type": "custom_tool_call_output",
        "call_id": "c1",
        "name": "exec",
        "output": "progress",
    }
    *_, model_event = _convert([_user("q"), _compacted([kept]), _assistant("a")])
    assert isinstance(model_event, ModelEvent)
    assert [(m.text, m.function) for m in model_event.input if m.role == "tool"] == [
        ("progress", "exec")
    ]


def test_a_tool_output_without_a_call_id_has_none_before_and_after_a_compaction() -> (
    None
):
    output = {"type": "function_call_output", "output": "orphan"}
    scout_events = _convert(
        [
            _line("response_item", output),
            _assistant("a1"),
            _compacted([output]),
            _assistant("a2"),
        ]
    )
    before, after = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert [m.tool_call_id for m in before.input if m.role == "tool"] == [None]
    assert [m.tool_call_id for m in after.input if m.role == "tool"] == [None]


def test_a_response_codex_kept_no_item_of_is_a_model_call_with_its_usage() -> None:
    # A message the user sends mid-turn cuts off a response before its first
    # item is done. Codex still writes the usage record.
    scout_events = _convert(
        [
            _session_meta("thread-1"),
            _user("q"),
            _function_call("shell", "{}", "c1"),
            _usage_record(100),
            _call_output("c1", "ok"),
            _usage_record(30),
            _user("do this instead"),
            _assistant("a"),
            _usage_record(140),
        ]
    )
    first, stopped, last = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _total_tokens(scout_events) == [100, 30, 140]
    assert stopped.output.choices == []
    assert stopped.model == "gpt-record"
    assert _roles_and_texts(stopped)[-1] == ("tool", "ok")
    # nothing of the stopped response is in the next request
    assert [m.role for m in last.input] == ["user", "assistant", "tool", "user"]
    assert len({first.uuid, stopped.uuid, last.uuid}) == 3


def test_conversion_inside_an_inspect_span_gives_the_same_events() -> None:
    from inspect_ai.util import span

    lines = [
        _session_meta("thread-1"),
        _user("q"),
        _function_call("spawn_agent", '{"agent_type": "worker"}', "call_1"),
        _call_output("call_1", '{"agent_id": "child-thread"}'),
        _assistant("a"),
    ]

    async def child_loader(thread_id: str, max_depth: int) -> list[Event]:
        return [
            e
            async for e in process_rollout_events(
                parse_rollout_events([_user("task"), _assistant("done")])
            )
        ]

    async def convert(inside_span: bool) -> list[tuple[str, str | None, str | None]]:
        events = parse_rollout_events(lines)
        if inside_span:
            async with span("callers"):
                converted = [
                    e
                    async for e in process_rollout_events(
                        events, child_loader=child_loader
                    )
                ]
        else:
            converted = [
                e
                async for e in process_rollout_events(events, child_loader=child_loader)
            ]
        return [
            (e.event, e.span_id, e.parent_id if isinstance(e, SpanBeginEvent) else None)
            for e in converted
        ]

    assert asyncio.run(convert(inside_span=True)) == asyncio.run(
        convert(inside_span=False)
    )


# ── base instructions ────────────────────────────────────────────────────


def _meta_with_base_instructions(text: str) -> dict[str, Any]:
    return _line(
        "session_meta", {"id": "thread-1", "base_instructions": {"text": text}}
    )


def _developer(text: str) -> dict[str, Any]:
    return _line("response_item", _history_message("developer", text))


def _base_message(text: str) -> dict[str, Any]:
    """The developer message codex writes its base instructions as."""
    return {
        **_history_message("developer", text),
        "internal_chat_message_metadata_passthrough": {
            "content_item_kinds": ["model.base_instructions"]
        },
    }


def _system_texts(event: ModelEvent) -> list[str]:
    return [message.text for message in event.input if message.role == "system"]


def test_base_instructions_in_session_meta_start_every_model_input() -> None:
    # Codex before 0.165 keeps its base instructions in session_meta only.
    # They are the request's instructions, also after a compaction.
    scout_events = _convert(
        [
            _meta_with_base_instructions("You are Codex."),
            _developer("<permissions>p1</permissions>"),
            _user("q1"),
            _assistant("a1"),
            _compacted(
                [_history_message("developer", "<permissions>p2</permissions>")]
            ),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    before, after = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _system_texts(before) == ["You are Codex.", "<permissions>p1</permissions>"]
    assert _system_texts(after) == ["You are Codex.", "<permissions>p2</permissions>"]
    # scout joins the two sides into one list, where an id can be used once
    assert before.input[0].id == "thread-1-base-instructions"
    assert after.input[0].id == "thread-1-base-instructions-1"


@pytest.mark.parametrize("text", ["You are Codex.", "You are Codex, on a new model."])
def test_base_instructions_the_rollout_holds_as_a_message_are_not_added(
    text: str,
) -> None:
    # Codex renders the message for the model in use, so its text can differ
    # from the one session_meta recorded when the thread started.
    scout_events = _convert(
        [
            _meta_with_base_instructions("You are Codex."),
            _line("response_item", _base_message(text)),
            _user("q"),
            _assistant("a"),
        ]
    )
    (model_event,) = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _system_texts(model_event) == [text]


@pytest.mark.parametrize("text", ["You are Codex.", "You are Codex, on a new model."])
def test_base_instructions_a_compaction_kept_as_a_message_are_not_added(
    text: str,
) -> None:
    # A thread from before 0.165 that current codex resumes and compacts:
    # the new history holds the instructions as a message.
    scout_events = _convert(
        [
            _meta_with_base_instructions("You are Codex."),
            _user("q1"),
            _assistant("a1"),
            _compacted([_base_message(text)]),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    before, after = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert _system_texts(before) == ["You are Codex."]
    assert _system_texts(after) == [text]


def test_base_instructions_start_a_compaction_calls_input() -> None:
    record = {"response_id": "resp_compact", "usage": {"total_tokens": 100}}
    scout_events = _convert(
        [
            _meta_with_base_instructions("You are Codex."),
            _user("q1"),
            _assistant("a1"),
            _usage_record(50),
            _line("token_usage_record", record),
            _compacted(
                [],
                compaction_response_id="resp_compact",
                latest_token_usage_record=record,
            ),
        ]
    )
    (call,) = [
        e
        for e in scout_events
        if isinstance(e, ModelEvent) and e.origin == "compaction"
    ]
    assert _system_texts(call) == ["You are Codex."]


def test_base_instructions_get_a_new_id_after_an_encrypted_compaction() -> None:
    scout_events = _convert(
        [
            _meta_with_base_instructions("You are Codex."),
            _user("q1"),
            _assistant("a1"),
            _line("response_item", {"type": "compaction", "encrypted_content": "xyz"}),
            _user("q2"),
            _assistant("a2"),
        ]
    )
    before, after = [e for e in scout_events if isinstance(e, ModelEvent)]
    assert before.input[0].id == "thread-1-base-instructions"
    assert after.input[0].id == "thread-1-base-instructions-1"


def test_base_instructions_a_sub_agent_copied_from_its_parent_are_not_added() -> None:
    lines = _numbered(
        [
            _line(
                "session_meta",
                {
                    "id": "child",
                    "base_instructions": {"text": "You are Codex."},
                    "subagent_history_start_ordinal": 3,
                },
            ),
            _line("response_item", _base_message("You are Codex, the parent.")),
            _user("parent q"),
            _user("child task"),
            _assistant("done"),
        ]
    )
    (model_event,) = [e for e in _convert(lines) if isinstance(e, ModelEvent)]
    assert _system_texts(model_event) == ["You are Codex, the parent."]


# ── JSON that Python cannot read ─────────────────────────────────────────

_DEEP_ARRAY = "[" * 100_000 + "]" * 100_000
# deeper than a ToolEvent's arguments may be
_NESTED_ARRAY = "[" * 300 + "]" * 300


@pytest.fixture
def int_limit() -> Iterator[str]:
    """An integer over Python's digit limit, with the limit at its default."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield "9" * 4301
    sys.set_int_max_str_digits(limit)


@pytest.mark.parametrize("text", ["huge integer", _DEEP_ARRAY, _NESTED_ARRAY])
@pytest.mark.parametrize("name", ["shell", "spawn_agent"])
def test_tool_text_python_cannot_read_as_json_is_kept_as_text(
    name: str, text: str, request: pytest.FixtureRequest
) -> None:
    if text == "huge integer":
        text = request.getfixturevalue("int_limit")
    arguments = f'{{"n": {text}}}'
    output = f'{{"n": {text}}}' if name == "shell" else text
    scout_events = _convert(
        [
            _user("q"),
            _function_call(name, arguments, "c1"),
            _call_output("c1", output),
            _assistant("done"),
        ]
    )
    (tool_event,) = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert tool_event.arguments == {"arguments": arguments}
    assert tool_event.result == output


@pytest.mark.parametrize(
    ("timeout_ms", "suffix"),
    [("1e309", ""), ("1" + "0" * 400, f"\n\n_timeout: 1{'0' * 397}s_")],
)
def test_wait_agent_with_a_timeout_no_float_holds_converts(
    timeout_ms: str, suffix: str
) -> None:
    scout_events = _convert(
        [
            _user("q"),
            _function_call(
                "wait_agent", f'{{"targets": ["t1"], "timeout_ms": {timeout_ms}}}', "c1"
            ),
            _call_output("c1", "ok"),
        ]
    )
    (tool_event,) = [e for e in scout_events if isinstance(e, ToolEvent)]
    assert tool_event.view is not None
    assert tool_event.view.content == f"- `t1`{suffix}"

"""Unit tests for codex rollout envelope/model parsing."""

from datetime import timedelta
from typing import Any

import pytest
from inspect_swe._codex_cli._events import (
    first_model,
    history_prefix,
    parse_rollout_events,
    parse_session_meta,
)
from inspect_swe._codex_cli._events.rollout import _RolloutProcessor
from inspect_swe._codex_cli._events.rollout_extraction import parse_timestamp
from inspect_swe._codex_cli._events.rollout_models import (
    ResponseCompaction,
    ResponseFunctionCall,
    ResponseMessage,
    SessionMetaEvent,
    parse_rollout_event,
)

THREAD_ID = "0199aaaa-0000-7000-8000-000000000001"


def _line(
    type_: str, payload: dict[str, Any], ts: str = "2026-08-01T10:00:00Z"
) -> dict[str, Any]:
    return {"timestamp": ts, "type": type_, "payload": payload}


def test_parse_session_meta_backfills_ids() -> None:
    # old files have only id; parse should backfill session_id
    event = parse_rollout_event(_line("session_meta", {"id": THREAD_ID, "cwd": "/x"}))
    assert isinstance(event, SessionMetaEvent)
    assert event.thread_id == THREAD_ID
    assert event.session_id == THREAD_ID
    assert event.timestamp == "2026-08-01T10:00:00Z"

    event = parse_rollout_event(
        {"type": "session_meta", "payload": {"session_id": THREAD_ID}}
    )
    assert isinstance(event, SessionMetaEvent)
    assert event.thread_id == THREAD_ID


def test_subagent_source_classification() -> None:
    review = SessionMetaEvent(id=THREAD_ID, source={"subagent": "review"})
    assert review.subagent_source() == "review"

    spawn = SessionMetaEvent(
        id=THREAD_ID, source={"subagent": {"thread_spawn": {"depth": 1}}}
    )
    subagent = spawn.subagent_source()
    assert isinstance(subagent, dict) and "thread_spawn" in subagent

    cli = SessionMetaEvent(id=THREAD_ID, source="cli")
    assert cli.subagent_source() is None


def test_parse_response_items() -> None:
    events = parse_rollout_events(
        [
            _line(
                "response_item",
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                },
            ),
            _line(
                "response_item",
                {
                    "type": "function_call",
                    "name": "shell",
                    "arguments": '{"command": ["ls"]}',
                    "call_id": "c1",
                },
            ),
        ]
    )
    assert len(events) == 2
    assert isinstance(events[0], ResponseMessage)
    assert events[0].role == "user"
    assert isinstance(events[1], ResponseFunctionCall)
    assert events[1].call_id == "c1"


def test_unknown_types_dropped() -> None:
    events = parse_rollout_events(
        [
            _line("response_item", {"type": "some_future_item", "data": 1}),
            _line("event_msg", {"type": "some_future_event"}),
            _line("world_state", {"full": True, "state": {}}),
            {"not": "an envelope"},
            _line("response_item", {"type": "message", "role": "user", "content": []}),
        ]
    )
    # only the message survives
    assert len(events) == 1
    assert isinstance(events[0], ResponseMessage)


def test_compaction_alias_parsed() -> None:
    for item_type in ("compaction", "compaction_summary", "context_compaction"):
        event = parse_rollout_event(
            _line("response_item", {"type": item_type, "encrypted_content": "xyz"})
        )
        assert isinstance(event, ResponseCompaction)


def test_timestamp_parsing_and_monotonicity() -> None:
    assert parse_timestamp("2026-08-01T10:00:00.500Z") is not None
    assert parse_timestamp("not a timestamp") is None
    assert parse_timestamp(None) is None

    proc = _RolloutProcessor()
    e1 = ResponseMessage(timestamp="2026-08-01T10:00:01Z", role="user")
    e2 = ResponseMessage(timestamp="2026-08-01T10:00:00Z", role="user")  # earlier!
    t1 = proc.update_timestamp(e1)
    t2 = proc.update_timestamp(e2)
    assert t2 == t1 + timedelta(milliseconds=1)


# ── the importer-facing seam (inspect_swe._codex_cli._events) ────────────


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        pytest.param("cli", "primary", id="cli"),
        pytest.param("exec", "primary", id="exec"),
        pytest.param(None, "primary", id="no-source"),
        pytest.param({"subagent": "review"}, "review", id="review"),
        pytest.param(
            {"subagent": {"thread_spawn": {"parent_thread_id": "p"}}},
            "spawned",
            id="thread-spawn",
        ),
        pytest.param({"subagent": "compact"}, "internal", id="compact"),
        pytest.param(
            {"subagent": "memory_consolidation"}, "internal", id="memory-consolidation"
        ),
        pytest.param({"internal": "memory"}, "internal", id="internal-source"),
        # an unrecognized sub-agent kind is imported, not lost
        pytest.param({"subagent": {"other": {}}}, "primary", id="unknown-subagent"),
        pytest.param({"subagent": "new_kind"}, "primary", id="unknown-subagent-name"),
        # the thread that reviews an approval request, not a conversation
        pytest.param({"subagent": {"other": "guardian"}}, "internal", id="guardian"),
    ],
)
def test_thread_kind(source: str | dict[str, Any] | None, kind: str) -> None:
    meta = parse_session_meta(
        _line("session_meta", {"id": THREAD_ID, "source": source})
    )
    assert meta is not None
    assert meta.thread_kind() == kind


@pytest.mark.parametrize(
    "first_line",
    [
        # pre-v0.33 files have no envelope: the first line is the bare meta
        pytest.param({"id": THREAD_ID, "timestamp": "2025-06-01"}, id="pre-envelope"),
        pytest.param(
            _line("response_item", {"type": "message", "role": "user"}),
            id="not-session-meta",
        ),
        pytest.param({"type": "session_meta", "payload": "x"}, id="payload-not-dict"),
    ],
)
def test_parse_session_meta_rejects_other_first_lines(
    first_line: dict[str, Any],
) -> None:
    assert parse_session_meta(first_line) is None


def test_a_session_meta_field_of_an_unexpected_type_is_read_as_absent() -> None:
    meta = parse_session_meta(
        _line(
            "session_meta",
            {"id": THREAD_ID, "cwd": "/x", "agent_role": {"name": "worker"}},
        )
    )
    assert meta is not None
    assert (meta.thread_id, meta.cwd, meta.agent_role) == (THREAD_ID, "/x", None)


def test_history_prefix_stops_at_the_exclusive_ordinal() -> None:
    def ordinal_line(ordinal: int) -> dict[str, Any]:
        return {**_line("response_item", {"type": "message"}), "ordinal": ordinal}

    parent = [
        {**_line("session_meta", {"id": THREAD_ID}), "ordinal": 0},
        ordinal_line(1),
        ordinal_line(2),
        ordinal_line(3),
    ]
    # the parent's own session_meta is not inherited; ordinal 3 is excluded
    assert history_prefix(parent, end_ordinal_exclusive=3) == parent[1:3]


def test_first_model_is_the_model_of_the_threads_first_response() -> None:
    answer = _line("response_item", {"type": "message", "role": "assistant"})
    own = [
        _line("session_meta", {"id": THREAD_ID}),
        _line("turn_context", {"cwd": "/x"}),
        # a turn that ended before its response
        _line("turn_context", {"model": "gpt-aborted"}),
        _line("turn_context", {"model": "gpt-own"}),
        answer,
        _line("turn_context", {"model": "gpt-later"}),
        answer,
    ]
    assert first_model(parse_rollout_events(own)) == "gpt-own"
    assert first_model(parse_rollout_events(own[:4])) is None
    # the history a fork refers to comes before its own session_meta
    inherited = [_line("turn_context", {"model": "gpt-parent"}), answer]
    assert first_model(parse_rollout_events(inherited + own)) == "gpt-own"
    # a sub-agent's file starts with a copy of its parent's history
    meta = _line("session_meta", {"id": THREAD_ID, "subagent_history_start_ordinal": 3})
    copied = [meta, *inherited, *own[3:]]
    numbered = [{**line, "ordinal": n} for n, line in enumerate(copied)]
    assert first_model(parse_rollout_events(numbered)) == "gpt-own"

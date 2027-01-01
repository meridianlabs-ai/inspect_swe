"""Tests for LiveConsumer.classify() (claude_code's filter-time agent context).

Covers the truth table documented on `LiveConsumer.classify` -- structural
slug checks (subagent / small-fast) ahead of the inferred pending-prompt
substring match, with the presented-slug and no-signal fallbacks -- and
depends on the slug-multiplexing invariant `resolve_claude_code_models`
enforces (`models.subagent` distinct from all four role names -- presented,
opus, sonnet, and haiku -- always; see tests/test_claude_code_model.py for
that invariant's own coverage).
"""

from typing import Any
from unittest.mock import AsyncMock

import pytest
from inspect_ai.agent import AgentBridgeContext
from inspect_ai.agent._bridge.context import bridged_request_scope
from inspect_ai.event._model import ModelEvent
from inspect_ai.model import ContentText, GenerateConfig, ModelOutput, get_model
from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall
from inspect_swe._claude_code._events import live_consumer as live_consumer_module
from inspect_swe._claude_code._events.live_consumer import LiveConsumer
from inspect_swe._claude_code.model import resolve_claude_code_models

# Long enough to clear _MIN_PROMPT_LENGTH's substring-match guard.
_TASK_PROMPT = "Investigate the failing integration test and report the root cause."
_BILLING = "x-anthropic-billing-header: cc_version=2.1.358.694; cc_entrypoint=sdk-cli;"
_MARKED = f"{_BILLING} cc_is_subagent=true;"


class _TranscriptStub:
    """Swallows the SpanBeginEvent/SpanEndEvent traffic on_complete emits."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def _event(self, event: Any) -> None:
        self.events.append(event)

    def _event_updated(self, event: Any) -> None:
        pass


def _consumer(monkeypatch: Any, **model_kwargs: Any) -> LiveConsumer:
    monkeypatch.setattr(live_consumer_module, "transcript", lambda: _TranscriptStub())
    models = resolve_claude_code_models("mockllm/model", None, **model_kwargs)
    return LiveConsumer(models)


def _task_call_event(tool_call_id: str, prompt: str) -> ModelEvent:
    """A completed ModelEvent whose output spawns a Task sub-agent."""
    message = ChatMessageAssistant(
        content="ok",
        tool_calls=[
            ToolCall(id=tool_call_id, function="Task", arguments={"prompt": prompt})
        ],
    )
    return ModelEvent(
        model="m",
        input=[],
        tools=[],
        tool_choice="none",
        config=GenerateConfig(),
        output=ModelOutput.from_message(message),
    )


def _spawn_pending(consumer: LiveConsumer, tool_call_id: str, prompt: str) -> None:
    """Register a pending sub-agent via the real on_complete flow.

    Not a direct state poke -- mirrors how the bridge actually drives this.
    """
    consumer.on_complete(_task_call_event(tool_call_id, prompt))


def _classify(consumer: LiveConsumer, text: str = "hi") -> AgentBridgeContext:
    return consumer.classify(
        get_model("mockllm/model"), [ChatMessageUser(content=text)], []
    )


# ---------------------------------------------------------------------------
# truth table
# ---------------------------------------------------------------------------


def test_classify_subagent_slug_is_subagent(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    with bridged_request_scope(consumer._models.subagent):
        result = _classify(consumer)
    assert result == AgentBridgeContext("subagent")


def test_classify_small_fast_slug_distinct_from_presented_is_utility(
    monkeypatch: Any,
) -> None:
    consumer = _consumer(monkeypatch, haiku_model="mockllm/haiku")
    assert consumer._models.haiku != consumer._models.presented
    with bridged_request_scope(consumer._models.haiku):
        result = _classify(consumer)
    assert result == AgentBridgeContext("utility")


def test_classify_small_fast_slug_equal_presented_is_not_utility(
    monkeypatch: Any,
) -> None:
    """Default config: haiku_model unset -> haiku inherits presented verbatim.

    That slug is indistinguishable from main-thread traffic, so it must fall
    through to the remaining checks rather than register as utility -- here
    that lands on "root" (no pending sub-agents, slug == presented).
    """
    consumer = _consumer(monkeypatch)
    assert consumer._models.haiku == consumer._models.presented
    with bridged_request_scope(consumer._models.haiku):
        result = _classify(consumer)
    assert result != AgentBridgeContext("utility")
    assert result == AgentBridgeContext("root")


def test_classify_presented_slug_no_pending_is_root(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    with bridged_request_scope(consumer._models.presented):
        result = _classify(consumer)
    assert result == AgentBridgeContext("root")


def test_classify_presented_slug_with_pending_is_still_root(monkeypatch: Any) -> None:
    """A presented-slug call is main-thread even while sub-agents are open.

    Structural per P1: Claude Code never sends the presented slug for
    subagent traffic -- so this is not the ambiguous "unknown" case.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope(consumer._models.presented):
        result = _classify(consumer, text="a completely unrelated main-thread turn")
    assert result == AgentBridgeContext("root")


def test_classify_opus_tier_slug_with_pending_is_root(monkeypatch: Any) -> None:
    """A distinct opus/sonnet tier slug is main-thread traffic, not "unknown".

    env.py exports `models.opus`/`models.sonnet` as
    ANTHROPIC_DEFAULT_OPUS_MODEL/ANTHROPIC_DEFAULT_SONNET_MODEL, so Claude
    Code's own tier swap legitimately sends main-thread requests under those
    slugs. With a sub-agent pending they must still classify as "root".
    """
    consumer = _consumer(monkeypatch, opus_model="mockllm/opus")
    assert consumer._models.opus != consumer._models.presented
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope(consumer._models.opus):
        result = _classify(consumer, text="a completely unrelated main-thread turn")
    assert result == AgentBridgeContext("root")


def test_classify_sonnet_tier_slug_with_pending_is_root(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch, sonnet_model="mockllm/sonnet")
    assert consumer._models.sonnet != consumer._models.presented
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope(consumer._models.sonnet):
        result = _classify(consumer, text="a completely unrelated main-thread turn")
    assert result == AgentBridgeContext("root")


def test_classify_unrecognized_slug_with_pending_is_unknown(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope("some-unrecognized-slug"):
        result = _classify(consumer, text="a completely unrelated main-thread turn")
    assert result == AgentBridgeContext("unknown")


def test_classify_unrecognized_slug_no_pending_is_root(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    with bridged_request_scope("some-unrecognized-slug"):
        result = _classify(consumer)
    assert result == AgentBridgeContext("root")


def test_classify_no_request_info_no_pending_is_root(monkeypatch: Any) -> None:
    """No bridged_request_scope active -> current_bridge_request() is None."""
    consumer = _consumer(monkeypatch)
    assert _classify(consumer) == AgentBridgeContext("root")


def test_classify_prompt_match_is_subagent_even_with_unrecognized_slug(
    monkeypatch: Any,
) -> None:
    """A call carrying a pending Task prompt is a sub-agent call regardless of slug.

    Covers slug-bypass drift: the inferred substring-match signal fires even
    when the slug matches nothing structural.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope("some-unrecognized-slug"):
        result = _classify(consumer, text=f"<task>\n{_TASK_PROMPT}\n</task>")
    assert result == AgentBridgeContext("subagent", subagent_id="call_1")


def test_classify_prompt_match_is_subagent_with_no_request_info(
    monkeypatch: Any,
) -> None:
    """Same as above, but with no bridge request scope at all (slug=None).

    The prompt-match signal doesn't depend on slug being present.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    result = _classify(consumer, text=f"<task>\n{_TASK_PROMPT}\n</task>")
    assert result == AgentBridgeContext("subagent", subagent_id="call_1")


def test_classify_agrees_with_span_attribution(monkeypatch: Any) -> None:
    """Shared-resolver invariant: classify() agrees with _attribute()'s span.

    classify() reports "subagent" exactly when _attribute() resolved a
    sub-agent span (rather than the outer span) -- both are backed by the
    same `_match_pending_prompt`.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    messages: list[ChatMessage] = [
        ChatMessageUser(content=f"<task>\n{_TASK_PROMPT}\n</task>")
    ]

    span_id = consumer._attribute(messages)
    with bridged_request_scope("some-unrecognized-slug"):
        result = consumer.classify(get_model("mockllm/model"), messages, [])

    assert span_id != consumer.outer_span_id
    assert result == AgentBridgeContext("subagent", subagent_id="call_1")


# ---------------------------------------------------------------------------
# subagent-slug drift canary
# ---------------------------------------------------------------------------
#
# The synthetic subagent slug shape ("<presented>-subagent") was never
# live-verified against a real CC build the way P1's real catalog-name slugs
# were. If some CC version rejects/ignores it, subagent requests would
# silently stop carrying it and attribution would quietly degrade to
# prompt-match-only. The canary counts exactly that evidence: a request
# `classify` attributes to a sub-agent via the pending-prompt match (its step
# 4) while carrying anything other than the subagent slug. These tests drive
# `_check_subagent_slug_drift` (called from `classify`) through its public
# entry point.

_DRIFT_LOGGER = "inspect_swe._claude_code._events.live_consumer"


def _warnings(caplog: Any) -> list[Any]:
    return [r for r in caplog.records if r.levelname == "WARNING"]


def _classify_as_subagent_by_prompt(
    consumer: LiveConsumer, slug: str | None
) -> AgentBridgeContext:
    """A request only the pending-prompt match can attribute to a sub-agent."""
    text = f"<task>\n{_TASK_PROMPT}\n</task>"
    if slug is None:
        return _classify(consumer, text=text)
    with bridged_request_scope(slug):
        return _classify(consumer, text=text)


@pytest.mark.parametrize("with_header", [True, False])
@pytest.mark.parametrize("separate_block", [True, False])
def test_classify_ignores_quoted_subagent_header(
    monkeypatch: Any, with_header: bool, separate_block: bool
) -> None:
    consumer = _consumer(monkeypatch)
    blocks = ["Example:", _MARKED] if separate_block else [f"Example:\n{_MARKED}"]
    if with_header:
        blocks.insert(0, _BILLING)
    messages: list[ChatMessage] = [ChatMessageSystem(content=b) for b in blocks]
    messages.append(ChatMessageUser(content="Explain the example."))
    with bridged_request_scope(consumer._models.presented):
        context = consumer.classify(get_model("mockllm/model"), messages, [])
    assert context == AgentBridgeContext("root")


@pytest.mark.parametrize("slug", ["model", "opus", "sonnet", "haiku"])
def test_classify_flagged_subagent_on_main_or_small_fast_model(
    monkeypatch: Any, caplog: Any, slug: str
) -> None:
    """Claude Code 2.1.358 Explore opening, also tried on the small-fast slug."""
    consumer = _consumer(
        monkeypatch,
        opus_model="mockllm/opus",
        sonnet_model="mockllm/sonnet",
        haiku_model="mockllm/haiku",
    )
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    _spawn_pending(consumer, "call_2", "Summarize the project README.")
    messages: list[ChatMessage] = [
        ChatMessageSystem(content=_MARKED),
        ChatMessageSystem(content="You are a file search specialist for Claude Code."),
        ChatMessageUser(
            content=[
                ContentText(text="<system-reminder>...</system-reminder>"),
                ContentText(text=_TASK_PROMPT),
            ]
        ),
    ]
    for _ in range(2):
        with bridged_request_scope(slug):
            context = consumer.classify(get_model("mockllm/model"), messages, [])
            assert context == AgentBridgeContext("subagent", subagent_id="call_1")
            assert consumer.on_start(messages) == "agent-call_1"
    assert _warnings(caplog) == []


def test_main_model_flag_preserves_later_prompt_matching(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    model = get_model("mockllm/model")
    user = ChatMessageUser(content=_TASK_PROMPT)
    with bridged_request_scope(consumer._models.presented):
        consumer.classify(model, [ChatMessageSystem(content=_MARKED), user], [])
    messages: list[ChatMessage] = [ChatMessageSystem(content=_BILLING), user]
    with bridged_request_scope("some-unrecognized-slug"):
        context = consumer.classify(model, messages, [])
        assert context == AgentBridgeContext("subagent", subagent_id="call_1")
        assert consumer.on_start(messages) == "agent-call_1"


def test_subagent_slug_drift_ignores_main_thread_requests(
    monkeypatch: Any, caplog: Any
) -> None:
    """Main-thread traffic while a Task is pending is not evidence of drift.

    A Task launched in the background (or several in parallel) lets the main
    thread keep issuing requests before the sub-agent's first call arrives,
    and a refused main-thread request is re-run through the filter once per
    retry attempt. None of those say anything about the subagent slug.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        with bridged_request_scope(consumer._models.presented):
            for _ in range(10):
                assert _classify(consumer) == AgentBridgeContext("root")

    assert _warnings(caplog) == []


def test_subagent_slug_drift_ignores_unmatched_unknown_slug(
    monkeypatch: Any, caplog: Any
) -> None:
    """An unrecognized slug that matches no pending prompt is "unknown", not drift."""
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        with bridged_request_scope("some-unrecognized-slug"):
            for _ in range(10):
                assert _classify(consumer) == AgentBridgeContext("unknown")

    assert _warnings(caplog) == []


@pytest.mark.parametrize("slug", ["some-unrecognized-slug", None])
def test_subagent_slug_drift_warns_once(
    monkeypatch: Any, caplog: Any, slug: str | None
) -> None:
    """Prompt-matched sub-agent requests without the subagent slug warn exactly once.

    Well past the threshold -- the warning must not repeat.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        for _ in range(10):
            result = _classify_as_subagent_by_prompt(consumer, slug)
            assert result == AgentBridgeContext("subagent", subagent_id="call_1")

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert consumer._models.subagent in warnings[0].message


def test_subagent_slug_drift_tolerates_one_missing_slug(
    monkeypatch: Any, caplog: Any
) -> None:
    """A single slug-less sub-agent request is the documented env-propagation race.

    Exactly `_SUBAGENT_SLUG_DRIFT_WARN_THRESHOLD - 1` such requests stay
    silent; the threshold-th one warns.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    threshold = live_consumer_module._SUBAGENT_SLUG_DRIFT_WARN_THRESHOLD

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        for _ in range(threshold - 1):
            _classify_as_subagent_by_prompt(consumer, "some-unrecognized-slug")
        assert _warnings(caplog) == []
        _classify_as_subagent_by_prompt(consumer, "some-unrecognized-slug")

    assert len(_warnings(caplog)) == 1


def test_subagent_slug_seen_suppresses_drift_warning(
    monkeypatch: Any, caplog: Any
) -> None:
    """Ever observing the subagent slug permanently suppresses the warning.

    Even a single sighting suppresses it, however many slug-less
    prompt-matched sub-agent requests follow.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        with bridged_request_scope(consumer._models.subagent):
            _classify(consumer)
        for _ in range(10):
            _classify_as_subagent_by_prompt(consumer, "some-unrecognized-slug")

    assert _warnings(caplog) == []


def _tool_result_line(tool_use_id: str) -> dict[str, Any]:
    """The JSONL `user` line Claude Code prints when a Task's tool_result lands."""
    return {
        "type": "user",
        "message": {
            "content": [{"type": "tool_result", "tool_use_id": tool_use_id}],
        },
    }


def test_subagent_slug_drift_not_counted_once_pending_cleared(
    monkeypatch: Any, caplog: Any
) -> None:
    """A Task that dies before any sub-agent request reaches the bridge is not drift.

    on_complete registers the pending entry when the Task tool_call appears
    in output; if the tool_result then arrives with no sub-agent request in
    between, the window in which sub-agent traffic was expected has closed.
    Requests that happen to carry the dead Task's prompt after that cannot
    be prompt-matched to it, so they must not count toward the canary.
    """
    consumer = _consumer(monkeypatch)
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    consumer.process_jsonl_line(_tool_result_line("call_1"))
    assert not consumer._pending_subagents

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        for _ in range(10):
            result = _classify_as_subagent_by_prompt(consumer, "some-unrecognized-slug")
            assert result == AgentBridgeContext("root")

    assert _warnings(caplog) == []


def test_subagent_slug_drift_requires_a_first_span(
    monkeypatch: Any, caplog: Any
) -> None:
    """No Task/Agent span ever opened -> nothing to warn about.

    An agent that never delegates isn't drift, whatever its requests carry.
    """
    consumer = _consumer(monkeypatch)

    with caplog.at_level("WARNING", logger=_DRIFT_LOGGER):
        for _ in range(10):
            _classify_as_subagent_by_prompt(consumer, "some-unrecognized-slug")
        with bridged_request_scope(consumer._models.presented):
            for _ in range(10):
                _classify(consumer)

    assert _warnings(caplog) == []


# ---------------------------------------------------------------------------
# structural slug beats the prompt heuristic
# ---------------------------------------------------------------------------


def test_classify_root_slug_wins_over_prompt_match(monkeypatch: Any) -> None:
    """A root request whose task prompt contains the delegated prompt is root.

    The root thread's first user message is its own task prompt, and a Task
    prompt is often a verbatim excerpt of it. Under the presented slug that
    request is structurally main-thread (P1), so the content match must not
    stamp it "subagent" -- that would switch an `is_root_agent()` gate off
    for the root thread for the whole delegation window.
    """
    consumer = _consumer(monkeypatch)
    root_task = f"{_TASK_PROMPT} Then update the CHANGELOG."
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope(consumer._models.presented):
        result = _classify(consumer, text=root_task)
    assert result == AgentBridgeContext("root")


def test_attribute_root_slug_lands_on_outer_span(monkeypatch: Any) -> None:
    """Span attribution agrees: a root-slug request is never put on a sub-agent span."""
    consumer = _consumer(monkeypatch)
    root_task = f"{_TASK_PROMPT} Then update the CHANGELOG."
    _spawn_pending(consumer, "call_1", _TASK_PROMPT)
    with bridged_request_scope(consumer._models.presented):
        span_id = consumer._attribute([ChatMessageUser(content=root_task)])
    assert span_id == consumer.outer_span_id
    # ...while the sub-agent's own request (no root slug) still resolves its span
    with bridged_request_scope(consumer._models.subagent):
        span_id = consumer._attribute([ChatMessageUser(content=_TASK_PROMPT)])
    assert span_id == "agent-call_1"


def test_classify_small_fast_slug_equal_to_a_tier_is_root(monkeypatch: Any) -> None:
    """haiku_model resolving to the same name as opus_model is a main-thread slug.

    Mirrors the ACP variant: small-fast traffic sharing ANY main-thread slug
    is indistinguishable from it and must not be stamped "utility".
    """
    consumer = _consumer(
        monkeypatch, opus_model="mockllm/shared", haiku_model="mockllm/shared"
    )
    assert consumer._models.haiku == consumer._models.opus
    with bridged_request_scope(consumer._models.haiku):
        result = _classify(consumer)
    assert result == AgentBridgeContext("root")


# ---------------------------------------------------------------------------
# sub-agent identity (subagent_id / subagent_type)
# ---------------------------------------------------------------------------


def _spawn_typed(
    consumer: LiveConsumer, tool_call_id: str, prompt: str, subagent_type: str
) -> None:
    message = ChatMessageAssistant(
        content="ok",
        tool_calls=[
            ToolCall(
                id=tool_call_id,
                function="Task",
                arguments={"prompt": prompt, "subagent_type": subagent_type},
            )
        ],
    )
    consumer.on_complete(
        ModelEvent(
            model="m",
            input=[],
            tools=[],
            tool_choice="none",
            config=GenerateConfig(),
            output=ModelOutput.from_message(message),
        )
    )


@pytest.mark.parametrize("opening", [_TASK_PROMPT, f"Please delegate: {_TASK_PROMPT}"])
@pytest.mark.parametrize("directive", ["Summarize the project README.", "Run tests."])
def test_fork_does_not_borrow_another_subagents_identity(
    monkeypatch: Any, opening: str, directive: str
) -> None:
    consumer = _consumer(monkeypatch)
    _spawn_typed(consumer, "a", _TASK_PROMPT, "Explore")
    _spawn_typed(consumer, "b", directive, "fork")
    messages: list[ChatMessage] = [
        ChatMessageSystem(content=_MARKED),
        ChatMessageUser(content=opening),
        ChatMessageAssistant(content="Starting a fork."),
        ChatMessageUser(
            content=f"<fork-boilerplate>\nYou are a fork.\n</fork-boilerplate>\n{directive}"
        ),
    ]
    with bridged_request_scope(consumer._models.presented):
        context = consumer.classify(get_model("mockllm/model"), messages, [])
        assert context == AgentBridgeContext("subagent")
        assert consumer.on_start(messages) == consumer.outer_span_id


@pytest.mark.parametrize("header", [[], [ChatMessageSystem(content=_MARKED)]])
def test_subagent_keeps_its_id_when_later_text_quotes_another(
    monkeypatch: Any, header: list[ChatMessage]
) -> None:
    consumer = _consumer(monkeypatch)
    other = "Summarize the project README."
    _spawn_typed(consumer, "a", _TASK_PROMPT, "Explore")
    _spawn_typed(consumer, "b", other, "general-purpose")
    messages: list[ChatMessage] = [
        *header,
        ChatMessageUser(content=_TASK_PROMPT),
        ChatMessageAssistant(content="Looking."),
        ChatMessageUser(content=f"Reminder: {other}"),
    ]
    with bridged_request_scope(consumer._models.subagent):
        context = consumer.classify(get_model("mockllm/model"), messages, [])
    assert context == AgentBridgeContext(
        "subagent", subagent_id="a", subagent_type="Explore"
    )


def test_classify_identifies_parallel_subagents(monkeypatch: Any) -> None:
    """Each subagent-slug request is tied to its own Task by its prompt."""
    consumer = _consumer(monkeypatch)
    other = "Write unit tests for the parser module and run them all"
    _spawn_typed(consumer, "toolu_a", _TASK_PROMPT, "Explore")
    _spawn_typed(consumer, "toolu_b", other, "general-purpose")

    with bridged_request_scope(consumer._models.subagent):
        a = _classify(consumer, text=f"<task>\n{_TASK_PROMPT}\n</task>")
        b = _classify(consumer, text=other)
    assert a == AgentBridgeContext(
        "subagent", subagent_id="toolu_a", subagent_type="Explore"
    )
    assert b == AgentBridgeContext(
        "subagent", subagent_id="toolu_b", subagent_type="general-purpose"
    )


def test_classify_indistinguishable_parallel_subagents_have_no_id(
    monkeypatch: Any,
) -> None:
    """Two pending Tasks with the same prompt: a sub-agent, but not which."""
    consumer = _consumer(monkeypatch)
    _spawn_typed(consumer, "toolu_a", _TASK_PROMPT, "Explore")
    _spawn_typed(consumer, "toolu_b", _TASK_PROMPT, "Explore")

    with bridged_request_scope(consumer._models.subagent):
        result = _classify(consumer, text=_TASK_PROMPT)
    assert result == AgentBridgeContext("subagent")


def test_classify_root_carries_no_identity(monkeypatch: Any) -> None:
    consumer = _consumer(monkeypatch)
    _spawn_typed(consumer, "toolu_a", _TASK_PROMPT, "Explore")
    with bridged_request_scope(consumer._models.presented):
        result = _classify(consumer, text=_TASK_PROMPT)
    assert result == AgentBridgeContext("root")


def test_classify_backgrounded_subagent_does_not_borrow_a_later_id(
    monkeypatch: Any,
) -> None:
    """A backgrounded Task's tool_result arrives while it keeps running.

    A later Task with the same prompt is then the only pending match for the
    backgrounded agent's requests too; neither may claim the other's id.
    """
    consumer = _consumer(monkeypatch)
    _spawn_typed(consumer, "toolu_x", _TASK_PROMPT, "Explore")
    consumer.process_jsonl_line(_tool_result_line("toolu_x"))
    _spawn_typed(consumer, "toolu_y", _TASK_PROMPT, "general-purpose")

    with bridged_request_scope(consumer._models.subagent):
        result = _classify(consumer, text=_TASK_PROMPT)
    assert result == AgentBridgeContext("subagent")


async def test_filter_returned_background_task_keeps_its_own_identity(
    monkeypatch: Any,
) -> None:
    """Real bridge_generate with claude_code's filter wiring.

    The user filter returns background Task A itself (no ModelEvent), A's
    tool_result arrives, then a normal generation launches Task B with the
    same prompt. A's next request must not take B's id or type.
    """
    from inspect_ai.agent import AgentState, current_agent_bridge_context
    from inspect_ai.agent._bridge.types import AgentBridge
    from inspect_ai.agent._bridge.util import bridge_generate
    from inspect_ai.model import ChatMessage, GenerateInput, Model
    from inspect_ai.tool import ToolChoice, ToolInfo
    from inspect_swe._claude_code.systemprompt import pin_system_prompt_filter
    from inspect_swe._util.agentcontext import classify_filter

    consumer = _consumer(monkeypatch)
    task_a = ToolCall(
        id="filter_a",
        function="Task",
        arguments={
            "prompt": _TASK_PROMPT,
            "subagent_type": "Explore",
            "run_in_background": True,
        },
    )
    task_b = ToolCall(
        id="normal_b",
        function="Task",
        arguments={"prompt": _TASK_PROMPT, "subagent_type": "general-purpose"},
    )
    seen: list[AgentBridgeContext | None] = []

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        seen.append(current_agent_bridge_context())
        if messages[-1].text == "spawn a":
            return ModelOutput.from_message(
                ChatMessageAssistant(content="", tool_calls=[task_a])
            )
        if messages[-1].text == "spawn b":
            return None
        return ModelOutput.from_content(model.name, "done")

    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_message(
                ChatMessageAssistant(content="", tool_calls=[task_b])
            )
        ],
    )
    bridge = AgentBridge(
        AgentState(messages=[]),
        filter=classify_filter(
            pin_system_prompt_filter(lambda: "session", user_filter),
            consumer.classify,
            consumer.on_filter_output,
        ),
        model_event_sink=consumer,
    )
    for text, slug in [
        ("spawn a", consumer._models.presented),
        ("spawn b", consumer._models.presented),
        (_TASK_PROMPT, consumer._models.subagent),
    ]:
        messages: list[ChatMessage] = [ChatMessageUser(content=text)]
        await bridge_generate(bridge, model, messages, [], None, GenerateConfig(), slug)
        if text == "spawn a":
            consumer.process_jsonl_line(_tool_result_line("filter_a"))

    assert seen[-1] == AgentBridgeContext("subagent")


class _BridgeCaptured(Exception):
    pass


async def test_claude_code_wires_filter_output_tracking(monkeypatch: Any) -> None:
    """claude_code() hands the bridge a filter that reports outputs to its sink."""
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from inspect_ai.agent import AgentState
    from inspect_ai.model import ChatMessage, GenerateInput, Model
    from inspect_ai.tool import ToolChoice, ToolInfo
    from inspect_swe._claude_code import claude_code as claude_code_module

    monkeypatch.setattr(live_consumer_module, "transcript", lambda: _TranscriptStub())
    captured: dict[str, Any] = {}

    def fake_bridge(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _BridgeCaptured()

    @asynccontextmanager
    async def fake_checkpointer() -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(claude_code_module, "checkpointer", fake_checkpointer)
    monkeypatch.setattr(claude_code_module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(claude_code_module, "sandbox_env", lambda *_: AsyncMock())

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        task = ToolCall(
            id="toolu_a", function="Task", arguments={"prompt": _TASK_PROMPT}
        )
        return ModelOutput.from_message(
            ChatMessageAssistant(content="", tool_calls=[task])
        )

    agent = claude_code_module.claude_code(filter=user_filter, model="mockllm/model")
    with pytest.raises(_BridgeCaptured):
        await agent(AgentState(messages=[]))

    with bridged_request_scope("slug"):
        await captured["filter"](
            get_model("mockllm/model"),
            [ChatMessageUser(content="go")],
            [],
            None,
            GenerateConfig(),
        )
    assert list(captured["model_event_sink"]._open_agents) == ["toolu_a"]


# ---------------------------------------------------------------------------
# filter context and span placement agree (real bridge_generate, real
# transcript, inspect_ai's own generate: on_start, then on_pending)
# ---------------------------------------------------------------------------


_SUMMARY = "Summary: look into the integration failure."


async def _generate_through_bridge(
    consumer: LiveConsumer,
    text: str,
    slug: str,
    rewrite: str | None = None,
) -> tuple[AgentBridgeContext | None, ModelEvent]:
    """Send one request through the bridge with claude_code's filter wiring.

    The user filter records the context it saw and, when `rewrite` is given,
    returns a GenerateInput replacing the request's messages with that text.
    Returns the context and the request's recorded ModelEvent.
    """
    from inspect_ai.agent import AgentState, current_agent_bridge_context
    from inspect_ai.agent._bridge.types import AgentBridge
    from inspect_ai.agent._bridge.util import bridge_generate
    from inspect_ai.log import transcript
    from inspect_ai.model import ChatMessage, GenerateInput, Model
    from inspect_ai.tool import ToolChoice, ToolInfo
    from inspect_swe._util.agentcontext import classify_filter

    seen: list[AgentBridgeContext | None] = []

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        seen.append(current_agent_bridge_context())
        if rewrite is None:
            return None
        return GenerateInput(
            input=[ChatMessageUser(content=rewrite)],
            tools=tools,
            tool_choice=tool_choice,
            config=config,
        )

    bridge = AgentBridge(
        AgentState(messages=[]),
        filter=classify_filter(
            user_filter, consumer.classify, consumer.on_filter_output
        ),
        model_event_sink=consumer,
    )
    messages: list[ChatMessage] = [ChatMessageUser(content=text)]
    await bridge_generate(
        bridge, get_model("mockllm/model"), messages, [], None, GenerateConfig(), slug
    )
    [event] = [e for e in transcript().events if isinstance(e, ModelEvent)][-1:]
    return seen[-1], event


def _live_consumer() -> LiveConsumer:
    from inspect_ai.log._transcript import Transcript, init_transcript

    init_transcript(Transcript())
    return LiveConsumer(resolve_claude_code_models("mockllm/model", None))


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("slug", ["subagent", "some-unrecognized-slug"])
async def test_detached_task_s_request_stays_off_a_later_task_s_span(
    slug: str,
) -> None:
    """Background Task A returned, Task B launched with the same prompt.

    A request carrying that prompt may be A's, so it is a sub-agent's (by
    slug, or by the prompt match) with no identity, and is not placed in B's
    span either.
    """
    from inspect_ai.util._span import current_span_id, span

    consumer = _live_consumer()
    async with span("outer", type="agent"):
        outer = current_span_id()
        _spawn_typed(consumer, "cc_a", _TASK_PROMPT, "Explore")
        consumer.process_jsonl_line(_tool_result_line("cc_a"))
        _spawn_typed(consumer, "cc_b", _TASK_PROMPT, "general-purpose")
        context, event = await _generate_through_bridge(
            consumer,
            _TASK_PROMPT,
            consumer._models.subagent if slug == "subagent" else slug,
        )
    assert context == AgentBridgeContext("subagent")
    assert event.span_id == outer


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_rewritten_input_keeps_the_span_the_filter_saw() -> None:
    """A filter that rewrites the request away from the Task prompt.

    The generation is placed where the request was classified (the Task's
    span), not re-attributed from the rewritten messages.
    """
    from inspect_ai.util._span import span

    consumer = _live_consumer()
    async with span("outer", type="agent"):
        _spawn_typed(consumer, "cc_child", _TASK_PROMPT, "Explore")
        context, event = await _generate_through_bridge(
            consumer,
            _TASK_PROMPT,
            "some-unrecognized-slug",
            rewrite=_SUMMARY,
        )
    assert context == AgentBridgeContext(
        "subagent", subagent_id="cc_child", subagent_type="Explore"
    )
    assert event.input[-1].text == _SUMMARY
    assert event.span_id == "agent-cc_child"


@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_rewritten_input_root_request_stays_on_root() -> None:
    """The converse: a root request rewritten to quote the Task prompt."""
    from inspect_ai.util._span import current_span_id, span

    consumer = _live_consumer()
    async with span("outer", type="agent"):
        outer = current_span_id()
        _spawn_typed(consumer, "cc_child", _TASK_PROMPT, "Explore")
        context, event = await _generate_through_bridge(
            consumer, "keep going", "some-unrecognized-slug", rewrite=_TASK_PROMPT
        )
    assert context == AgentBridgeContext("unknown")
    assert event.span_id == outer

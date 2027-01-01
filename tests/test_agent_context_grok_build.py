"""Agent-context wiring for Grok Build, on request shapes captured from 2.0.31."""

from typing import Any

import pytest
from inspect_ai.agent import (
    AgentBridgeContext,
    AgentState,
    current_agent_bridge_context,
)
from inspect_ai.agent._bridge.context import bridged_request_scope
from inspect_ai.event import ModelEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.event._timeline import TimelineSpan, timeline_build
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    GenerateFilter,
    GenerateInput,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.model._model import use_model_event_sink
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo
from inspect_ai.util import span
from inspect_ai.util._span import current_span_id
from inspect_swe._grok_build.agentcontext import (
    _HIDDEN_CONTENT,
    COMPACTION_SYSTEM_PREFIX,
    TITLE_SYSTEM_PREFIX,
    grok_classifier,
    grok_filter,
    is_internal_conversation,
)
from inspect_swe._grok_build.grok_build import (
    _has_scoreable_output,
    _own_conversation,
)
from inspect_swe._grok_build.spans import TITLE_SPAN_NAME, TitleSpans
from inspect_swe._util.agentcontext import ModelFilter
from pydantic import TypeAdapter
from pydantic_core import to_json

PROMPT = 'Fix "the bug"\nin $HOME'
SHELL = ToolInfo(name="Shell", description="Run a command.")
TITLE = ToolInfo(name="session_title", description="Set the title.")

SYSTEM = ChatMessageSystem(content="You are Grok, powered by mockllm.")
AGENT: list[ChatMessage] = [
    SYSTEM,
    ChatMessageUser(content="<user_info>\nOS: linux\n</user_info>"),
    ChatMessageUser(content=f"<user_query>\n{PROMPT}\n</user_query>"),
]


REJECTION: list[ChatMessage] = [
    ChatMessageAssistant(content="", tool_calls=[ToolCall("1", "session_title", {})]),
    ChatMessageTool(content="", tool_call_id="1", function="session_title"),
]


def _pair(system: str, user: str = PROMPT) -> list[ChatMessage]:
    return [ChatMessageSystem(content=system), ChatMessageUser(content=user)]


def _title() -> list[ChatMessage]:
    return _pair(f"{TITLE_SYSTEM_PREFIX} Be brief.")


def _compaction() -> list[ChatMessage]:
    return _pair(f"{COMPACTION_SYSTEM_PREFIX} Be complete.")


@pytest.mark.parametrize(
    ("messages", "tools", "kind"),
    [
        (AGENT, [SHELL], "root"),
        (_title(), [TITLE], "utility"),
        (_compaction(), [], "utility"),
        # asked again after an approval policy rejected the title
        ([*_title(), *REJECTION], [TITLE], "utility"),
        ([*_title(), *REJECTION, *REJECTION], [TITLE], "utility"),
        ([*_title(), ChatMessageUser(content="more")], [TITLE], "root"),
        # each prompt quoted where the agent, its task or a tool can put it
        (_pair("You are Grok.", TITLE_SYSTEM_PREFIX), [SHELL], "root"),
        (_pair("You are Grok.", COMPACTION_SYSTEM_PREFIX), [SHELL], "root"),
        (_pair(f"Rules: {COMPACTION_SYSTEM_PREFIX}"), [SHELL], "root"),
        (
            [
                *AGENT,
                ChatMessageAssistant(content=TITLE_SYSTEM_PREFIX),
                ChatMessageTool(content=COMPACTION_SYSTEM_PREFIX, tool_call_id="1"),
            ],
            [SHELL],
            "root",
        ),
        # the right text in a request that has the agent's tools
        (_title(), [SHELL, TITLE], "root"),
        (_compaction(), [SHELL], "root"),
        # the right shape with other text
        (_pair("You are Grok."), [TITLE], "root"),
        (_pair("You are Grok."), [], "unknown"),
        ([*_compaction(), ChatMessageUser(content="more")], [], "unknown"),
        ([], [], "unknown"),
    ],
)
def test_classifier(
    messages: list[ChatMessage], tools: list[ToolInfo], kind: str
) -> None:
    assert grok_classifier(None, messages, tools).kind == kind


async def _invoke(
    user_filter: GenerateFilter | None,
    messages: list[ChatMessage],
    tools: list[ToolInfo],
) -> tuple[ModelOutput | GenerateInput | None, AgentBridgeContext | None]:
    with bridged_request_scope("slug"):
        result = await grok_filter(user_filter)(
            get_model("mockllm/model"), messages, tools, None, GenerateConfig()
        )
        return result, current_agent_bridge_context()


async def test_context_is_set_without_a_user_filter() -> None:
    messages = list(AGENT)
    result, context = await _invoke(None, messages, [SHELL])
    assert result is None
    assert context == AgentBridgeContext("root")
    assert messages == AGENT


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize(
    ("request_messages", "tools"), [(_title(), [TITLE]), (_compaction(), [])]
)
async def test_internal_call_is_hidden_from_tracking_only(
    request_messages: list[ChatMessage], tools: list[ToolInfo], saved: bool
) -> None:
    """The bridge must not take the call for the main thread; the model must see it."""
    tracked = list(request_messages)
    result, context = await _invoke(None, tracked, tools)
    assert context == AgentBridgeContext("utility")
    assert not any(PROMPT in message.text for message in tracked)
    assert isinstance(result, GenerateInput)
    assert result.input == request_messages

    # a refusal retry runs the filter again on the list it edited, which may have
    # been saved and loaded in between
    if saved:
        tracked = TypeAdapter(list[ChatMessage]).validate_json(
            to_json(tracked, exclude_none=True)
        )
    again, context = await _invoke(None, tracked, tools)
    assert context == AgentBridgeContext("utility")
    assert isinstance(again, GenerateInput)
    assert again.input == request_messages


async def test_a_rejected_title_is_retried_with_its_real_text() -> None:
    """The bridge appends the rejection to the list the filter edited."""
    tracked = _title()
    await _invoke(None, tracked, [TITLE])
    retry = [*tracked, *REJECTION]
    result, context = await _invoke(None, retry, [TITLE])
    assert context == AgentBridgeContext("utility")
    assert isinstance(result, GenerateInput)
    assert [m.text for m in result.input] == [
        *(m.text for m in _title()),
        *(m.text for m in REJECTION),
    ]
    assert is_internal_conversation(retry)


async def test_a_placeholder_never_reaches_the_model() -> None:
    """Even if a retry has a shape the classifier doesn't know."""
    tracked = _title()
    await _invoke(None, tracked, [TITLE])
    messages = [*tracked, ChatMessageUser(content="more")]
    seen: list[ChatMessage] = []

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> None:
        seen.extend(messages)

    result, _ = await _invoke(user_filter, messages, [TITLE])
    # the bridge sends the list itself when the filter returns nothing
    assert result is None
    assert [m.text for m in messages] == [*(m.text for m in _title()), "more"]
    assert seen == messages
    assert not is_internal_conversation(messages)


@pytest.mark.parametrize("returns", ["output", "input"])
@pytest.mark.parametrize(
    ("messages", "tools", "kind"),
    [(AGENT, [SHELL], "root"), (_title(), [TITLE], "utility")],
)
async def test_user_filter_sees_the_context_and_its_result_is_kept(
    returns: str, messages: list[ChatMessage], tools: list[ToolInfo], kind: str
) -> None:
    seen: list[Any] = []
    output = ModelOutput.from_content("mockllm/model", "from filter")

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        seen.append((current_agent_bridge_context(), list(messages)))
        if returns == "output":
            return output
        return GenerateInput(messages, tools, tool_choice, GenerateConfig(seed=7))

    result, _ = await _invoke(user_filter, list(messages), tools)
    assert seen == [(AgentBridgeContext(kind), messages)]  # type: ignore[arg-type]
    if returns == "output":
        assert result is output
    else:
        assert isinstance(result, GenerateInput)
        assert result.input == messages and result.config.seed == 7


async def test_main_requests_are_reported_and_internal_ones_are_marked() -> None:
    main_requests: list[int] = []
    wrapped = grok_filter(None, lambda: main_requests.append(1))
    title, agent = _title(), list(AGENT)
    with bridged_request_scope("slug"):
        # the last has neither tools nor a known shape
        for messages, tools in [(title, [TITLE]), (agent, [SHELL]), (list(AGENT), [])]:
            await wrapped(
                get_model("mockllm/model"), messages, tools, None, GenerateConfig()
            )
    assert len(main_requests) == 1
    assert is_internal_conversation(title)
    assert not is_internal_conversation(agent)


def test_only_the_main_threads_last_response_is_scoreable() -> None:
    truncated = ModelOutput.from_content("m", "partial", stop_reason="max_tokens")
    before = ModelOutput.from_content("m", "before")
    title = _title()
    title[1] = ChatMessageUser(
        content="[Grok Build internal request]", metadata={_HIDDEN_CONTENT: title[1]}
    )

    def scoreable(
        messages: list[ChatMessage], output: ModelOutput, previous: ModelOutput
    ) -> bool:
        state = AgentState(messages=messages)
        state.output = output
        return _has_scoreable_output(state, previous)

    assert scoreable(AGENT, truncated, before)
    # the CLI asked again after this response, and got nothing
    assert not scoreable(AGENT, truncated, truncated)
    # only the title call has been answered
    assert not scoreable(title, truncated, before)
    # an ordinary answer doesn't excuse a failed run
    assert not scoreable(AGENT, ModelOutput.from_content("m", "x"), before)


@pytest.mark.parametrize("answered", [False, True])
async def test_an_early_exit_does_not_leave_the_title_as_the_conversation(
    answered: bool,
) -> None:
    """A limit can end the sample when only the title call has a response."""
    before: list[ChatMessage] = [ChatMessageUser(content=PROMPT)]
    state = AgentState(messages=before)
    title = _title()
    await _invoke(None, title, [TITLE])
    with pytest.raises(TimeoutError):
        async with _own_conversation(state) as keep:
            if answered:
                state.messages = AGENT
                state.output = ModelOutput.from_content("m", "answer")
                keep()
            state.messages = [*title, *REJECTION[:1]]
            state.output = ModelOutput.from_content("m", "title")
            # the bridge still tracks the title when the agent asks
            keep()
            raise TimeoutError
    assert state.messages == (AGENT if answered else before)
    assert state.output.completion == ("answer" if answered else "")


async def test_an_early_exit_keeps_the_agents_conversation() -> None:
    state = AgentState(messages=[ChatMessageUser(content=PROMPT)])
    with pytest.raises(TimeoutError):
        async with _own_conversation(state):
            state.messages = AGENT
            raise TimeoutError
    assert state.messages == AGENT


@pytest.mark.parametrize("title_first", [True, False])
async def test_title_call_does_not_make_the_answer_a_utility_call(
    title_first: bool,
) -> None:
    """The CLI makes both calls at once, so either can be recorded first."""
    log = Transcript()
    init_transcript(log)

    def respond(
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        if tools == [TITLE]:
            return ModelOutput.for_tool_call("m", "session_title", {})
        if len(input) > len(AGENT):
            return ModelOutput.from_content("m", "the answer")
        return ModelOutput.for_tool_call("m", "Shell", {})

    model = get_model("mockllm/model", custom_outputs=respond, memoize=False)

    async def request(
        filter: ModelFilter,
        sink: TitleSpans,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
    ) -> None:
        with bridged_request_scope("bridge"), use_model_event_sink(sink):
            result = await filter(model, messages, tools, None, GenerateConfig())
            if isinstance(result, GenerateInput):
                messages = result.input
            await model.generate(messages, tools)

    async with span("Grok Build", type="agent"):
        async with TitleSpans() as sink:
            filter = grok_filter(None, title_spans=sink)
            first = [(_title(), [TITLE]), (list(AGENT), [SHELL])]
            for messages, tools in first if title_first else reversed(first):
                await request(filter, sink, messages, tools)
            follow_up = [*AGENT, ChatMessageAssistant(content="working")]
            await request(filter, sink, follow_up, [SHELL])

    for event in log.events:
        if isinstance(event, ModelEvent):
            event.origin = "agent"  # as in a running sample

    def walk(node: TimelineSpan) -> list[TimelineSpan]:
        children = [c for c in node.content if isinstance(c, TimelineSpan)]
        return [node, *(s for child in children for s in walk(child))]

    calls = {
        node.name: (
            node.utility,
            sum(
                isinstance(getattr(i, "event", None), ModelEvent) for i in node.content
            ),
        )
        for node in walk(timeline_build(list(log.events)).root)
    }
    assert calls[TITLE_SPAN_NAME] == (True, 1)
    assert calls["grok build"] == (False, 2)
    assert "utility" not in calls


def _balance(log: Transcript) -> tuple[list[str], list[str]]:
    """The title spans begun and ended so far."""
    begun = [
        e.id
        for e in log.events
        if isinstance(e, SpanBeginEvent) and e.name == TITLE_SPAN_NAME
    ]
    return begun, [
        e.id for e in log.events if isinstance(e, SpanEndEvent) and e.id in begun
    ]


def _event(error: str | None = None) -> ModelEvent:
    return ModelEvent(
        model="m",
        input=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=ModelOutput(),
        error=error,
    )


@pytest.mark.parametrize("has_on_start", [True, False])
async def test_a_retried_title_call_keeps_its_span(has_on_start: bool) -> None:
    """One span per call, whether or not inspect_ai calls `on_start`."""
    log = Transcript()
    init_transcript(log)
    async with span("Grok Build", type="agent"), TitleSpans() as sink:
        outer = current_span_id()
        with bridged_request_scope("bridge"):
            sink.mark_title()
            placed = sink.on_start([]) if has_on_start else None
            events = [_event("overloaded"), _event()]
            for event in events:
                # as inspect_ai creates each attempt's event
                event.span_id = placed or outer
                sink.on_pending(event)
                sink.on_complete(event)
        begun, ended = _balance(log)
        assert len(begun) == 1 and begun == ended
        assert [event.span_id for event in events] == begun * 2
        assert placed in (None, begun[0])
        [begin] = [
            e for e in log.events if isinstance(e, SpanBeginEvent) and e.id == begun[0]
        ]
        assert begin.parent_id == outer

        # another title call has another span
        with bridged_request_scope("bridge"):
            sink.mark_title()
            assert sink.on_start([]) not in (None, *begun)
    begun, ended = _balance(log)
    assert len(begun) == 2 and begun == ended


async def test_reset_closes_the_spans_of_unfinished_title_calls() -> None:
    log = Transcript()
    init_transcript(log)
    async with TitleSpans() as sink:
        late = _event()
        with bridged_request_scope("bridge"):
            sink.mark_title()
            late.span_id = sink.on_start([])
            sink.on_pending(late)
        with bridged_request_scope("bridge"):
            sink.mark_title()
            sink.on_start([])
        begun, ended = _balance(log)
        assert len(begun) == 2 and ended == []
        sink.reset()
        # innermost first, and once only
        assert _balance(log)[1] == begun[::-1]
        sink.on_complete(late)
        sink.reset()
    assert _balance(log) == (begun, begun[::-1])


async def test_only_title_calls_get_a_span() -> None:
    log = Transcript()
    init_transcript(log)
    async with TitleSpans() as sink:
        with bridged_request_scope("bridge"):
            assert sink.on_start([]) is None
            event = _event()
            event.span_id = "outer"
            sink.on_pending(event)
            sink.on_complete(event)
    assert event.span_id == "outer"
    assert _balance(log) == ([], [])

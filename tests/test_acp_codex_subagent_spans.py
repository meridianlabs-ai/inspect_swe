"""Sub-agent spans of the interactive (ACP) Codex agent (#210).

Each test runs the real agent (`ACPAgent.__call__` and `CodexCli._start_agent`)
in a real transcript, against a fake ACP adapter and a fake sandbox. The fake
bridge has the lifecycle of inspect_ai's `sandbox_agent_bridge` (requests run in
its task group, which it cancels on exit) and serves each request through the
real `bridge_generate`, with the filter and sink the agent passed. The requests
are built by hand in the shapes `test_codex_subagent_spans.py` uses; none was
recorded from an ACP session. No sandbox, no Docker, no API keys.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import anyio
import anyio.abc
import pytest
from inspect_ai.agent import (
    AgentBridgeContext,
    AgentState,
    current_agent_bridge_context,
)
from inspect_ai.agent._bridge.sandbox.types import SandboxAgentBridge
from inspect_ai.agent._bridge.util import bridge_generate
from inspect_ai.event import Event, ModelEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.log._transcript import Transcript, init_transcript, transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    GenerateFilter,
    GenerateInput,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo
from inspect_ai.util import Store
from inspect_ai.util._anyio import inner_exception
from inspect_ai.util._sandbox.context import (
    sandbox_default_context_var,
    sandbox_environments_context_var,
)
from inspect_ai.util._span import current_span_id, span
from inspect_ai.util._store import init_subtask_store
from inspect_swe import is_root_agent
from inspect_swe.acp import agent as acp_agent
from inspect_swe.acp._agents.codex_cli import codex_cli as acp_codex_cli
from inspect_swe.acp._agents.codex_cli.codex_cli import CodexCli
from inspect_swe.acp.client import ACPError
from inspect_swe.acp.transport import ErrorInfo

from tests.test_codex_subagent_spans import (
    _agent_message_user,
    _spawn_result_tool_message,
    _v1_completion_carrier,
    _v1_spawn_call,
    _v2_spawn_call,
)

PROMPT = "write a fizzbuzz program and save it to /tmp/fizzbuzz.py"
GO = ChatMessageUser(content="go")


class _Traffic:
    """One delegation as Codex sends it: the spawn, the child, the completion."""

    def __init__(self, version: str) -> None:
        if version == "v1":
            self.spawn = _v1_spawn_call("call_1", PROMPT)
            self.child: list[ChatMessage] = [ChatMessageUser(content=PROMPT)]
            result = '{"agent_id":"thread_abc","nickname":"Explorer"}'
            completion = _v1_completion_carrier("wait_agent", "thread_abc")
            self.context = AgentBridgeContext(
                "subagent", subagent_id="call_1", subagent_type="explore"
            )
        else:
            self.spawn = _v2_spawn_call("call_1", "worker")
            self.child = [_agent_message_user("/root", "/root/worker")]
            result = '{"task_name":"/root/worker"}'
            completion = _agent_message_user(
                "/root/worker", "/root", "FINAL_ANSWER", "written"
            )
            self.context = AgentBridgeContext("subagent", subagent_id="/root/worker")
        # root's requests while the child runs, and once it is done
        self.waiting: list[ChatMessage] = [
            GO,
            ChatMessageAssistant(content="", tool_calls=[self.spawn]),
            _spawn_result_tool_message("call_1", result),
        ]
        self.done: list[ChatMessage] = [*self.waiting, completion]


@pytest.fixture(params=["v1", "v2"])
def traffic(request: pytest.FixtureRequest) -> _Traffic:
    return _Traffic(request.param)


class _Adapter:
    """Fake sandbox side: the ACP connection, and the CLI's model requests."""

    def __init__(self) -> None:
        self.exited: asyncio.Future[None]
        self.error_info: ErrorInfo
        self.bridge: SandboxAgentBridge
        self.model: Model
        self.requests: anyio.abc.TaskGroup

    async def initialize(self, **kwargs: Any) -> None:
        pass

    async def new_session(self, **kwargs: Any) -> Any:
        return SimpleNamespace(session_id="session")

    @asynccontextmanager
    async def connection(self, proc: Any) -> AsyncIterator[Any]:
        self.exited = asyncio.get_running_loop().create_future()
        self.error_info = ErrorInfo()
        self.error_info.exit_code = 0
        yield self, self.exited, self.error_info

    @asynccontextmanager
    async def sandbox_agent_bridge(
        self, state: AgentState, **options: Any
    ) -> AsyncIterator[SandboxAgentBridge]:
        self.model = options["model_resolver"]("any")
        self.bridge = SandboxAgentBridge(
            state=state,
            filter=options["filter"],
            retry_refusals=options["retry_refusals"],
            compaction=None,
            port=options["port"],
            model=None,
            model_event_sink=options.get("model_event_sink"),
        )
        try:
            async with anyio.create_task_group() as tg:
                self.requests = tg
                try:
                    yield self.bridge
                finally:
                    tg.cancel_scope.cancel()
        except Exception as ex:
            raise inner_exception(ex) from None

    async def request(self, messages: list[ChatMessage]) -> ModelOutput:
        """Serve one model request in the bridge's task group, as inspect_ai does."""
        served: list[ModelOutput | Exception] = []
        done = anyio.Event()

        async def serve() -> None:
            try:
                output, _ = await bridge_generate(
                    self.bridge,
                    self.model,
                    messages,
                    [],
                    None,
                    GenerateConfig(),
                    self.model.canonical_name(),
                )
                served.append(output)
            except Exception as ex:
                served.append(ex)
            done.set()

        self.requests.start_soon(serve)
        await done.wait()
        if isinstance(served[0], Exception):
            raise served[0]
        return served[0]


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Adapter]:
    fake = _Adapter()
    monkeypatch.setattr(acp_agent, "sample_active", lambda: object())
    monkeypatch.setattr(acp_agent, "acp_connection", fake.connection)
    for name, replacement in {
        "sandbox_agent_bridge": fake.sandbox_agent_bridge,
        "sandbox_exec": AsyncMock(return_value="/work"),
        "ensure_codex_acp_setup": AsyncMock(return_value=("codex-acp", "/node/node")),
    }.items():
        monkeypatch.setattr(acp_codex_cli, name, replacement)
    init_subtask_store(Store())
    init_transcript(Transcript())
    environments = sandbox_environments_context_var.set({"default": AsyncMock()})
    default = sandbox_default_context_var.set("default")
    try:
        yield fake
    finally:
        sandbox_default_context_var.reset(default)
        sandbox_environments_context_var.reset(environments)


Reply = ModelOutput | Exception | Callable[[], Awaitable[ModelOutput]]


def _agent(replies: list[Reply], filter: GenerateFilter | None = None) -> CodexCli:
    """The agent, on a model that gives `replies` in order (raising exceptions)."""
    remaining = iter(replies)

    async def reply(*args: Any) -> ModelOutput:
        value = next(remaining)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, ModelOutput) else await value()

    model = get_model("mockllm/model", custom_outputs=reply, memoize=False)
    return CodexCli(model=model, cwd="/work", filter=filter)


Seen = list[tuple[AgentBridgeContext | None, bool]]


def _recording_filter(seen: Seen) -> GenerateFilter:
    """A user filter that records each request's context and `is_root_agent()`."""

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        seen.append((current_agent_bridge_context(), is_root_agent()))
        return None

    return user_filter


def _calls(*tool_calls: ToolCall) -> ModelOutput:
    return ModelOutput.from_message(
        ChatMessageAssistant(content="", tool_calls=list(tool_calls))
    )


def _text(text: str) -> ModelOutput:
    return ModelOutput.from_content("mockllm/model", text)


@asynccontextmanager
async def _session(agent: CodexCli) -> AsyncIterator[str]:
    """Run the agent in its own span; yield that span's id, then cancel the agent."""
    async with span("codex", type="agent"):
        outer = current_span_id()
        assert outer is not None
        async with anyio.create_task_group() as tg:
            tg.start_soon(agent, AgentState(messages=[]))
            while agent.conn is None:
                await anyio.sleep(0)
            yield outer
            tg.cancel_scope.cancel()


def _events(kind: type[Any]) -> list[Any]:
    return [e for e in transcript().events if isinstance(e, kind)]


def _placed() -> list[str | None]:
    """The span of each model call, in the order they started."""
    return [e.span_id for e in _events(ModelEvent)]


def _child_spans() -> list[str]:
    """How the sub-agent's spans open and close, in transcript order."""
    marks = {SpanBeginEvent: "begin", SpanEndEvent: "end"}
    events: list[Event] = list(transcript().events)
    return [
        marks[type(e)]
        for e in events
        if isinstance(e, SpanBeginEvent | SpanEndEvent) and e.id == "agent-call_1"
    ]


async def test_subagent_calls_are_recorded_in_their_own_span(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    agent = _agent([_calls(traffic.spawn), _text("a"), _text("b"), _text("done")])
    async with _session(agent) as outer:
        await adapter.request([GO])
        await adapter.request(traffic.child)
        await adapter.request([*traffic.child, ChatMessageAssistant(content="a")])
        assert _child_spans() == ["begin"]
        await adapter.request(traffic.done)
        # closed by the completion, not only by the end of the session
        assert _child_spans() == ["begin", "end"]

    assert _placed() == [outer, "agent-call_1", "agent-call_1", outer]
    (begin,) = [e for e in _events(SpanBeginEvent) if e.id == "agent-call_1"]
    assert (begin.type, begin.parent_id) == ("agent", outer)
    assert _child_spans() == ["begin", "end"]


async def test_filter_runs_with_the_requesting_agents_identity(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    seen: Seen = []
    agent = _agent(
        [_calls(traffic.spawn), _text("a"), _text("done")], _recording_filter(seen)
    )
    async with _session(agent):
        await adapter.request([GO])
        await adapter.request(traffic.child)
        await adapter.request(traffic.done)

    root = AgentBridgeContext("root")
    assert seen == [(root, True), (traffic.context, False), (root, True)]


async def test_root_request_while_a_subagent_runs_is_unknown_but_still_steered(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    """As for `codex_cli`: nothing in such a request proves it is root's."""
    seen: Seen = []
    agent = _agent([_calls(traffic.spawn), _text("waiting")], _recording_filter(seen))
    async with _session(agent) as outer:
        await adapter.request([GO])
        await adapter.request(traffic.waiting)
        assert _child_spans() == ["begin"]

    assert seen[1] == (AgentBridgeContext("unknown"), True)
    assert _placed() == [outer, outer]


async def test_filter_that_generates_is_tracked_like_the_bridge(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    """A filter's own generation is placed, and the spawns it returns tracked."""

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        return await model.generate(messages)

    agent = _agent([_calls(traffic.spawn), _text("a"), _text("done")], user_filter)
    async with _session(agent) as outer:
        await adapter.request([GO])
        await adapter.request(traffic.child)
        await adapter.request(traffic.done)

    assert _placed() == [outer, "agent-call_1", outer]
    assert _child_spans() == ["begin", "end"]


async def test_provider_error_does_not_end_the_subagent(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    """A failed call records an empty output that looks like a final reply."""
    agent = _agent(
        [_calls(traffic.spawn), ValueError("provider down"), _text("a"), _text("done")]
    )
    async with _session(agent):
        await adapter.request([GO])
        with pytest.raises(ValueError, match="provider down"):
            await adapter.request(traffic.child)
        failed = _events(ModelEvent)[-1]
        assert "provider down" in failed.error
        assert (failed.output.stop_reason, failed.output.completion) == ("stop", "")
        assert _child_spans() == ["begin"]

        # Codex retries, still as that sub-agent
        await adapter.request(traffic.child)
        assert _placed()[1:] == ["agent-call_1", "agent-call_1"]
        assert _child_spans() == ["begin"]
        await adapter.request(traffic.done)

    assert _child_spans() == ["begin", "end"]


@pytest.mark.parametrize("ending", ["cancelled", "adapter exits", "adapter fails"])
async def test_session_end_closes_open_subagent_spans(
    adapter: _Adapter, traffic: _Traffic, ending: str
) -> None:
    agent = _agent([_calls(traffic.spawn), _text("a")])

    async def run() -> None:
        async with span("codex", type="agent"):
            if ending == "adapter fails":
                with pytest.raises(ACPError, match="active_session"):
                    await agent(AgentState(messages=[]))
            else:
                await agent(AgentState(messages=[]))

    async with anyio.create_task_group() as tg:
        tg.start_soon(run)
        while agent.conn is None:
            await anyio.sleep(0)
        await adapter.request([GO])
        await adapter.request(traffic.child)
        assert _child_spans() == ["begin"]
        if ending == "cancelled":
            tg.cancel_scope.cancel()
        else:
            adapter.error_info.exit_code = 1 if ending == "adapter fails" else 0
            adapter.exited.set_result(None)

    assert _child_spans() == ["begin", "end"]
    # inside the agent's own span, which closes after it
    assert [e.id for e in _events(SpanEndEvent)][0] == "agent-call_1"


async def test_call_in_flight_at_session_end_completes_in_its_span(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    """The spans close only once the bridge has ended the calls it was serving."""
    started = anyio.Event()

    async def never() -> ModelOutput:
        started.set()
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    updated: list[Any] = []
    agent = _agent([_calls(traffic.spawn), never])
    async with _session(agent):
        await adapter.request([GO])
        adapter.requests.start_soon(adapter.request, traffic.child)
        await started.wait()
        event = _events(ModelEvent)[-1]
        assert event.pending
        update = transcript()._event_updated

        def record_update(event: Any) -> None:
            updated.append((event, _child_spans()))
            update(event)

        transcript()._event_updated = record_update  # type: ignore[method-assign]

    assert event.span_id == "agent-call_1"
    assert not event.pending and "cancelled" in event.error
    # its completion reached the transcript, and before the span closed
    assert updated == [(event, ["begin"])]
    assert _child_spans() == ["begin", "end"]


async def test_second_run_of_an_agent_starts_without_the_first_ones_subagents(
    adapter: _Adapter, traffic: _Traffic
) -> None:
    seen: Seen = []
    # both runs spawn the same sub-agent, and neither sees it finish
    replies: list[Reply] = [_calls(traffic.spawn), _text("a")]
    agent = _agent([*replies, *replies], _recording_filter(seen))
    outers = []
    for _ in range(2):
        async with _session(agent) as outer:
            outers.append(outer)
            await adapter.request([GO])
            await adapter.request(traffic.child)

    root = AgentBridgeContext("root")
    assert seen == [(root, True), (traffic.context, False)] * 2
    assert _placed() == [outers[0], "agent-call_1", outers[1], "agent-call_1"]
    assert _child_spans() == ["begin", "end"] * 2
    begins = [e for e in _events(SpanBeginEvent) if e.id == "agent-call_1"]
    assert [e.parent_id for e in begins] == outers

"""Conversion of Codex CLI rollout files to Scout/Inspect events.

Mirrors ``_claude_code/_events/events.py``: a ``_RolloutProcessor`` walks the
parsed rollout lines in file order, reconstructing what the model saw
(``accumulated_messages``) and emitting Inspect events:

- assistant-side response items (reasoning / assistant message / tool calls)
  are buffered and flushed into a single ``ModelEvent`` per model response
- ``function_call`` / ``function_call_output`` pairs (matched by ``call_id``)
  become tool spans: SpanBegin(type="tool") → ToolEvent → SpanEnd
- ``spawn_agent`` calls become agent spans with the child thread's events
  nested inside (loaded via a ``ChildThreadLoader`` callback — file-based in
  inspect_scout). A spawn made from inside another tool call (code mode's
  ``exec``) has no call of its own, and gets an agent span from its
  sub-agent activity event
- a review becomes an agent span with the reviewing thread's events nested
  inside. The parent's rollout names that thread on the review's own items,
  which paginated threads copy into it
- a sub-agent's rollout starts with a copy of its parent's history. Those
  lines become the sub-agent's model input and emit no events
- ``compacted`` items become ``CompactionEvent``s; accumulated messages are
  reset to the item's ``replacement_history`` (the exact post-compaction
  context). The model call that made the compaction comes first, as a
  ``ModelEvent`` with ``origin="compaction"`` and no output message, when
  the rollout has its usage record
- a tool call left without an output, by an interrupt or the end of the
  thread's lines, is answered ``aborted`` in the model's next input, as codex
  answers it
- an item whose line marks it as what a compaction's call returned is
  neither a model response nor a message
- ``thread_rolled_back`` (undo) truncates accumulated messages so subsequent
  ``ModelEvent.input`` reflects what the model actually saw; already-emitted
  events stay in the timeline with an InfoEvent marking the boundary
- a ``token_usage_record`` line ends a model response and supplies its
  usage. Lines written before codex had these records have none: there any
  other line ends the response, and its usage is looked ahead in the
  ``token_count`` events so the ModelEvent is complete when yielded
  (consumers may serialize events as they stream)
- a ``token_usage_record`` line with no item of a response before it, and
  that no compaction claims, becomes a ``ModelEvent`` with its usage and no
  output message, so the thread's tokens add up to codex's total

Unlike Claude Code there is no uuid/parentUuid tree (rollouts are
append-ordered) and no shared-id consolidation (one model response is a run
of consecutive assistant-side items).

``consumer.py`` builds the same agent spans and compaction events for a live
run, from the bridge's model events. A change in how Codex spawns agents or
compacts needs both.
"""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from logging import getLogger
from pathlib import PurePosixPath
from typing import Any, Literal, NamedTuple, Protocol, TypeGuard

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
    Content,
    ContentText,
    ContentToolUse,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.model._generate_config import GenerateConfig
from inspect_ai.model._model_output import ChatCompletionChoice
from inspect_ai.tool._tool import ToolResult
from inspect_ai.tool._tool_call import ToolCall, ToolCallError

from .detection import JSON_READ_ERRORS, SPAWN_AGENT
from .rollout_extraction import (
    BASE_INSTRUCTIONS_KIND,
    agent_message,
    content_items_to_content,
    custom_tool_call,
    function_tool_call,
    history_to_messages,
    is_instruction_message,
    output_to_result,
    parse_timestamp,
    reasoning_to_content,
    starts_user_turn,
    usage_from_token_info,
    usage_from_tokens,
)
from .rollout_models import (
    CompactedEvent,
    ResponseAgentMessage,
    ResponseCompaction,
    ResponseCustomToolCall,
    ResponseCustomToolCallOutput,
    ResponseFunctionCall,
    ResponseFunctionCallOutput,
    ResponseItem,
    ResponseLocalShellCall,
    ResponseMessage,
    ResponseReasoning,
    ResponseWebSearchCall,
    ReviewModeEvent,
    RolloutEvent,
    SessionMetaEvent,
    SubAgentActivityEvent,
    ThreadRolledBackEvent,
    TokenCountEvent,
    TokenUsageRecord,
    TurnAbortedEvent,
    TurnCompleteEvent,
    TurnContextEvent,
    TurnItemEvent,
)
from .toolview import tool_view

logger = getLogger(__name__)

CODEX_EVENT_SOURCE = "codex_cli"

# Sentinel timestamp for events with unparseable timestamps.
# Using epoch avoids extending timelines to the present day.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class ChildThreadLoader(Protocol):
    """Callback for loading a child thread's events.

    A child thread is a spawned sub-agent or a review. Implementations
    locate the child rollout file by thread id (inspect_scout loads from
    ``$CODEX_HOME/sessions``) and return its converted events for nesting
    under the parent's agent span.
    """

    async def __call__(self, thread_id: str, max_depth: int) -> list[Event]: ...


@dataclass
class _PendingCall:
    """A tool call awaiting its output item."""

    call_id: str
    function: str
    arguments: dict[str, Any]
    timestamp: datetime
    is_spawn: bool = False
    spawn_agent_type: str | None = None
    spawn_task_name: str | None = None


class _Buffered(NamedTuple):
    """An item of a model response, awaiting the response's ModelEvent."""

    item: ResponseItem
    timestamp: datetime


@dataclass
class _Review:
    """A review in progress."""

    started: datetime
    # The reviewing thread, once one of its items has named it
    thread_id: str | None = None


def _is_assistant_side(event: RolloutEvent) -> TypeGuard[ResponseItem]:
    """Whether this item is part of a model response (buffered)."""
    if isinstance(event, ResponseItem) and event.compaction_output:
        return False
    if isinstance(event, ResponseMessage):
        return event.role == "assistant"
    return isinstance(
        event,
        (
            ResponseReasoning,
            ResponseFunctionCall,
            ResponseLocalShellCall,
            ResponseCustomToolCall,
            ResponseWebSearchCall,
        ),
    )


def _str_arg(arguments: dict[str, Any], key: str) -> str | None:
    """A truthy tool-call argument as a string, else None."""
    value = arguments.get(key)
    return str(value) if value else None


def _spawn_result_thread_id(result: str) -> tuple[str | None, str | None]:
    """Extract (thread_id, nickname) from a spawn_agent tool result.

    V1 results carry ``{"agent_id": <thread uuid>, "nickname": ...}``; V2
    results carry ``{"task_name": "/root/<name>", "nickname": ...}`` with no
    thread id at all — the thread id then comes from the ``sub_agent_activity``
    event instead (the task path is not a rollout thread id, so unlike
    ``detection.spawn_result`` it is not used as one here).
    """
    try:
        data = json.loads(result)
    except (*JSON_READ_ERRORS, TypeError):
        return None, None
    if isinstance(data, dict):
        agent_id = data.get("agent_id")
        nickname = data.get("nickname")
        return (
            agent_id if isinstance(agent_id, str) and agent_id else None,
            nickname if isinstance(nickname, str) and nickname else None,
        )
    return None, None


class _RolloutProcessor:
    """Stateful conversion of parsed rollout events to Inspect events."""

    def __init__(
        self,
        thread_id: str | None = None,
        max_depth: int = 5,
        child_loader: ChildThreadLoader | None = None,
        legacy_until: int = 0,
        review_threads: dict[int, str] | None = None,
    ) -> None:
        self.thread_id = thread_id or "rollout"
        self.max_depth = max_depth
        self.child_loader = child_loader
        # Position where usage records start to end the model responses
        # (see ``_legacy_until``)
        self.legacy_until = legacy_until
        # Position of each review's start → the thread that did the review
        self.review_threads = review_threads or {}

        # The thread's base instructions, from ``session_meta`` (see ``request``)
        self.base_instructions: str | None = None
        # Ids of the messages codex wrote its base instructions as
        self.base_instructions_ids: set[str] = set()
        # Compactions so far. Each one starts a new history.
        self.compactions: int = 0
        self.accumulated_messages: list[ChatMessage] = []
        # Message id → its item's place in codex's history (see sampled_input)
        self.sequences: dict[str, int] = {}
        # Index into accumulated_messages where each genuine user turn began
        # (used to replay thread_rolled_back truncation).
        self.user_turn_starts: list[int] = []
        self.pending_calls: dict[str, _PendingCall] = {}
        # Spawn call id → the activity event that names its child thread
        self.spawned: dict[str, SubAgentActivityEvent] = {}
        # Spawns made from inside another tool call, awaiting their agent span
        self.script_spawns: list[tuple[SubAgentActivityEvent, datetime]] = []
        self.review: _Review | None = None
        # Set when a review has just ended: the assistant message that
        # follows is the review's result, which codex writes itself.
        self.review_result_next: bool = False
        # Buffered assistant-side items awaiting flush into one ModelEvent
        self.assistant_buffer: list[_Buffered] = []
        # Position in the rollout of the buffer's first item
        self.buffer_index: int = 0
        # Fallback ids issued for id-less web_search_call items. They carry
        # the thread id, so they stay unique when a child's events are nested.
        self.web_search_count: int = 0
        self.current_model: str | None = None
        # Size of the context at the latest model response
        self.context_tokens: int | None = None
        self.last_timestamp: datetime = _EPOCH

    def update_timestamp(self, event: RolloutEvent) -> datetime:
        """Parse and track the latest timestamp, ensuring monotonic ordering."""
        timestamp = parse_timestamp(event.timestamp) or self.last_timestamp
        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + timedelta(milliseconds=1)
        self.last_timestamp = timestamp
        return timestamp

    # ── ids ──────────────────────────────────────────────────────────────

    def position_id(self, index: int) -> str:
        """An id for the rollout event at ``index``, from the thread's id."""
        return f"{self.thread_id}-{index}"

    def item_id(self, item: ResponseItem, index: int) -> str:
        """The item's own id, or its position id if the file records none."""
        return item.id or self.position_id(index)

    def model_call_id(self, first_item: ResponseItem, index: int) -> str:
        """An id for the model call whose response starts with ``first_item``.

        Codex's items give a model call no id, so it takes its first item's.
        The thread id is added because a forked child's rollout repeats its
        parent's items, and both threads' calls land in one transcript.
        """
        if first_item.id:
            return f"{self.thread_id}-{first_item.id}"
        return self.position_id(index)

    def span_id(self, kind: str, key: str) -> str:
        """An id for one of this thread's spans.

        The thread id is added for the reason ``model_call_id`` gives: a
        forked child's rollout repeats its parent's calls.
        """
        return f"{kind}-{self.thread_id}-{key}"

    # ── model input ──────────────────────────────────────────────────────

    def accumulate(self, message: ChatMessage, item: ResponseItem) -> None:
        """Add a message the model sees, from the rollout item it came from."""
        if message.id and item.history_sequence is not None:
            self.sequences[message.id] = item.history_sequence
        self.accumulated_messages.append(message)

    def sampled_input(self) -> list[ChatMessage]:
        """The messages the buffered response's request held.

        Codex records input that arrives while a response is on its way,
        such as a message the user types mid-turn, before the response's
        own items. Those are the last messages here. The model sees them in
        its next request.
        """
        sampled = max(
            (
                buffered.item.sampled_through
                for buffered in self.assistant_buffer
                if buffered.item.sampled_through is not None
            ),
            default=None,
        )
        end = len(self.accumulated_messages)
        if sampled is not None:
            while end > 0 and self._sequence(end - 1) > sampled:
                end -= 1
        return self.request(self.accumulated_messages[:end])

    def request(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        """A request's messages, with the thread's base instructions first.

        Codex sends the instructions with every request. For a model that
        takes its tools incrementally it also writes them as a developer
        message (codex 0.165 on), marked as such, and a compaction keeps
        that message. A history without the message gets one here, with
        the text ``session_meta`` has.

        The message is known by its mark and not by its text: codex renders
        it for the model in use, which a thread can change.

        The message added here gets a new id in each history a compaction
        starts, as the one codex writes has: an importer that joins the
        histories then has no id twice.
        """
        if self.base_instructions is None or any(
            message.id in self.base_instructions_ids for message in messages
        ):
            return list(messages)
        message_id = f"{self.thread_id}-base-instructions"
        if self.compactions:
            message_id += f"-{self.compactions}"
        return [
            ChatMessageSystem(id=message_id, content=self.base_instructions),
            *messages,
        ]

    def _sequence(self, position: int) -> int:
        message_id = self.accumulated_messages[position].id
        return self.sequences.get(message_id, 0) if message_id else 0

    # ── assistant-side buffering ─────────────────────────────────────────

    def buffer_assistant(
        self, event: ResponseItem, timestamp: datetime, index: int
    ) -> None:
        """Buffer an assistant-side item for the next ModelEvent flush."""
        if not self.assistant_buffer:
            self.buffer_index = index
        self.assistant_buffer.append(_Buffered(event, timestamp))

    def ends_response(self, event: RolloutEvent, index: int) -> bool:
        """Whether a line that is not part of a model response ends one.

        Codex writes item and sub-agent events while a response is still
        arriving. Where a usage record ends the response, it writes
        ``token_count`` events then too.
        """
        if isinstance(event, (TurnItemEvent, SubAgentActivityEvent)):
            return False
        return not (isinstance(event, TokenCountEvent) and index >= self.legacy_until)

    def flush_model(
        self,
        usage: ModelUsage | None = None,
        model: str | None = None,
        completed: datetime | None = None,
    ) -> list[Event]:
        """Convert buffered assistant-side items into a ModelEvent.

        ``usage`` and ``model`` come from the response's usage record, or
        from the caller's lookahead to its ``token_count`` event, so the
        ModelEvent is complete when yielded. ``completed`` is when the usage
        record was written. Without one the response ends at its last item.

        A hosted ``web_search_call`` item is server tool use in the output
        message, as Inspect's OpenAI provider stores it: the API ran it and
        no output item answers it. Also registers pending tool calls for
        later matching by ``call_id``.
        """
        if not self.assistant_buffer:
            return []

        first = self.assistant_buffer[0]
        completed = completed or self.assistant_buffer[-1].timestamp
        model_input = self.sampled_input()
        model_call_id = self.model_call_id(first.item, self.buffer_index)
        content: list[Content] = []
        tool_calls: list[ToolCall] = []

        # A call starts when its own item was written: the response's first
        # item can be much earlier (reasoning comes first).
        for item, timestamp in self.assistant_buffer:
            if isinstance(item, ResponseReasoning):
                reasoning = reasoning_to_content(item)
                if reasoning is not None:
                    content.append(reasoning)
            elif isinstance(item, ResponseMessage):
                converted = content_items_to_content(item.content)
                if isinstance(converted, str):
                    if converted:
                        content.append(ContentText(text=converted))
                else:
                    content.extend(converted)
            elif isinstance(item, ResponseFunctionCall):
                call = function_tool_call(item.call_id, item.name, item.arguments)
                tool_calls.append(call)
                arguments = call.arguments
                is_spawn = item.name == SPAWN_AGENT
                self.pending_calls[item.call_id] = _PendingCall(
                    call_id=item.call_id,
                    function=item.name,
                    arguments=arguments,
                    timestamp=timestamp,
                    is_spawn=is_spawn,
                    spawn_agent_type=(
                        _str_arg(arguments, "agent_type") if is_spawn else None
                    ),
                    spawn_task_name=(
                        _str_arg(arguments, "task_name") if is_spawn else None
                    ),
                )
            elif isinstance(item, ResponseLocalShellCall):
                call_id = item.call_id or item.id or ""
                arguments = dict(item.action)
                arguments.pop("type", None)
                tool_calls.append(
                    ToolCall(id=call_id, function="local_shell", arguments=arguments)
                )
                if call_id:
                    self.pending_calls[call_id] = _PendingCall(
                        call_id=call_id,
                        function="local_shell",
                        arguments=arguments,
                        timestamp=timestamp,
                    )
            elif isinstance(item, ResponseCustomToolCall):
                call = custom_tool_call(item.call_id, item.name, item.input)
                tool_calls.append(call)
                self.pending_calls[item.call_id] = _PendingCall(
                    call_id=item.call_id,
                    function=item.name,
                    arguments=call.arguments,
                    timestamp=timestamp,
                )
            elif isinstance(item, ResponseWebSearchCall):
                if item.id:
                    search_id = item.id
                else:
                    search_id = f"web_search_{self.thread_id}_{self.web_search_count}"
                    self.web_search_count += 1
                action = item.action or {"type": "search", "query": ""}
                content.append(
                    ContentToolUse(
                        tool_type="web_search",
                        id=search_id,
                        name=str(action.get("type") or "search"),
                        arguments=json.dumps(action, ensure_ascii=False),
                        result="",
                        error="failed" if item.status == "failed" else None,
                    )
                )

        self.assistant_buffer = []

        output_content: str | list[Content]
        if len(content) == 1 and isinstance(content[0], ContentText):
            output_content = content[0].text
        else:
            output_content = content if content else ""

        output_message = ChatMessageAssistant(
            id=model_call_id,
            content=output_content,
            tool_calls=tool_calls if tool_calls else None,
        )

        stop_reason: Literal["stop", "tool_calls"] = (
            "tool_calls" if tool_calls else "stop"
        )
        model = model or self.current_model or "unknown"
        if usage is not None:
            self.context_tokens = usage.total_tokens
        model_event = ModelEvent(
            uuid=model_call_id,
            model=model,
            input=model_input,
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(),
            output=ModelOutput(
                model=model,
                usage=usage,
                choices=[
                    ChatCompletionChoice(
                        message=output_message, stop_reason=stop_reason
                    )
                ],
            ),
            timestamp=first.timestamp,
            completed=completed,
        )
        self.accumulated_messages.append(output_message)

        return [model_event]

    # ── boundary items ───────────────────────────────────────────────────

    def process_user_message(self, event: ResponseMessage, index: int) -> None:
        """Accumulate a user/developer message (no event emitted).

        All model-visible messages are accumulated for ModelEvent.input
        fidelity. Developer items and injected context blocks
        (user_instructions, environment_context, ...) become system messages;
        genuine user turns become user messages and are tracked for rollback.
        """
        converted = content_items_to_content(event.content)
        if not converted:
            return
        message_id = self.item_id(event, index)
        kinds = event.content_kinds
        if starts_user_turn(event.role, converted, kinds):
            self.user_turn_starts.append(len(self.accumulated_messages))
        if BASE_INSTRUCTIONS_KIND in kinds:
            self.base_instructions_ids.add(message_id)
        if is_instruction_message(event.role, converted, kinds):
            self.accumulate(ChatMessageSystem(id=message_id, content=converted), event)
        else:
            self.accumulate(ChatMessageUser(id=message_id, content=converted), event)

    def process_agent_message(self, event: ResponseAgentMessage, index: int) -> None:
        """Accumulate a message from another agent (no event emitted).

        Codex counts it as the start of a turn, as it does a user message.
        """
        self.user_turn_starts.append(len(self.accumulated_messages))
        self.accumulate(
            agent_message(
                self.item_id(event, index),
                event.author,
                event.recipient,
                event.content,
            ),
            event,
        )

    def process_review_result(self, event: ResponseMessage, index: int) -> None:
        """Accumulate the result codex writes when a review ends.

        It is an assistant message that no model call of this thread made.
        """
        converted = content_items_to_content(event.content)
        if converted:
            self.accumulate(
                ChatMessageAssistant(id=self.item_id(event, index), content=converted),
                event,
            )

    async def process_call_output(
        self,
        event: ResponseFunctionCallOutput | ResponseCustomToolCallOutput,
        timestamp: datetime,
        index: int,
    ) -> list[Event]:
        """Match a tool output to its pending call and emit the tool span."""
        pending = self.pending_calls.pop(event.call_id, None)
        result, exit_code = output_to_result(event.output)
        error: ToolCallError | None = None
        if exit_code is not None and exit_code != 0:
            error = ToolCallError(
                type="unknown",
                message=result if isinstance(result, str) else str(result),
            )

        if pending is None:
            # A further output of a call that already has one (what a code
            # mode script passes to ``notify``), or an output whose call a
            # truncated file lost. The model sees it, and it has no span.
            logger.debug(f"Tool output with no pending call: {event.call_id}")
            self.accumulate(
                ChatMessageTool(
                    id=self.item_id(event, index),
                    content=result,
                    tool_call_id=event.call_id or None,
                    function=event.name,
                ),
                event,
            )
            return []

        events: list[Event] = []
        if pending.is_spawn:
            events = await self._spawn_agent_span_events(
                pending, result, error, timestamp
            )
        else:
            events = _tool_span_events(
                span_id=self.span_id("tool", pending.call_id),
                call_id=pending.call_id,
                function=pending.function,
                arguments=pending.arguments,
                result=result,
                error=error,
                timestamp=pending.timestamp,
                completed=timestamp,
            )

        self.accumulate(
            ChatMessageTool(
                id=self.item_id(event, index),
                content=result,
                tool_call_id=pending.call_id,
                function=pending.function,
            ),
            event,
        )
        return events

    # ── reviews ──────────────────────────────────────────────────────────

    async def enter_review(
        self, event: ReviewModeEvent, timestamp: datetime, index: int
    ) -> list[Event]:
        """Start a review, after closing one that codex stopped before it ended."""
        events = await self.close_review(timestamp)
        self.review = _Review(
            started=timestamp, thread_id=self.review_threads.get(index)
        )
        events.append(_review_info("entered_review_mode", event, timestamp))
        return events

    async def exit_review(
        self, event: ReviewModeEvent, timestamp: datetime
    ) -> list[Event]:
        """End a review: its agent span, then the marker with its output."""
        events = await self.close_review(timestamp)
        events.append(_review_info("exited_review_mode", event, timestamp))
        self.review_result_next = True
        return events

    async def close_review(self, timestamp: datetime) -> list[Event]:
        """The agent span for the review in progress, if its thread is known."""
        review, self.review = self.review, None
        if review is None or review.thread_id is None:
            return []
        span_id = self.span_id("agent", f"review-{review.thread_id}")
        child_events = await self.load_child(review.thread_id, span_id)
        return [
            _span_begin(
                span_id=span_id,
                name="review",
                span_type="agent",
                timestamp=review.started,
                metadata={"thread_id": review.thread_id},
            ),
            *child_events,
            SpanEndEvent(id=span_id, timestamp=_latest(timestamp, child_events)),
        ]

    # ── child threads ────────────────────────────────────────────────────

    async def load_child(self, thread_id: str, agent_span_id: str) -> list[Event]:
        """A child thread's events, placed under its agent span."""
        if not self.child_loader or self.max_depth <= 0:
            return []
        child_events = await self.child_loader(thread_id, self.max_depth - 1)
        # Re-parent top-level items so event_tree() nests them under the
        # agent span
        for evt in child_events:
            if isinstance(evt, SpanBeginEvent):
                if evt.parent_id is None:
                    evt.parent_id = agent_span_id
            elif not isinstance(evt, SpanEndEvent):
                if evt.span_id is None:
                    evt.span_id = agent_span_id
        return child_events

    async def _spawn_agent_span_events(
        self,
        pending: _PendingCall,
        result: str | list[Content],
        error: ToolCallError | None,
        timestamp: datetime,
    ) -> list[Event]:
        """Create the agent span for a spawn_agent call (child events nested)."""
        agent_span_id = self.span_id("agent", pending.call_id)
        result_text = result if isinstance(result, str) else ""
        result_thread_id, nickname = _spawn_result_thread_id(result_text)
        activity = self.spawned.get(pending.call_id)
        thread_id = activity.agent_thread_id if activity else result_thread_id
        agent_path = activity.agent_path if activity else None
        path_name = PurePosixPath(agent_path).name if agent_path else None
        agent_name = (
            nickname
            or pending.spawn_task_name
            or pending.spawn_agent_type
            or path_name
            or "agent"
        )

        # Same shape as the live bridge (consumer.py): keys present only when
        # known, so consumers need not distinguish absent from None.
        metadata = {
            key: value
            for key, value in {
                "agent_type": pending.spawn_agent_type,
                "task_name": pending.spawn_task_name,
                "thread_id": thread_id,
                "agent_path": agent_path,
            }.items()
            if value is not None
        }

        events: list[Event] = [
            _span_begin(
                span_id=agent_span_id,
                name=agent_name,
                span_type="agent",
                timestamp=pending.timestamp,
                metadata=metadata or None,
            )
        ]

        tool_event = _to_tool_event(
            call_id=pending.call_id,
            function=pending.function,
            arguments=pending.arguments,
            result=result,
            error=error,
            timestamp=pending.timestamp,
            completed=timestamp,
        )
        tool_event.span_id = agent_span_id
        tool_event.agent_span_id = agent_span_id
        events.append(tool_event)

        child_events = (
            await self.load_child(thread_id, agent_span_id) if thread_id else []
        )
        events.extend(child_events)
        # The child goes on working after the spawn call returns
        events.append(
            SpanEndEvent(id=agent_span_id, timestamp=_latest(timestamp, child_events))
        )
        return events

    def process_sub_agent_activity(
        self, event: SubAgentActivityEvent, timestamp: datetime
    ) -> None:
        """Record which child thread a spawn started."""
        self.spawned.setdefault(event.event_id, event)
        if event.kind == "started" and not self.has_call(event.event_id):
            self.script_spawns.append((event, timestamp))

    def has_call(self, call_id: str) -> bool:
        """Whether the model made a function call with this id that awaits its output."""
        return call_id in self.pending_calls or any(
            isinstance(buffered.item, ResponseFunctionCall)
            and buffered.item.call_id == call_id
            for buffered in self.assistant_buffer
        )

    async def script_spawn_spans(self) -> list[Event]:
        """Agent spans for the spawns made from inside another tool call.

        Code mode's ``exec`` runs a script that can spawn agents. Such a
        spawn has no tool call of its own to hold its agent span.
        """
        spawns, self.script_spawns = self.script_spawns, []
        events: list[Event] = []
        for activity, timestamp in spawns:
            span_id = self.span_id("agent", activity.event_id)
            agent_path = activity.agent_path
            metadata = {"thread_id": activity.agent_thread_id}
            if agent_path:
                metadata["agent_path"] = agent_path
            child_events = await self.load_child(activity.agent_thread_id, span_id)
            events.extend(
                [
                    _span_begin(
                        span_id=span_id,
                        name=(PurePosixPath(agent_path).name if agent_path else "")
                        or "agent",
                        span_type="agent",
                        timestamp=timestamp,
                        metadata=metadata,
                    ),
                    *child_events,
                    SpanEndEvent(
                        id=span_id, timestamp=_latest(timestamp, child_events)
                    ),
                ]
            )
        return events

    def process_compacted(
        self, event: CompactedEvent, timestamp: datetime, index: int
    ) -> list[Event]:
        """Handle a compaction checkpoint: the call that made it, then the event."""
        compacted_id = self.position_id(index)
        # replacement_history is the exact post-compaction context
        history = (
            history_to_messages(event.replacement_history, id_prefix=compacted_id)
            if event.replacement_history is not None
            else None
        )
        metadata: dict[str, Any] = {}
        if event.message:
            metadata["message"] = event.message
        elif history is not None and history.encrypted:
            metadata["encrypted"] = True
        events: list[Event] = []
        tokens_before = self.context_tokens
        record = _compaction_record(event)
        if record is not None:
            call = self.compaction_call(record, timestamp, f"{compacted_id}-call")
            events.append(call)
            # The key inspect's own compaction links its model calls under
            metadata["model_events"] = [call.uuid]
            # What the call read is the context it compacted. The latest
            # response is by now the call itself, summary included.
            call_input = record.usage.get("input_tokens")
            if isinstance(call_input, int):
                tokens_before = call_input
        events.append(
            CompactionEvent(
                source=CODEX_EVENT_SOURCE,
                tokens_before=tokens_before,
                metadata=metadata or None,
                timestamp=timestamp,
            )
        )

        self.compactions += 1
        if history is not None:
            self.accumulated_messages = history.messages
            self.base_instructions_ids.update(history.base_instructions_ids)
            self.user_turn_starts = history.user_turn_starts
        else:
            # Codex re-injects the summary as a user-role bridge message
            # (codex-rs build_compacted_history), so mirror that role. It is
            # not a turn an undo can remove.
            self.accumulated_messages = (
                [ChatMessageUser(id=compacted_id, content=event.message)]
                if event.message
                else []
            )
            self.user_turn_starts = []
        return events

    def compaction_call(
        self, record: TokenUsageRecord, timestamp: datetime, call_id: str
    ) -> ModelEvent:
        """The model call that made a compaction, from its usage record.

        It has the shape inspect gives its own native compaction call: the
        output holds the usage and no message, because what the model
        returned is not an assistant turn.
        """
        return self._call_without_output(record, timestamp, call_id, "compaction")

    def itemless_call(
        self, record: TokenUsageRecord, timestamp: datetime, index: int
    ) -> ModelEvent:
        """The model call of a usage record with no item of its response.

        Codex bills a response this code has no item of. A message the user
        sends mid-turn cuts off a response before its first item is done, a
        compaction attempt fails, or the response holds only items this
        code does not read. The call has its usage and no message.
        """
        return self._call_without_output(
            record, timestamp, self.position_id(index), None
        )

    def _call_without_output(
        self,
        record: TokenUsageRecord,
        timestamp: datetime,
        call_id: str,
        origin: Literal["compaction"] | None,
    ) -> ModelEvent:
        model = record.model or self.current_model or "unknown"
        return ModelEvent(
            uuid=call_id,
            model=model,
            origin=origin,
            input=self.request(self.accumulated_messages),
            tools=[],
            tool_choice="none" if origin else "auto",
            config=GenerateConfig(),
            output=ModelOutput(model=model, usage=usage_from_tokens(record.usage)),
            timestamp=timestamp,
        )

    def process_remote_compaction(
        self, event: ResponseCompaction, timestamp: datetime
    ) -> list[Event]:
        """Handle a remote/server-side compaction artifact (encrypted)."""
        compaction = CompactionEvent(
            source=CODEX_EVENT_SOURCE,
            tokens_before=self.context_tokens,
            metadata={"encrypted": True},
            timestamp=timestamp,
        )
        self.compactions += 1
        self.accumulated_messages = []
        self.user_turn_starts = []
        return [compaction]

    def process_rolled_back(
        self, event: ThreadRolledBackEvent, timestamp: datetime
    ) -> list[Event]:
        """Replay an undo: truncate accumulated messages by num_turns user turns.

        Already-emitted events stay in the timeline (they really happened);
        this only affects what subsequent ModelEvent.input reflects.
        """
        num_turns = event.num_turns
        if num_turns > 0 and self.user_turn_starts:
            num_turns = min(num_turns, len(self.user_turn_starts))
            truncate_at = self.user_turn_starts[-num_turns]
            del self.accumulated_messages[truncate_at:]
            del self.user_turn_starts[-num_turns:]
        return [
            InfoEvent(
                source=CODEX_EVENT_SOURCE,
                data={"type": "thread_rolled_back", "num_turns": event.num_turns},
                timestamp=timestamp,
            )
        ]

    async def process_turn_aborted(
        self, event: TurnAbortedEvent, timestamp: datetime
    ) -> list[Event]:
        """Handle an interrupt: flush dangling calls and mark the boundary."""
        events = await self.flush_pending(
            error=ToolCallError(
                type="unknown", message=f"aborted: {event.reason or 'interrupted'}"
            ),
            completed=timestamp,
        )
        events.append(
            InfoEvent(
                source=CODEX_EVENT_SOURCE,
                data={"type": "turn_aborted", "reason": event.reason},
                timestamp=timestamp,
            )
        )
        return events

    async def flush_pending(
        self,
        error: ToolCallError | None = None,
        completed: datetime | None = None,
    ) -> list[Event]:
        """Emit spans for tool calls that never received an output.

        Dangling spawn_agent calls (aborted turn, truncated file) still get
        their agent span — a sub-agent activity event may already have named
        the child thread, so its events remain reachable.

        The model's next input gets the output codex makes up for such a
        call (``ensure_call_outputs_present`` in codex-rs).
        """
        events: list[Event] = []
        for pending in self.pending_calls.values():
            self.accumulated_messages.append(
                ChatMessageTool(
                    id=f"{self.thread_id}-{pending.call_id}-aborted",
                    content="aborted",
                    tool_call_id=pending.call_id,
                    function=pending.function,
                )
            )
            if pending.is_spawn:
                events.extend(
                    await self._spawn_agent_span_events(
                        pending,
                        result="",
                        error=error,
                        timestamp=completed or pending.timestamp,
                    )
                )
            else:
                events.extend(
                    _tool_span_events(
                        span_id=self.span_id("tool", pending.call_id),
                        call_id=pending.call_id,
                        function=pending.function,
                        arguments=pending.arguments,
                        result="",
                        error=error,
                        timestamp=pending.timestamp,
                        completed=completed or pending.timestamp,
                    )
                )
        self.pending_calls.clear()
        return events


# ── event constructors ───────────────────────────────────────────────────


def _latest(timestamp: datetime, events: Sequence[Event]) -> datetime:
    """The latest of ``timestamp`` and the times the events start and end."""
    ended = [
        event.completed
        for event in events
        if isinstance(event, (ModelEvent, ToolEvent)) and event.completed
    ]
    return max([timestamp, *(event.timestamp for event in events), *ended])


def _compaction_record(event: CompactedEvent) -> TokenUsageRecord | None:
    """The usage record of the model call that made a compaction.

    The ``compacted`` line repeats the thread's latest usage record. It is
    the compaction call's own when it names the same response.
    """
    record = event.latest_token_usage_record
    if (
        record is None
        or record.response_id is None
        or record.response_id != event.compaction_response_id
    ):
        return None
    return record


def _review_info(
    info_type: str, event: ReviewModeEvent, timestamp: datetime
) -> InfoEvent:
    data: dict[str, Any] = {"type": info_type}
    if event.review:
        data["review"] = event.review
    return InfoEvent(source=CODEX_EVENT_SOURCE, data=data, timestamp=timestamp)


def _span_begin(
    span_id: str,
    name: str,
    span_type: str,
    timestamp: datetime,
    metadata: dict[str, Any] | None = None,
) -> SpanBeginEvent:
    return SpanBeginEvent(
        id=span_id,
        name=name,
        type=span_type,
        parent_id=None,
        timestamp=timestamp,
        working_start=0.0,
        metadata=metadata,
    )


def _to_tool_event(
    call_id: str,
    function: str,
    arguments: dict[str, Any],
    result: str | list[Content],
    error: ToolCallError | None,
    timestamp: datetime,
    completed: datetime | None,
) -> ToolEvent:
    tool_result: ToolResult = result  # type: ignore[assignment]
    return ToolEvent(
        id=call_id,
        type="function",
        function=function,
        arguments=arguments,
        result=tool_result,
        timestamp=timestamp,
        completed=completed,
        error=error,
        view=tool_view(function, arguments),
    )


def _tool_span_events(
    span_id: str,
    call_id: str,
    function: str,
    arguments: dict[str, Any],
    result: str | list[Content],
    error: ToolCallError | None,
    timestamp: datetime,
    completed: datetime | None,
) -> list[Event]:
    """Regular tool span: SpanBegin(type='tool') → ToolEvent → SpanEnd."""
    tool_event = _to_tool_event(
        call_id=call_id,
        function=function,
        arguments=arguments,
        result=result,
        error=error,
        timestamp=timestamp,
        completed=completed,
    )
    tool_event.span_id = span_id
    return [
        _span_begin(
            span_id=span_id,
            name=function,
            span_type="tool",
            timestamp=timestamp,
        ),
        tool_event,
        SpanEndEvent(id=span_id, timestamp=completed or timestamp),
    ]


# ── public entry point ───────────────────────────────────────────────────


async def process_rollout_events(
    events: Sequence[RolloutEvent],
    max_depth: int = 5,
    child_loader: ChildThreadLoader | None = None,
) -> AsyncIterator[Event]:
    """Convert parsed Codex rollout events to Inspect events.

    Args:
        events: Rollout events in file order (from ``parse_rollout_events``).
        max_depth: Maximum depth for loading spawned child threads
            (0 = no loading).
        child_loader: Callback for loading a child thread's events by
            thread id (file-based in inspect_scout).

    Yields:
        Inspect Event objects (ModelEvent, ToolEvent, SpanBeginEvent,
        CompactionEvent, InfoEvent, ...). Messages and model events carry
        ids taken from the rollout items they came from. Where the file
        has none, the id is the thread id plus the item's position in
        ``events``, so converting the same rollout again gives the same ids.
        The base-instructions message, which no item holds, is named
        after the thread.
        The events are a record of a session that ran elsewhere: none of
        them belongs to an Inspect span the caller is in.
    """
    from inspect_ai.util._span import current_span_id

    callers_span = current_span_id()
    meta = _session_meta(events)
    thread_id = meta.thread_id if meta else None
    legacy_until = _legacy_until(events)
    proc = _RolloutProcessor(
        thread_id=thread_id,
        max_depth=max_depth,
        child_loader=child_loader,
        legacy_until=legacy_until,
        review_threads=_review_threads(events, thread_id),
    )

    if meta and meta.base_instructions:
        proc.base_instructions = meta.base_instructions.text or None

    # A sub-agent's rollout starts with its parent's history. Replay it for
    # the messages only: the parent's own rollout has the events.
    own_start = _own_history_start(events, meta)
    if own_start:
        inherited = _RolloutProcessor(thread_id=thread_id, legacy_until=legacy_until)
        async for _ in _convert(inherited, events, 0, own_start):
            pass
        proc.accumulated_messages = inherited.accumulated_messages
        proc.base_instructions_ids = inherited.base_instructions_ids
        proc.user_turn_starts = inherited.user_turn_starts
        proc.current_model = inherited.current_model
        proc.last_timestamp = inherited.last_timestamp

    async for event in _convert(proc, events, own_start, len(events)):
        # A new event takes the span it is made in
        if callers_span is not None and event.span_id == callers_span:
            event.span_id = None
        yield event


def review_thread_ids(events: Sequence[RolloutEvent]) -> list[str]:
    """The reviewing threads whose events conversion nests in this rollout.

    An importer uses this to tell a review thread that is part of its
    parent's transcript from one it has to import on its own. A rollout
    names the thread that reviewed it only where it holds that thread's
    items, as a paginated thread's does.

    Args:
        events: Rollout events in file order (from ``parse_rollout_events``).
    """
    meta = _session_meta(events)
    threads = _review_threads(events, meta.thread_id if meta else None)
    return list(threads.values())


def first_model(events: Sequence[RolloutEvent]) -> str | None:
    """The model of the first model response a thread made itself.

    It is the model of the turn the response is in. Lines before the
    thread's ``session_meta`` are a parent's history that it refers to, a
    sub-agent's file starts with a copy of its parent's history, and a
    turn that ended before its response made no call.

    None for a thread that made no model call of its own, such as one that
    only hosts a review.

    Args:
        events: Rollout events in file order (from ``parse_rollout_events``).
    """
    meta = _session_meta(events)
    own = meta is None
    own_start = _own_history_start(events, meta)
    model: str | None = None
    for position, event in enumerate(events):
        if event is meta:
            own = True
        elif not own or position < own_start:
            continue
        elif isinstance(event, TurnContextEvent) and event.model:
            model = event.model
        elif model and _is_assistant_side(event):
            return model
    return None


def _session_meta(events: Sequence[RolloutEvent]) -> SessionMetaEvent | None:
    """The rollout's own ``session_meta``.

    It is the first one. A referenced parent prefix comes before it, and
    fork-copied files have a second one.
    """
    return next((e for e in events if isinstance(e, SessionMetaEvent)), None)


def _legacy_until(events: Sequence[RolloutEvent]) -> int:
    """Position where usage records start to end the model responses.

    Before it, a ``token_count`` event ends a response and has its usage.
    A rollout that codex migrated to paginated history keeps such lines,
    and gets usage records only for the responses made since.

    The position is the start of the response that the first usage record
    ends: codex writes ``token_count`` events while that one arrives too.
    """
    position = next(
        (i for i, event in enumerate(events) if isinstance(event, TokenUsageRecord)),
        None,
    )
    if position is None:
        return len(events)
    while position > 0 and (
        _is_assistant_side(events[position - 1])
        or isinstance(
            events[position - 1],
            (TurnItemEvent, SubAgentActivityEvent, TokenCountEvent),
        )
    ):
        position -= 1
    return position


def _repeated_token_counts(events: Sequence[RolloutEvent]) -> set[int]:
    """Positions of ``token_count`` events that add nothing to the thread's total.

    Codex writes the event again after a response that failed or was cut
    short, with the usage of the response before it.
    """
    repeated: set[int] = set()
    total: object = None
    for position, event in enumerate(events):
        if isinstance(event, TokenCountEvent) and event.info:
            thread_total = event.info.get("total_token_usage")
            if thread_total is not None and thread_total == total:
                repeated.add(position)
            total = thread_total
    return repeated


def _review_threads(
    events: Sequence[RolloutEvent], thread_id: str | None
) -> dict[int, str]:
    """The thread that did each review, by the position of the review's start.

    While a review runs, a paginated thread's rollout also gets the
    reviewing thread's items, each with that thread's id. The reviewed
    thread is the one the review's start names: in a fork's inherited
    history that is the thread forked from, not ``thread_id``.
    """
    threads: dict[int, str] = {}
    start: int | None = None
    reviewed = thread_id
    for position, event in enumerate(events):
        if isinstance(event, ReviewModeEvent):
            start = position if event.entered else None
            reviewed = event.thread_id or thread_id
        elif (
            start is not None
            and start not in threads
            and isinstance(event, TurnItemEvent)
            and event.thread_id
            and event.thread_id != reviewed
        ):
            threads[start] = event.thread_id
    return threads


def _own_history_start(
    events: Sequence[RolloutEvent], meta: SessionMetaEvent | None
) -> int:
    """Position in ``events`` of a sub-agent's first line of its own."""
    start_ordinal = meta.subagent_history_start_ordinal if meta else None
    if start_ordinal is None:
        return 0
    for position, event in enumerate(events):
        if event.ordinal is not None and event.ordinal >= start_ordinal:
            return position
    return len(events)


async def _convert(
    proc: _RolloutProcessor, events: Sequence[RolloutEvent], start: int, end: int
) -> AsyncIterator[Event]:
    """Convert ``events[start:end]``, leaving nothing buffered or pending."""
    repeated = _repeated_token_counts(events)

    def lookahead_usage(position: int) -> ModelUsage | None:
        """Usage for a response that a line other than a usage record ends.

        The first usage-bearing token_count at/after ``position``, before
        the next model response and before an interrupt or undo, which no
        usage of the response crosses. Where usage records end the
        responses, every response that completed has one, so a response
        flushed here has no usage. Nor has one whose token_count repeats
        the one before it.
        """
        for ahead_position in range(position, min(end, proc.legacy_until)):
            ahead = events[ahead_position]
            if _is_assistant_side(ahead) or isinstance(
                ahead, (TurnAbortedEvent, ThreadRolledBackEvent)
            ):
                return None
            if (
                isinstance(ahead, TokenCountEvent)
                and ahead.info
                and ahead_position not in repeated
            ):
                usage = usage_from_token_info(ahead.info)
                if usage is not None:
                    return usage
        return None

    def makes_compaction(position: int) -> bool:
        """Whether the usage record at ``position`` is a compaction call's."""
        record = events[position]
        for ahead in events[position + 1 : end]:
            if isinstance(ahead, CompactedEvent):
                return _compaction_record(ahead) is not None and (
                    isinstance(record, TokenUsageRecord)
                    and record.response_id == ahead.compaction_response_id
                )
            if _is_assistant_side(ahead):
                return False
        return False

    for index in range(start, end):
        event = events[index]
        timestamp = proc.update_timestamp(event)
        ended_response = False

        if proc.review_result_next and isinstance(event, ResponseItem):
            proc.review_result_next = False
            if isinstance(event, ResponseMessage) and event.role == "assistant":
                proc.process_review_result(event, index)
                continue

        if _is_assistant_side(event):
            proc.buffer_assistant(event, timestamp, index)
            continue

        if proc.assistant_buffer and proc.ends_response(event, index):
            if isinstance(event, TokenUsageRecord):
                flushed = proc.flush_model(
                    usage=usage_from_tokens(event.usage),
                    model=event.model,
                    completed=timestamp,
                )
            else:
                flushed = proc.flush_model(usage=lookahead_usage(index))
            ended_response = True
            for evt in flushed:
                yield evt

        if isinstance(event, ResponseItem) and event.compaction_output:
            # A compaction's call is the model event at its ``compacted`` line
            pass
        elif isinstance(event, ResponseMessage):
            proc.process_user_message(event, index)
        elif isinstance(event, ResponseAgentMessage):
            proc.process_agent_message(event, index)
        elif isinstance(
            event, (ResponseFunctionCallOutput, ResponseCustomToolCallOutput)
        ):
            for evt in await proc.process_call_output(event, timestamp, index):
                yield evt
        elif isinstance(event, TokenUsageRecord):
            total = usage_from_tokens(event.usage)
            if total is not None:
                proc.context_tokens = total.total_tokens
            if not ended_response and not makes_compaction(index):
                yield proc.itemless_call(event, timestamp, index)
        elif isinstance(event, SubAgentActivityEvent):
            proc.process_sub_agent_activity(event, timestamp)
        elif isinstance(event, CompactedEvent):
            for evt in proc.process_compacted(event, timestamp, index):
                yield evt
        elif isinstance(event, ResponseCompaction):
            for evt in proc.process_remote_compaction(event, timestamp):
                yield evt
        elif isinstance(event, TurnContextEvent):
            if event.model:
                proc.current_model = event.model
        elif isinstance(event, ThreadRolledBackEvent):
            for evt in proc.process_rolled_back(event, timestamp):
                yield evt
        elif isinstance(event, TurnAbortedEvent):
            for evt in await proc.process_turn_aborted(event, timestamp):
                yield evt
        elif isinstance(event, TurnCompleteEvent):
            if event.error:
                yield InfoEvent(
                    source=CODEX_EVENT_SOURCE,
                    data={"type": "turn_error", "error": event.error},
                    timestamp=timestamp,
                )
        elif isinstance(event, ReviewModeEvent):
            review_events = (
                await proc.enter_review(event, timestamp, index)
                if event.entered
                else await proc.exit_review(event, timestamp)
            )
            for evt in review_events:
                yield evt

        # After the response whose script made the spawn, if it was arriving
        if not proc.assistant_buffer:
            for evt in await proc.script_spawn_spans():
                yield evt

    # Flush any trailing model response, dangling tool calls and open review
    for evt in proc.flush_model():
        yield evt
    for evt in await proc.script_spawn_spans():
        yield evt
    for evt in await proc.flush_pending():
        yield evt
    for evt in await proc.close_review(proc.last_timestamp):
        yield evt

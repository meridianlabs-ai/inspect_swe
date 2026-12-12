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
  inspect_scout)
- a review becomes an agent span with the reviewing thread's events nested
  inside. The parent's rollout names that thread on the review's own items,
  which paginated threads copy into it
- a sub-agent's rollout starts with a copy of its parent's history. Those
  lines become the sub-agent's model input and emit no events
- ``compacted`` items become ``CompactionEvent``s; accumulated messages are
  reset to the item's ``replacement_history`` (the exact post-compaction
  context)
- ``thread_rolled_back`` (undo) truncates accumulated messages so subsequent
  ``ModelEvent.input`` reflects what the model actually saw; already-emitted
  events stay in the timeline with an InfoEvent marking the boundary
- a ``token_usage_record`` line ends a model response and supplies its
  usage. Legacy threads have none: there any other line ends the response,
  and its usage is looked ahead in the ``token_count`` events so the
  ModelEvent is complete when yielded (consumers may serialize events as
  they stream)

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
from typing import Any, Literal, Protocol, TypeGuard

from inspect_ai.event import (
    CompactionEvent,
    Event,
    InfoEvent,
    ModelEvent,
    SpanBeginEvent,
    SpanEndEvent,
    ToolEvent,
)
from inspect_ai.model import Content, ContentText, ModelOutput, ModelUsage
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

from .detection import SPAWN_AGENT, SUMMARY_PREFIX
from .rollout_extraction import (
    content_items_to_content,
    history_to_messages,
    is_instruction_message,
    output_to_result,
    parse_arguments,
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


@dataclass
class _Review:
    """A review in progress."""

    started: datetime
    # The reviewing thread, once one of its items has named it
    thread_id: str | None = None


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
    except (json.JSONDecodeError, TypeError):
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
        has_usage_records: bool = False,
        review_threads: dict[int, str] | None = None,
    ) -> None:
        self.thread_id = thread_id or "rollout"
        self.max_depth = max_depth
        self.child_loader = child_loader
        # Whether the rollout has token_usage_record lines (paginated threads)
        self.has_usage_records = has_usage_records
        # Position of each review's start → the thread that did the review
        self.review_threads = review_threads or {}

        self.accumulated_messages: list[ChatMessage] = []
        # Index into accumulated_messages where each genuine user turn began
        # (used to replay thread_rolled_back truncation).
        self.user_turn_starts: list[int] = []
        self.pending_calls: dict[str, _PendingCall] = {}
        # Spawn call id → the activity event that names its child thread
        self.spawned: dict[str, SubAgentActivityEvent] = {}
        self.review: _Review | None = None
        # Set when a review has just ended: the assistant message that
        # follows is the review's result, which codex writes itself.
        self.review_result_next: bool = False
        # Buffered assistant-side items awaiting flush into one ModelEvent
        self.assistant_buffer: list[ResponseItem] = []
        self.buffer_timestamp: datetime | None = None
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

    # ── assistant-side buffering ─────────────────────────────────────────

    def is_assistant_side(self, event: RolloutEvent) -> TypeGuard[ResponseItem]:
        """Whether this item is part of a model response (buffered)."""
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

    def buffer_assistant(
        self, event: ResponseItem, timestamp: datetime, index: int
    ) -> None:
        """Buffer an assistant-side item for the next ModelEvent flush."""
        if not self.assistant_buffer:
            self.buffer_timestamp = timestamp
            self.buffer_index = index
        self.assistant_buffer.append(event)

    def ends_response(self, event: RolloutEvent) -> bool:
        """Whether a line that is not part of a model response ends one.

        Codex writes item and sub-agent events while a response is still
        arriving. A thread with usage records writes ``token_count`` events
        then too.
        """
        if isinstance(event, (TurnItemEvent, SubAgentActivityEvent)):
            return False
        return not (self.has_usage_records and isinstance(event, TokenCountEvent))

    def flush_model(
        self, usage: ModelUsage | None = None, model: str | None = None
    ) -> list[Event]:
        """Convert buffered assistant-side items into a ModelEvent.

        ``usage`` and ``model`` come from the response's usage record, or
        from the caller's lookahead to its ``token_count`` event, so the
        ModelEvent is complete when yielded.

        Also emits self-contained spans for hosted ``web_search_call`` items
        (which have no separate output item) and registers pending tool
        calls for later matching by ``call_id``.
        """
        if not self.assistant_buffer:
            return []

        timestamp = self.buffer_timestamp or self.last_timestamp
        model_call_id = self.model_call_id(self.assistant_buffer[0], self.buffer_index)
        content: list[Content] = []
        tool_calls: list[ToolCall] = []
        web_search_events: list[Event] = []

        for item in self.assistant_buffer:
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
                arguments = parse_arguments(item.arguments)
                tool_calls.append(
                    ToolCall(
                        id=item.call_id,
                        function=item.name,
                        arguments=arguments,
                        view=tool_view(item.name, arguments),
                    )
                )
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
                arguments = {"input": item.input}
                tool_calls.append(
                    ToolCall(
                        id=item.call_id,
                        function=item.name,
                        arguments=arguments,
                        view=tool_view(item.name, arguments),
                        type="custom",
                    )
                )
                self.pending_calls[item.call_id] = _PendingCall(
                    call_id=item.call_id,
                    function=item.name,
                    arguments=arguments,
                    timestamp=timestamp,
                )
            elif isinstance(item, ResponseWebSearchCall):
                # Hosted tool: no output item, so emit a self-contained span.
                action = item.action or {}
                arguments = {k: v for k, v in action.items() if k != "type"}
                if item.id:
                    call_id = item.id
                else:
                    call_id = f"web_search_{self.thread_id}_{self.web_search_count}"
                    self.web_search_count += 1
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        function="web_search",
                        arguments=arguments,
                        view=tool_view("web_search", arguments),
                    )
                )
                web_search_events.extend(
                    _tool_span_events(
                        call_id=call_id,
                        function="web_search",
                        arguments=arguments,
                        result=item.status or "",
                        error=None,
                        timestamp=timestamp,
                        completed=timestamp,
                    )
                )

        self.assistant_buffer = []
        self.buffer_timestamp = None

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
            input=list(self.accumulated_messages),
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
            timestamp=timestamp,
        )
        self.accumulated_messages.append(output_message)

        return [model_event, *web_search_events]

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
        if is_instruction_message(event.role, converted, kinds):
            self.accumulated_messages.append(
                ChatMessageSystem(id=message_id, content=converted)
            )
        else:
            self.accumulated_messages.append(
                ChatMessageUser(id=message_id, content=converted)
            )

    def process_agent_message(self, event: ResponseAgentMessage, index: int) -> None:
        """Accumulate a message from another agent (no event emitted).

        Codex counts it as the start of a turn, as it does a user message.
        """
        converted = content_items_to_content(event.content)
        if not converted:
            return
        self.user_turn_starts.append(len(self.accumulated_messages))
        metadata = {
            key: value
            for key, value in {
                "author": event.author,
                "recipient": event.recipient,
            }.items()
            if value
        }
        self.accumulated_messages.append(
            ChatMessageUser(
                id=self.item_id(event, index),
                content=converted,
                metadata=metadata or None,
            )
        )

    def process_review_result(self, event: ResponseMessage, index: int) -> None:
        """Accumulate the result codex writes when a review ends.

        It is an assistant message that no model call of this thread made.
        """
        converted = content_items_to_content(event.content)
        if converted:
            self.accumulated_messages.append(
                ChatMessageAssistant(id=self.item_id(event, index), content=converted)
            )

    async def process_call_output(
        self,
        call_id: str,
        output: Any,
        timestamp: datetime,
        message_id: str,
    ) -> list[Event]:
        """Match a tool output to its pending call and emit the tool span."""
        pending = self.pending_calls.pop(call_id, None)
        result, exit_code = output_to_result(output)
        error: ToolCallError | None = None
        if exit_code is not None and exit_code != 0:
            error = ToolCallError(
                type="unknown",
                message=result if isinstance(result, str) else str(result),
            )

        if pending is None:
            # Output with no matching call (e.g. prefix truncated by
            # compaction replay or a malformed file) — record for fidelity.
            logger.debug(f"Tool output with no matching call: {call_id}")
            self.accumulated_messages.append(
                ChatMessageTool(id=message_id, content=result, tool_call_id=call_id)
            )
            return []

        events: list[Event] = []
        if pending.is_spawn:
            events = await self._spawn_agent_span_events(
                pending, result, error, timestamp
            )
        else:
            events = _tool_span_events(
                call_id=pending.call_id,
                function=pending.function,
                arguments=pending.arguments,
                result=result,
                error=error,
                timestamp=pending.timestamp,
                completed=timestamp,
            )

        self.accumulated_messages.append(
            ChatMessageTool(
                id=message_id,
                content=result,
                tool_call_id=pending.call_id,
                function=pending.function,
            )
        )
        return events

    # ── reviews ──────────────────────────────────────────────────────────

    def enter_review(
        self, event: ReviewModeEvent, timestamp: datetime, index: int
    ) -> list[Event]:
        """Start a review."""
        self.review = _Review(
            started=timestamp, thread_id=self.review_threads.get(index)
        )
        return [_review_info("entered_review_mode", event, timestamp)]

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
        span_id = f"agent-review-{review.thread_id}"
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
        agent_span_id = f"agent-{pending.call_id}"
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

    def process_compacted(
        self, event: CompactedEvent, timestamp: datetime, index: int
    ) -> list[Event]:
        """Handle a local compaction checkpoint."""
        compaction = CompactionEvent(
            source=CODEX_EVENT_SOURCE,
            tokens_before=self.context_tokens,
            metadata={"trigger": "local", "message": event.message},
            timestamp=timestamp,
        )
        # replacement_history is the exact post-compaction context
        compacted_id = self.position_id(index)
        if event.replacement_history is not None:
            self.accumulated_messages = history_to_messages(
                event.replacement_history, id_prefix=compacted_id
            )
        elif event.message:
            # Codex re-injects the summary as a user-role bridge message
            # (codex-rs build_compacted_history), so mirror that role.
            self.accumulated_messages = [
                ChatMessageUser(id=compacted_id, content=event.message)
            ]
        else:
            self.accumulated_messages = []
        # The user turns codex kept can still be undone. Its summary is a
        # user-role message too, and is not a turn.
        self.user_turn_starts = [
            position
            for position, message in enumerate(self.accumulated_messages)
            if isinstance(message, ChatMessageUser)
            and not message.text.startswith(SUMMARY_PREFIX)
        ]
        return [compaction]

    def process_remote_compaction(
        self, event: ResponseCompaction, timestamp: datetime
    ) -> list[Event]:
        """Handle a remote/server-side compaction artifact (encrypted)."""
        compaction = CompactionEvent(
            source=CODEX_EVENT_SOURCE,
            tokens_before=self.context_tokens,
            metadata={"trigger": "remote", "encrypted": True},
            timestamp=timestamp,
        )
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
        """
        events: list[Event] = []
        for pending in self.pending_calls.values():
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
    """The later of ``timestamp`` and the events' timestamps."""
    return max([timestamp, *(event.timestamp for event in events)])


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
    from inspect_ai.util._span import current_span_id

    return SpanBeginEvent(
        id=span_id,
        name=name,
        type=span_type,
        parent_id=current_span_id(),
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
    call_id: str,
    function: str,
    arguments: dict[str, Any],
    result: str | list[Content],
    error: ToolCallError | None,
    timestamp: datetime,
    completed: datetime | None,
) -> list[Event]:
    """Regular tool span: SpanBegin(type='tool') → ToolEvent → SpanEnd."""
    tool_span_id = f"tool-{call_id}"
    tool_event = _to_tool_event(
        call_id=call_id,
        function=function,
        arguments=arguments,
        result=result,
        error=error,
        timestamp=timestamp,
        completed=completed,
    )
    tool_event.span_id = tool_span_id
    return [
        _span_begin(
            span_id=tool_span_id,
            name=function,
            span_type="tool",
            timestamp=timestamp,
        ),
        tool_event,
        SpanEndEvent(id=tool_span_id, timestamp=completed or timestamp),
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
    """
    meta = _session_meta(events)
    thread_id = meta.thread_id if meta else None
    has_usage_records = any(isinstance(e, TokenUsageRecord) for e in events)
    proc = _RolloutProcessor(
        thread_id=thread_id,
        max_depth=max_depth,
        child_loader=child_loader,
        has_usage_records=has_usage_records,
        review_threads=_review_threads(events, thread_id),
    )

    # A sub-agent's rollout starts with its parent's history. Replay it for
    # the messages only: the parent's own rollout has the events.
    own_start = _own_history_start(events, meta)
    if own_start:
        inherited = _RolloutProcessor(
            thread_id=thread_id, has_usage_records=has_usage_records
        )
        async for _ in _convert(inherited, events, 0, own_start):
            pass
        proc.accumulated_messages = inherited.accumulated_messages
        proc.user_turn_starts = inherited.user_turn_starts
        proc.current_model = inherited.current_model
        proc.last_timestamp = inherited.last_timestamp

    async for event in _convert(proc, events, own_start, len(events)):
        yield event


def review_thread_ids(events: Sequence[RolloutEvent]) -> list[str]:
    """The reviewing threads whose events conversion nests in this rollout.

    An importer uses this to tell a review thread that is part of its
    parent's transcript from one it has to import on its own: only a
    paginated thread's rollout names the thread that reviewed it.

    Args:
        events: Rollout events in file order (from ``parse_rollout_events``).
    """
    meta = _session_meta(events)
    threads = _review_threads(events, meta.thread_id if meta else None)
    return list(threads.values())


def _session_meta(events: Sequence[RolloutEvent]) -> SessionMetaEvent | None:
    """The rollout's own ``session_meta``.

    It is the first one. A referenced parent prefix comes before it, and
    fork-copied files have a second one.
    """
    return next((e for e in events if isinstance(e, SessionMetaEvent)), None)


def _review_threads(
    events: Sequence[RolloutEvent], thread_id: str | None
) -> dict[int, str]:
    """The thread that did each review, by the position of the review's start.

    While a review runs, a paginated thread's rollout also gets the
    reviewing thread's items, each with that thread's id.
    """
    threads: dict[int, str] = {}
    start: int | None = None
    for position, event in enumerate(events):
        if isinstance(event, ReviewModeEvent):
            start = position if event.entered else None
        elif (
            start is not None
            and start not in threads
            and isinstance(event, TurnItemEvent)
            and event.thread_id
            and event.thread_id != thread_id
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

    def lookahead_usage(position: int) -> ModelUsage | None:
        """Usage for the response being flushed in a legacy thread.

        The first usage-bearing token_count at/after ``position``, before
        the next model response. A thread with usage records has the usage
        of every response that completed, so one flushed here has none.
        """
        if proc.has_usage_records:
            return None
        for ahead_position in range(position, end):
            ahead = events[ahead_position]
            if proc.is_assistant_side(ahead):
                return None
            if isinstance(ahead, TokenCountEvent) and ahead.info:
                usage = usage_from_token_info(ahead.info)
                if usage is not None:
                    return usage
        return None

    for index in range(start, end):
        event = events[index]
        timestamp = proc.update_timestamp(event)

        if proc.review_result_next and isinstance(event, ResponseItem):
            proc.review_result_next = False
            if isinstance(event, ResponseMessage) and event.role == "assistant":
                proc.process_review_result(event, index)
                continue

        if proc.is_assistant_side(event):
            proc.buffer_assistant(event, timestamp, index)
            continue

        if proc.assistant_buffer and proc.ends_response(event):
            if isinstance(event, TokenUsageRecord):
                flushed = proc.flush_model(
                    usage=usage_from_tokens(event.usage), model=event.model
                )
            else:
                flushed = proc.flush_model(usage=lookahead_usage(index))
            for evt in flushed:
                yield evt

        if isinstance(event, ResponseMessage):
            proc.process_user_message(event, index)
        elif isinstance(event, ResponseAgentMessage):
            proc.process_agent_message(event, index)
        elif isinstance(
            event, (ResponseFunctionCallOutput, ResponseCustomToolCallOutput)
        ):
            for evt in await proc.process_call_output(
                event.call_id, event.output, timestamp, proc.item_id(event, index)
            ):
                yield evt
        elif isinstance(event, TokenUsageRecord):
            total = usage_from_tokens(event.usage)
            if total is not None:
                proc.context_tokens = total.total_tokens
        elif isinstance(event, SubAgentActivityEvent):
            proc.spawned.setdefault(event.event_id, event)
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
                proc.enter_review(event, timestamp, index)
                if event.entered
                else await proc.exit_review(event, timestamp)
            )
            for evt in review_events:
                yield evt

    # Flush any trailing model response, dangling tool calls and open review
    for evt in proc.flush_model():
        yield evt
    for evt in await proc.flush_pending():
        yield evt
    for evt in await proc.close_review(proc.last_timestamp):
        yield evt

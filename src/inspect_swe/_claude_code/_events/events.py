"""Event conversion for Claude Code sessions.

Converts Claude Code events to Scout event types:
- Assistant events -> ModelEvent
- Tool use -> ToolEvent
- Task tool calls -> SpanBeginEvent + SpanEndEvent (agent spans)
- System events -> InfoEvent
"""

import json
import re
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from logging import getLogger
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar, cast

from inspect_ai.event import (
    CompactionEvent,
    Event,
    InfoEvent,
    ModelEvent,
    SpanBeginEvent,
    SpanEndEvent,
    ToolEvent,
)
from inspect_ai.model import ContentText, ModelOutput
from inspect_ai.model._chat_message import ChatMessageAssistant
from inspect_ai.model._generate_config import GenerateConfig
from inspect_ai.model._model_output import ChatCompletionChoice, ModelUsage
from inspect_ai.tool._tool import ToolResult
from inspect_ai.tool._tool_call import ToolCallError

from inspect_swe._claude_code._events.toolview import tool_view

from .detection import (
    get_task_agent_info,
    get_timestamp,
    is_compact_boundary,
    is_skill_command,
    is_task_tool_call,
)
from .extraction import (
    _extract_content_blocks,
    extract_assistant_content,
    extract_compaction_info,
    extract_tool_result_messages,
    extract_usage,
    extract_user_message,
)
from .models import (
    AssistantEvent,
    AssistantMessage,
    BaseEvent,
    ContentToolUse,
    SystemEvent,
    TaskAgentInfo,
    ToolUseResult,
    UserEvent,
    parse_events,
)
from .tree import build_event_tree, flatten_tree_chronological, get_conversation_events
from .util import parse_timestamp as _parse_timestamp

logger = getLogger(__name__)

T = TypeVar("T")


# Sentinel timestamp for events with unparseable timestamps.
# Using epoch avoids extending timelines to the present day.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class AgentEventLoader(Protocol):
    """Callback for loading nested agent events from a tool result.

    Implementations may load events from files (inspect_scout) or from
    pre-buffered streaming events (default behaviour).
    """

    async def __call__(
        self,
        project_dir: Path | None,
        tool_result: dict[str, Any],
        subagent_events: dict[str, list[dict[str, Any]]] | None,
        max_depth: int,
        session_file: Path | None,
        agent_id: str | None,
        prompt: str | None = None,
    ) -> list[Event]: ...


def to_model_event(
    event: AssistantEvent,
    input_messages: list[Any],
    timestamp: datetime | None = None,
) -> ModelEvent:
    """Convert a Claude Code assistant event to ModelEvent.

    Args:
        event: Claude Code assistant event
        input_messages: The input messages for this model call
        timestamp: Pre-parsed timestamp. Falls back to parsing from event.

    Returns:
        ModelEvent object
    """
    message_content = event.message.content
    model_name = event.message.model or "unknown"

    # Extract content and tool calls
    content, tool_calls = extract_assistant_content(message_content)

    # Build output message
    if len(content) == 1 and isinstance(content[0], ContentText):
        output_content: str | list[Any] = content[0].text
    else:
        output_content = content if content else ""

    output_message = ChatMessageAssistant(
        id=event.message.id or None,
        content=output_content,
        tool_calls=tool_calls if tool_calls else None,
    )

    # Extract usage
    usage_data = extract_usage(event)
    usage = None
    if usage_data:
        input_tokens = usage_data.get("input_tokens", 0)
        output_tokens = usage_data.get("output_tokens", 0)
        cache_read = usage_data.get("cache_read_input_tokens", 0)
        cache_create = usage_data.get("cache_creation_input_tokens", 0)
        usage = ModelUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens + cache_read + cache_create,
            input_tokens_cache_read=cache_read if cache_read else None,
            input_tokens_cache_write=cache_create if cache_create else None,
        )

    # Determine stop reason
    stop_reason: Literal["stop", "tool_calls"] = "tool_calls" if tool_calls else "stop"

    output = ModelOutput(
        model=model_name,
        choices=[
            ChatCompletionChoice(
                message=output_message,
                stop_reason=stop_reason,
            )
        ],
        usage=usage,
    )

    return ModelEvent(
        model=model_name,
        input=list(input_messages),
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=output,
        timestamp=timestamp or _parse_timestamp(get_timestamp(event)) or _EPOCH,
    )


_PERSISTED_OUTPUT_PATH_RE = re.compile(r"Full output saved to:\s*(\S+)")


def _resolve_persisted_output(content: str, session_file: Path | None) -> str:
    """Inline the full content of a Claude Code <persisted-output> overflow file.

    Claude Code 2.1.x truncates large tool results in JSONL to a ~2KB preview
    wrapped in ``<persisted-output>`` and writes the full output to
    ``<session-dir>/tool-results/<id>.txt``. If *content* is such a wrapper,
    replace it with the file's contents; otherwise return unchanged.

    Every failure path is silent (returns *content*) — false positives are
    common (plan docs, prior conversation transcripts, anything that quotes
    the wrapper), and a missing/corrupt overflow file just means the user
    sees the original preview.
    """
    # Tight prefix anchor: prevents matching content that merely *quotes*
    # the wrapper somewhere in the middle (plan files, replayed transcripts).
    if not content.startswith("<persisted-output>"):
        return content
    match = _PERSISTED_OUTPUT_PATH_RE.search(content)
    if not match:
        return content
    raw_path = match.group(1).strip()
    # Reject paths containing escape sequences or real newlines — both
    # indicate the regex captured past the intended path (e.g. content was
    # JSON-encoded with literal "\n", or CLI text-wrapping inserted real
    # newlines into the line). The path string is unrecoverable.
    if "\\n" in raw_path or "\n" in raw_path or "\r" in raw_path:
        return content
    path = Path(raw_path)
    if not path.is_file():
        return content
    if session_file is not None:
        # Defensive: only follow paths under the session's project dir.
        try:
            path.resolve().relative_to(session_file.parent.resolve())
        except ValueError:
            return content
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return content


def to_tool_event(
    tool_use_block: ContentToolUse,
    tool_result: dict[str, Any] | None,
    timestamp: datetime,
    completed: datetime | None = None,
    session_file: Path | None = None,
) -> ToolEvent:
    """Create a ToolEvent from a tool_use block and its result.

    Args:
        tool_use_block: The ContentToolUse from assistant message
        tool_result: The tool_result content block from user message, or None
        timestamp: When the tool call started
        completed: When the tool call completed, or None
        session_file: Path to the session JSONL (used to resolve
            ``<persisted-output>`` overflow files for large tool results).

    Returns:
        ToolEvent object
    """
    tool_id = tool_use_block.id
    function_name = tool_use_block.name
    arguments = tool_use_block.input

    # Extract result if available
    result: ToolResult = ""
    error = None

    if tool_result:
        result_content = tool_result.get("content", "")
        is_error = tool_result.get("is_error", False)

        # Handle content that might be a list
        if isinstance(result_content, list):
            result = cast(ToolResult, _extract_content_blocks(result_content))
        elif isinstance(result_content, str):
            result = _resolve_persisted_output(result_content, session_file)
        else:
            result = str(result_content)

        if is_error:
            error_msg = result if isinstance(result, str) else str(result)
            error = ToolCallError(type="unknown", message=error_msg)

    arguments = arguments if isinstance(arguments, dict) else {}

    return ToolEvent(
        id=tool_id,
        type="function",
        function=function_name,
        arguments=arguments,
        result=result,
        timestamp=timestamp,
        completed=completed,
        error=error,
        view=tool_view(function_name, arguments),
    )


def to_info_event(
    source: str,
    data: Any,
    timestamp: datetime,
    metadata: dict[str, Any] | None = None,
) -> InfoEvent:
    """Create an InfoEvent.

    Args:
        source: Event source identifier
        data: Event data
        timestamp: When the event occurred
        metadata: Optional additional metadata

    Returns:
        InfoEvent object
    """
    return InfoEvent(
        source=source,
        data=data,
        timestamp=timestamp,
        metadata=metadata,
    )


def to_span_begin_event(
    span_id: str,
    name: str,
    span_type: str | None,
    timestamp: datetime,
    parent_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> SpanBeginEvent:
    """Create a SpanBeginEvent.

    Follows Inspect's ``span()`` pattern: when no explicit ``parent_id`` is
    provided, defaults to ``current_span_id()`` so that ``event_tree()``
    nests the span under its enclosing span.

    Args:
        span_id: Unique span identifier
        name: Span name
        span_type: Optional span type (e.g., "agent")
        timestamp: When the span started
        parent_id: Parent span ID if nested. Defaults to current_span_id().
        metadata: Optional additional metadata

    Returns:
        SpanBeginEvent object
    """
    from inspect_ai.util._span import current_span_id

    return SpanBeginEvent(
        id=span_id,
        name=name,
        type=span_type,
        parent_id=parent_id if parent_id is not None else current_span_id(),
        timestamp=timestamp,
        working_start=0.0,
        metadata=metadata,
    )


def to_span_end_event(
    span_id: str,
    timestamp: datetime,
    metadata: dict[str, Any] | None = None,
) -> SpanEndEvent:
    """Create a SpanEndEvent.

    Args:
        span_id: Span identifier (must match SpanBeginEvent.id)
        timestamp: When the span ended
        metadata: Optional additional metadata

    Returns:
        SpanEndEvent object
    """
    return SpanEndEvent(
        id=span_id,
        timestamp=timestamp,
        metadata=metadata,
    )


# =============================================================================
# Common Event Processing Helpers
# =============================================================================


def _extract_tool_use_blocks(
    message_content: list[Any],
    timestamp: datetime,
) -> list[tuple[ContentToolUse, datetime, bool, TaskAgentInfo | None]]:
    """Extract and parse tool_use blocks from an assistant message.

    Args:
        message_content: The content list from an assistant message
        timestamp: Timestamp of the assistant event

    Returns:
        List of tuples: (tool_use_block, timestamp, is_task, agent_info)
    """
    from .models import parse_content_block

    result = []
    for block in message_content:
        if not isinstance(block, dict):
            continue

        if block.get("type") == "tool_use":
            parsed_block = parse_content_block(block)
            if not isinstance(parsed_block, ContentToolUse):
                continue

            is_task = is_task_tool_call(parsed_block)
            agent_info = get_task_agent_info(parsed_block) if is_task else None
            result.append((parsed_block, timestamp, is_task, agent_info))

    return result


def _accumulate_user_messages(
    event: UserEvent,
    accumulated_messages: list[Any],
    tool_functions: dict[str, str] | None = None,
) -> None:
    """Extract and accumulate messages from a user event.

    Args:
        event: The user event to process
        accumulated_messages: List to append messages to (modified in place)
        tool_functions: Optional mapping of tool_use_id to function name
    """
    user_msg = extract_user_message(event)
    if user_msg:
        accumulated_messages.append(user_msg)

    tool_msgs = extract_tool_result_messages(event, tool_functions)
    accumulated_messages.extend(tool_msgs)


# =============================================================================
# Event Processing Core
# =============================================================================


@dataclass
class _PendingTool:
    """Tracks a pending tool call awaiting its result.

    In streaming mode, also buffers subagent events that arrive between
    the tool_use block and the tool_result.
    """

    tool_use_block: ContentToolUse
    timestamp: datetime
    is_task: bool
    agent_info: TaskAgentInfo | None
    buffered_subagent_events: list[dict[str, Any]] = field(default_factory=list)


class _EventProcessor:
    """Shared event-processing logic for both batch and streaming modes.

    Tracks accumulated input messages and pending tool calls. Both
    ``process_parsed_events()`` and ``claude_code_events()`` delegate
    their core assistant/user/system event handling here.
    """

    def __init__(
        self,
        project_dir: Path | None,
        max_depth: int,
        session_file: Path | None = None,
        agent_loader: AgentEventLoader | None = None,
    ) -> None:
        self.project_dir = project_dir
        self.max_depth = max_depth
        self.session_file = session_file
        self.agent_loader = agent_loader

        self.accumulated_messages: list[Any] = []
        self.pending_tools: dict[str, _PendingTool] = {}
        self.last_timestamp: datetime = _EPOCH
        # message.ids whose usage has already been attached to a ModelEvent
        self.usage_message_ids: set[str] = set()

    async def process_assistant(
        self,
        event: AssistantEvent,
        timestamp: datetime,
    ) -> list[Event]:
        """Process an assistant event and return Scout events.

        Yields a ModelEvent and tracks any tool_use blocks for later matching.
        """
        model_event = to_model_event(
            event, self.accumulated_messages, timestamp=timestamp
        )
        result: list[Event] = [model_event]

        # Fragments of one response that other lines (e.g. tool results) split
        # apart each carry the whole response's usage; count it only once.
        message_id = event.message.id
        if message_id is not None:
            if message_id in self.usage_message_ids:
                model_event.output.usage = None
            elif model_event.output.usage is not None:
                self.usage_message_ids.add(message_id)

        # Add assistant message to accumulated
        if model_event.output and model_event.output.message:
            self.accumulated_messages.append(model_event.output.message)

        # Extract and track tool_use blocks
        for tool_info in _extract_tool_use_blocks(event.message.content, timestamp):
            tool_use_block, ts, is_task, agent_info = tool_info
            self.pending_tools[tool_use_block.id] = _PendingTool(
                tool_use_block=tool_use_block,
                timestamp=ts,
                is_task=is_task,
                agent_info=agent_info,
            )

        return result

    async def process_user(
        self,
        event: UserEvent,
        timestamp: datetime,
        *,
        subagent_events_for_tool: (
            dict[str, dict[str, list[dict[str, Any]]]] | None
        ) = None,
    ) -> list[Event]:
        """Process a user event and return Scout events.

        Matches tool results to pending tool calls and yields completed
        tool spans. ``subagent_events_for_tool`` is an optional mapping
        from tool_use_id to grouped subagent events (used in streaming mode).
        """
        result: list[Event] = []
        content = event.message.content

        # Check for skill commands
        skill_name = is_skill_command(event)
        if skill_name:
            result.append(
                to_info_event(
                    source="skill_command",
                    data={"skill": skill_name},
                    timestamp=timestamp,
                )
            )

        # Extract agentId from toolUseResult if available
        event_agent_id: str | None = None
        if isinstance(event.toolUseResult, ToolUseResult):
            event_agent_id = event.toolUseResult.agentId

        # Build tool_use_id -> function name mapping before popping
        tool_functions: dict[str, str] = {
            tid: pt.tool_use_block.name for tid, pt in self.pending_tools.items()
        }

        # Process tool results
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_use_id = str(block.get("tool_use_id", ""))

                    if tool_use_id in self.pending_tools:
                        pending = self.pending_tools.pop(tool_use_id)

                        # Get subagent events (streaming mode buffers these)
                        subagent_dict: dict[str, list[dict[str, Any]]] | None = None
                        if subagent_events_for_tool:
                            subagent_dict = subagent_events_for_tool.get(tool_use_id)
                        elif pending.buffered_subagent_events:
                            subagent_dict = {}
                            for evt in pending.buffered_subagent_events:
                                sid = evt.get("sessionId", "")
                                subagent_dict.setdefault(sid, []).append(evt)

                        span_events = await _create_tool_span_events(
                            tool_use_block=pending.tool_use_block,
                            tool_result=block,
                            tool_timestamp=pending.timestamp,
                            result_timestamp=timestamp,
                            is_task=pending.is_task,
                            agent_info=pending.agent_info,
                            project_dir=self.project_dir,
                            subagent_events=subagent_dict,
                            max_depth=self.max_depth,
                            session_file=self.session_file,
                            agent_id=event_agent_id,
                            agent_loader=self.agent_loader,
                        )
                        result.extend(span_events)

        # Accumulate user and tool result messages
        _accumulate_user_messages(event, self.accumulated_messages, tool_functions)

        return result

    async def process_system(
        self,
        event: SystemEvent,
        timestamp: datetime,
    ) -> list[Event]:
        """Process a system event and return Scout events."""
        result: list[Event] = []
        if is_compact_boundary(event):
            compaction_info = extract_compaction_info(event)
            if compaction_info:
                result.append(
                    CompactionEvent(
                        source="claude_code",
                        tokens_before=compaction_info.pop("preTokens", None),
                        metadata=compaction_info,
                        timestamp=timestamp,
                    )
                )
                self.accumulated_messages.clear()
        return result

    async def flush_pending(self) -> list[Event]:
        """Yield events for any tool calls that never received a result."""
        result: list[Event] = []
        for pending in self.pending_tools.values():
            span_events = await _create_tool_span_events(
                tool_use_block=pending.tool_use_block,
                tool_result=None,
                tool_timestamp=pending.timestamp,
                result_timestamp=pending.timestamp,
                is_task=pending.is_task,
                agent_info=pending.agent_info,
                project_dir=None,  # Don't load agents for incomplete tools
                subagent_events=None,
                max_depth=0,
                session_file=self.session_file,
                agent_loader=self.agent_loader,
            )
            result.extend(span_events)
        return result

    def update_timestamp(self, event: BaseEvent) -> datetime:
        """Parse and track the latest timestamp, ensuring monotonic ordering."""
        timestamp = _parse_timestamp(get_timestamp(event)) or self.last_timestamp
        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + timedelta(milliseconds=1)
        self.last_timestamp = timestamp
        return timestamp


# =============================================================================
# Public Entry Points
# =============================================================================


async def _to_async_iter(items: Iterable[T]) -> AsyncIterator[T]:
    """Convert a sync iterable to an async iterator."""
    for item in items:
        yield item


async def claude_code_events(
    raw_events: Iterable[dict[str, Any]] | AsyncIterable[dict[str, Any]],
    project_dir: Path | None = None,
    max_depth: int = 5,
    session_file: Path | None = None,
    agent_loader: AgentEventLoader | None = None,
) -> AsyncIterator[Event]:
    """Convert raw Claude Code JSONL events to Inspect AI events.

    Processes events incrementally — yields Inspect AI events as soon as
    possible rather than buffering all input first. This enables real-time
    streaming from stdout in headless mode.

    Handles subagent event inlining: uses the ``isSidechain`` flag on each
    raw event to distinguish main-session events from subagent events.
    Subagent sessions are matched to parent Task tool calls via a FIFO queue:
    new Task tool_use blocks are enqueued in order, and each new subagent
    sessionId pops the next unmatched Task tool. If subagent events arrive
    before their Task tool_use block is processed, they are buffered and
    drained once the corresponding Task tool is registered.

    Args:
        raw_events: Iterable or AsyncIterable of raw event dictionaries.
        project_dir: Path to project directory for loading nested agent files.
        max_depth: Maximum depth for loading nested subagent events (0 = no loading)
        session_file: Path to the session JSONL file (for locating subagent files)
        agent_loader: Optional callback for loading nested agent events.
            If None, uses the default stream-based loader.

    Yields:
        Inspect AI Event objects (ModelEvent, ToolEvent, SpanBeginEvent, etc.)
    """
    from .models import parse_event

    # Convert sync iterable to async if needed
    if isinstance(raw_events, AsyncIterable):
        event_stream = raw_events
    else:
        event_stream = _to_async_iter(raw_events)

    proc = _EventProcessor(project_dir, max_depth, session_file, agent_loader)

    # Streaming-specific state for session routing
    session_to_tool: dict[str, str] = {}
    unmatched_task_tools: list[str] = []  # FIFO queue
    unmatched_subagent_events: dict[str, list[dict[str, Any]]] = {}

    # Consolidation buffer for consecutive assistant fragments
    pending_assistant: list[AssistantEvent] = []
    pending_assistant_id: str | None = None

    async def _flush_assistant_buffer() -> AsyncIterator[Event]:
        """Merge buffered assistant fragments and process the consolidated event."""
        nonlocal pending_assistant, pending_assistant_id
        if not pending_assistant:
            return

        # Merge fragments into a single AssistantEvent
        if len(pending_assistant) == 1:
            merged = pending_assistant[0]
        else:
            merged_content: list[dict[str, Any]] = []
            for frag in pending_assistant:
                merged_content.extend(frag.message.content)
            last = pending_assistant[-1]
            merged_message = AssistantMessage(
                role="assistant",
                model=last.message.model,
                id=last.message.id,
                content=merged_content,
                stop_reason=last.message.stop_reason,
                usage=last.message.usage,
            )
            merged = last.model_copy(update={"message": merged_message})

        pending_assistant = []
        pending_assistant_id = None

        # Process the consolidated event
        timestamp = proc.update_timestamp(merged)
        pending_before = set(proc.pending_tools.keys())
        for evt in await proc.process_assistant(merged, timestamp):
            yield evt

        # Enqueue newly registered Task tools (FIFO order)
        new_task_ids = [
            tid
            for tid in proc.pending_tools
            if tid not in pending_before and proc.pending_tools[tid].is_task
        ]
        unmatched_task_tools.extend(new_task_ids)

        # Drain early-arrival buffer for subagent sessions
        for sid in list(unmatched_subagent_events):
            if not unmatched_task_tools:
                break
            tool_id = unmatched_task_tools.pop(0)
            session_to_tool[sid] = tool_id
            proc.pending_tools[tool_id].buffered_subagent_events.extend(
                unmatched_subagent_events.pop(sid)
            )

    async for raw_event in event_stream:
        # Route subagent events by isSidechain flag
        if raw_event.get("isSidechain", False):
            session_id = raw_event.get("sessionId", "")

            if session_id not in session_to_tool:
                if unmatched_task_tools:
                    session_to_tool[session_id] = unmatched_task_tools.pop(0)
                else:
                    # Task tool_use hasn't been seen yet — buffer for later
                    unmatched_subagent_events.setdefault(session_id, []).append(
                        raw_event
                    )
                    continue

            pending_tool_id = session_to_tool[session_id]
            if pending_tool_id in proc.pending_tools:
                proc.pending_tools[pending_tool_id].buffered_subagent_events.append(
                    raw_event
                )
            continue

        # Skip non-conversation events
        event_type = raw_event.get("type")
        if event_type not in ("user", "assistant", "system", "attachment"):
            continue

        # Parse to Pydantic model
        try:
            pydantic_event = parse_event(raw_event)
        except Exception as e:
            logger.warning(f"Failed to parse event: {e}")
            continue
        if pydantic_event is None:
            continue

        # Assign wall-clock timestamp for streaming events that lack one
        if pydantic_event.timestamp is None:
            pydantic_event.timestamp = datetime.now(timezone.utc).isoformat()

        if isinstance(pydantic_event, AssistantEvent):
            msg_id = pydantic_event.message.id
            if msg_id is not None:
                if msg_id == pending_assistant_id:
                    # Same group — accumulate
                    pending_assistant.append(pydantic_event)
                else:
                    # New group — flush previous, start new
                    async for evt in _flush_assistant_buffer():
                        yield evt
                    pending_assistant = [pydantic_event]
                    pending_assistant_id = msg_id
            else:
                # No message id — flush buffer, process standalone
                async for evt in _flush_assistant_buffer():
                    yield evt

                timestamp = proc.update_timestamp(pydantic_event)
                pending_before = set(proc.pending_tools.keys())
                for evt in await proc.process_assistant(pydantic_event, timestamp):
                    yield evt

                new_task_ids = [
                    tid
                    for tid in proc.pending_tools
                    if tid not in pending_before and proc.pending_tools[tid].is_task
                ]
                unmatched_task_tools.extend(new_task_ids)

                for sid in list(unmatched_subagent_events):
                    if not unmatched_task_tools:
                        break
                    tool_id = unmatched_task_tools.pop(0)
                    session_to_tool[sid] = tool_id
                    proc.pending_tools[tool_id].buffered_subagent_events.extend(
                        unmatched_subagent_events.pop(sid)
                    )

        elif isinstance(pydantic_event, UserEvent):
            # Flush any pending assistant fragments before processing user event
            async for evt in _flush_assistant_buffer():
                yield evt

            timestamp = proc.update_timestamp(pydantic_event)
            for evt in await proc.process_user(pydantic_event, timestamp):
                yield evt

        elif isinstance(pydantic_event, SystemEvent):
            # Flush any pending assistant fragments before processing system event
            async for evt in _flush_assistant_buffer():
                yield evt

            timestamp = proc.update_timestamp(pydantic_event)
            for evt in await proc.process_system(pydantic_event, timestamp):
                yield evt

    # Flush any remaining assistant fragments
    async for evt in _flush_assistant_buffer():
        yield evt

    # Flush pending tool calls
    for evt in await proc.flush_pending():
        yield evt


async def process_parsed_events(
    events: Sequence[BaseEvent],
    project_dir: Path | None = None,
    max_depth: int = 5,
    session_file: Path | None = None,
    agent_loader: AgentEventLoader | None = None,
) -> AsyncIterator[Event]:
    """Convert parsed Claude Code events to Scout events.

    This is the core conversion function for already-parsed Pydantic models.
    Use this when you have pre-validated events (e.g., from transcript processing).

    For raw dict streams (e.g., from stdout), use claude_code_events() instead.

    Args:
        events: Chronologically ordered Claude Code events (Pydantic models)
        project_dir: Path to project directory (for loading agent files)
        max_depth: Maximum depth for loading nested subagent events (0 = no loading)
        session_file: Path to the session JSONL file (for locating subagent files)
        agent_loader: Optional callback for loading nested agent events.
            If None, uses the default stream-based loader.

    Yields:
        Scout Event objects (ModelEvent, ToolEvent, SpanBeginEvent, etc.)
    """
    proc = _EventProcessor(project_dir, max_depth, session_file, agent_loader)

    for event in events:
        timestamp = proc.update_timestamp(event)

        if isinstance(event, AssistantEvent):
            for evt in await proc.process_assistant(event, timestamp):
                yield evt

        elif isinstance(event, UserEvent):
            for evt in await proc.process_user(event, timestamp):
                yield evt

        elif isinstance(event, SystemEvent):
            for evt in await proc.process_system(event, timestamp):
                yield evt

    # Flush pending tool calls
    for evt in await proc.flush_pending():
        yield evt


async def _create_tool_span_events(
    tool_use_block: ContentToolUse,
    tool_result: dict[str, Any] | None,
    tool_timestamp: datetime,
    result_timestamp: datetime,
    is_task: bool,
    agent_info: TaskAgentInfo | None,
    project_dir: Path | None,
    subagent_events: dict[str, list[dict[str, Any]]] | None = None,
    max_depth: int = 5,
    session_file: Path | None = None,
    agent_id: str | None = None,
    agent_loader: AgentEventLoader | None = None,
) -> list[Event]:
    """Create the complete span structure for a tool call.

    Follows Inspect's pattern where ToolEvent is inside the span:

    Regular tools:
      SpanBeginEvent(type="tool", name="Bash")
        ToolEvent(function="Bash", ...)
      SpanEndEvent

    Task tools (agent spawns):
      SpanBeginEvent(type="tool", name="Task")
        ToolEvent(function="Task", ...)
        SpanBeginEvent(type="agent", name="Explore")
          InfoEvent (task description)
          [nested agent events...]
        SpanEndEvent  # agent span
      SpanEndEvent  # tool span

    Args:
        tool_use_block: The tool_use content block
        tool_result: The tool_result content block (may be None)
        tool_timestamp: When the tool was called
        result_timestamp: When the result was received
        is_task: Whether this is a Task tool call (agent spawn)
        agent_info: Agent info if is_task is True
        project_dir: Project directory for loading agent files
        subagent_events: Pre-grouped subagent events by sessionId (streaming mode)
        max_depth: Maximum depth for loading nested subagent events (0 = no loading)
        session_file: Path to the session JSONL file (for locating subagent files)
        agent_id: Pre-extracted agent ID (e.g., from toolUseResult.agentId)
        agent_loader: Optional callback for loading nested agent events.
            If None, uses the default stream-based loader.

    Returns:
        List of events in correct order
    """
    events: list[Event] = []
    tool_id = tool_use_block.id

    # For Task tools with agent info, emit just the agent span (no tool wrapper)
    if is_task and agent_info:
        agent_span_id = f"agent-{tool_id}"
        agent_name = agent_info.name or agent_info.subagent_type

        # SpanBeginEvent for agent (directly under parent, no tool wrapper)
        events.append(
            to_span_begin_event(
                span_id=agent_span_id,
                name=agent_name or "agent",
                span_type="agent",
                timestamp=tool_timestamp,
                metadata={
                    "description": agent_info.description,
                },
            )
        )

        # ToolEvent inside the agent span (for metadata/audit)
        tool_event = to_tool_event(
            tool_use_block,
            tool_result,
            tool_timestamp,
            completed=result_timestamp,
            session_file=session_file,
        )
        tool_event.span_id = agent_span_id
        tool_event.agent_span_id = agent_span_id
        events.append(tool_event)

        # Load and process nested agent events
        if tool_result:
            loader = agent_loader or _load_agent_events
            agent_events = await loader(
                project_dir,
                tool_result,
                subagent_events,
                max_depth=max_depth,
                session_file=session_file,
                agent_id=agent_id,
                prompt=agent_info.prompt if agent_info else None,
            )
            # Re-parent top-level items so event_tree() nests them
            # under the agent span
            for evt in agent_events:
                if isinstance(evt, SpanBeginEvent):
                    if evt.parent_id is None:
                        evt.parent_id = agent_span_id
                elif not isinstance(evt, SpanEndEvent):
                    if evt.span_id is None:
                        evt.span_id = agent_span_id
            events.extend(agent_events)

        # SpanEndEvent for agent
        events.append(to_span_end_event(agent_span_id, result_timestamp))
    else:
        # Regular tool: wrap in tool span
        tool_span_id = f"tool-{tool_id}"

        events.append(
            to_span_begin_event(
                span_id=tool_span_id,
                name=tool_use_block.name,
                span_type="tool",
                timestamp=tool_timestamp,
            )
        )

        tool_event = to_tool_event(
            tool_use_block,
            tool_result,
            tool_timestamp,
            completed=result_timestamp,
            session_file=session_file,
        )
        tool_event.span_id = tool_span_id
        events.append(tool_event)

        events.append(to_span_end_event(tool_span_id, result_timestamp))

    return events


def _read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping malformed lines."""
    events: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError as ex:
                    logger.warning("Skipping malformed JSONL line in %s: %s", path, ex)
    except OSError as ex:
        logger.warning("Failed to read JSONL file %s: %s", path, ex)
    return events


async def _load_agent_events(
    project_dir: Path | None,
    tool_result: dict[str, Any],
    subagent_events: dict[str, list[dict[str, Any]]] | None = None,
    max_depth: int = 5,
    session_file: Path | None = None,
    agent_id: str | None = None,
    prompt: str | None = None,
) -> list[Event]:
    """Load and process events from an agent session file or stream.

    Args:
        project_dir: Path to project directory (for file-based loading)
        tool_result: The tool_result block that completed the agent
        subagent_events: Pre-grouped subagent events by sessionId (streaming mode).
            Note: In streaming mode, events are keyed by sessionId (not agentId).
        max_depth: Maximum remaining depth for loading nested subagents (0 = no loading)
        session_file: Path to the parent session JSONL file (for locating subagent files)
        agent_id: Pre-extracted agent ID (e.g., from toolUseResult.agentId)
        prompt: The agent's prompt (used for file matching with team agents)

    Returns:
        List of Scout events from the agent session
    """
    if max_depth <= 0:
        return []

    raw_events: list[dict[str, Any]] | None = None

    # Use stream-provided events (inline subagent events from stdout, or
    # pre-2.1.x session files where sub-agent events are inlined in the
    # main file under isSidechain=true).
    # subagent_events is keyed by sessionId; collect all buffered events
    # for this tool since they all belong to this agent (one subagent
    # session per Task tool).
    if subagent_events:
        all_events = []
        for session_events in subagent_events.values():
            all_events.extend(session_events)
        if all_events:
            raw_events = all_events

    # 2.1.x layout: sub-agent activity lives in a sibling file at
    # <session_dir>/<session-stem>/subagents/agent-<agent_id>.jsonl.
    if not raw_events and session_file is not None and agent_id:
        agent_file = (
            session_file.parent
            / session_file.stem
            / "subagents"
            / f"agent-{agent_id}.jsonl"
        )
        if agent_file.exists():
            raw_events = _read_jsonl_file(agent_file)
        # The meta sidecar (agent-<id>.meta.json) carries agentType /
        # description, but the caller already has those from the parent's
        # tool_use arguments — no need to read it here.

    if not raw_events:
        return []

    # Parse to Pydantic models and consolidate assistant fragments
    from .models import consolidate_assistant_events

    agent_events = parse_events(raw_events)
    agent_events = consolidate_assistant_events(agent_events)

    # Build tree and flatten
    tree = build_event_tree(agent_events)
    flat_events = flatten_tree_chronological(tree)

    # Filter to conversation events
    conversation_events = get_conversation_events(flat_events)

    # Convert to Scout events, with bounded recursion for nested subagents.
    # Pass session_file so nested sub-agents (Agent spawning Agent) can find
    # their own files under the same subagents/ directory.
    next_depth = max_depth - 1
    result: list[Event] = []
    async for event in process_parsed_events(
        conversation_events,
        project_dir=project_dir,
        max_depth=next_depth,
        session_file=session_file,
    ):
        result.append(event)
    return result

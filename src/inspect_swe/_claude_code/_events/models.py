"""Pydantic models for Claude Code JSONL event format.

These models define the expected structure of Claude Code session events.
Using Pydantic validation ensures we fail loudly if the format changes.
"""

from logging import getLogger
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

logger = getLogger(__name__)

# =============================================================================
# Content Block Models
# =============================================================================


class ContentText(BaseModel):
    """Text content block in assistant messages."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["text"]
    text: str


class ContentThinking(BaseModel):
    """Thinking/reasoning content block in assistant messages."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["thinking"]
    thinking: str
    signature: str | None = None


class ContentToolUse(BaseModel):
    """Tool use content block in assistant messages."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ContentToolResult(BaseModel):
    """Tool result content block in user messages."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["tool_result"]
    tool_use_id: str
    content: str | list[dict[str, Any]] = ""
    is_error: bool = False


# Union of content block types
ContentBlock = ContentText | ContentThinking | ContentToolUse


# =============================================================================
# Usage Model
# =============================================================================


class Usage(BaseModel):
    """Token usage information from assistant messages."""

    model_config = ConfigDict(extra="ignore")

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


# =============================================================================
# Message Models
# =============================================================================


class UserMessage(BaseModel):
    """User message structure."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["user"] = "user"
    content: str | list[dict[str, Any]] = ""


class AssistantMessage(BaseModel):
    """Assistant message structure."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["assistant"] = "assistant"
    model: str | None = None
    id: str | None = None
    content: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str | None = None
    usage: Usage | None = None


# =============================================================================
# Tool Use Result Model (for Task agent spawns)
# =============================================================================


class ToolUseResult(BaseModel):
    """Result from a Task/Agent tool call (agent subprocess)."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    status: str = "completed"
    agentId: str | None = Field(
        default=None,
        validation_alias=AliasChoices("agentId", "agent_id"),
    )
    prompt: str | None = None
    content: list[dict[str, Any]] | str = Field(default_factory=list)
    totalDurationMs: int | None = None
    totalTokens: int | None = None
    totalToolUseCount: int | None = None


# =============================================================================
# Task Agent Info (extracted from Task tool_use blocks)
# =============================================================================


class TaskAgentInfo(BaseModel):
    """Typed info extracted from a Task/Agent tool call (agent spawn).

    Replaces the untyped dict[str, Any] previously threaded through the
    event processing pipeline.
    """

    model_config = ConfigDict(frozen=True)

    subagent_type: str
    description: str
    prompt: str
    tool_use_id: str
    name: str | None = None


# =============================================================================
# Compaction Metadata Model
# =============================================================================


class CompactMetadata(BaseModel):
    """Metadata for compaction boundary events."""

    model_config = ConfigDict(extra="ignore")

    trigger: str = "auto"
    preTokens: int | None = None


# =============================================================================
# Base Event Model
# =============================================================================


class BaseEvent(BaseModel):
    """Base model for all Claude Code events.

    Common fields shared by all event types.
    """

    model_config = ConfigDict(extra="ignore")

    uuid: str
    parentUuid: str | None = None
    timestamp: str | None = None
    sessionId: str | None = None
    type: str
    isSidechain: bool = False
    cwd: str | None = None
    version: str | None = None
    gitBranch: str | None = None
    slug: str | None = None
    # 2.1.x: sub-agent files (subagents/agent-<id>.jsonl) carry this on every event.
    agentId: str | None = None


# =============================================================================
# Specific Event Models
# =============================================================================


class UserEvent(BaseEvent):
    """User message event."""

    type: Literal["user"] = "user"
    message: UserMessage
    isCompactSummary: bool = False
    toolUseResult: ToolUseResult | list[dict[str, Any]] | str | None = None


class AssistantEvent(BaseEvent):
    """Assistant response event."""

    type: Literal["assistant"] = "assistant"
    message: AssistantMessage


class SystemEvent(BaseEvent):
    """System event (compaction, turn duration, etc.)."""

    type: Literal["system"] = "system"
    subtype: str | None = None
    content: str | None = None
    compactMetadata: CompactMetadata | None = None


# Union of all event types
Event = Annotated[
    UserEvent | AssistantEvent | SystemEvent,
    Field(discriminator="type"),
]


# =============================================================================
# Parsing Functions
# =============================================================================


def parse_event(raw: dict[str, Any]) -> BaseEvent | None:
    """Parse a raw event dict into a typed event model.

    Args:
        raw: Raw event dictionary from JSONL

    Returns:
        Typed event model, or None for unsupported event types.
    """
    event_type = raw.get("type", "unknown")

    if event_type == "user":
        return UserEvent.model_validate(raw)
    elif event_type == "assistant":
        return AssistantEvent.model_validate(raw)
    elif event_type == "system":
        return SystemEvent.model_validate(raw)
    elif event_type == "attachment":
        return _parse_queued_message(raw)
    else:
        return None


def _parse_queued_message(raw: dict[str, Any]) -> UserEvent | None:
    """Parse a message Claude Code queued while the model was working.

    A message that arrives mid-turn (typed by the user, or a background task's
    notification) is stored as a ``queued_command`` attachment, not as a user
    line, and is sent to the model with the next request. It becomes the user
    event it would have been had Claude Code been idle.

    Args:
        raw: Raw attachment line from JSONL

    Returns:
        UserEvent, or None for other attachments and ones that can't be read.
    """
    attachment = raw.get("attachment")
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return None
    prompt = attachment.get("prompt")
    uuid = raw.get("uuid")
    if not prompt or not uuid:
        return None
    try:
        # Give the message an ID of its own. Later lines name the attachment as
        # their parent, and it can hang off one of several parallel tool results:
        # following it would order the rest of the turn before the other results.
        return UserEvent.model_validate(
            {
                **raw,
                "type": "user",
                "uuid": f"{uuid}-queued",
                "message": {"role": "user", "content": prompt},
            }
        )
    except ValidationError as ex:
        logger.warning("Skipping a queued message that can't be read: %s", ex)
        return None


# Event types we know how to parse. Unknown types are silently skipped
# since the Claude Code JSONL format may add new event types over time.
_SUPPORTED_EVENT_TYPES = {"user", "assistant", "system", "attachment"}


def parse_events(raw_events: list[dict[str, Any]]) -> list[BaseEvent]:
    """Parse a list of raw events into typed event models.

    Only parses known event types; unknown types are silently skipped
    since the Claude Code JSONL format is a moving target.

    Args:
        raw_events: List of raw event dictionaries

    Returns:
        List of typed event models
    """
    result: list[BaseEvent] = []
    latest = ""
    for e in raw_events:
        if e.get("type") in _SUPPORTED_EVENT_TYPES:
            parsed = parse_event(e)
            if parsed is None:
                continue
            # An attachment is stamped with when the message was typed. It was
            # delivered where its line is, so date it no earlier than the lines
            # before it, or it sorts into a request that never contained it.
            if e["type"] == "attachment":
                parsed.timestamp = max(latest, parsed.timestamp or "") or None
            else:
                latest = max(latest, parsed.timestamp or "")
            result.append(parsed)
    return result


def consolidate_assistant_events(events: list[BaseEvent]) -> list[BaseEvent]:
    """Merge consecutive assistant fragments sharing the same message.id.

    Claude Code streams assistant responses as multiple JSONL events per API
    call. Each fragment has the same message.id but contains different content
    blocks (thinking, text, tool_use). This function merges them into single
    AssistantEvents with combined content and the final fragment's
    usage/stop_reason.

    Non-assistant events and assistant events without a message.id pass through
    unchanged.

    Args:
        events: List of parsed events

    Returns:
        List of events with consecutive assistant fragments merged
    """
    if not events:
        return events

    result: list[BaseEvent] = []
    # Pending group: list of AssistantEvents sharing the same message.id
    pending: list[AssistantEvent] = []
    pending_id: str | None = None

    def _flush_pending() -> None:
        """Merge pending assistant events and append to result."""
        if not pending:
            return
        if len(pending) == 1:
            result.append(pending[0])
        else:
            # Merge: combine content lists, keep last fragment's metadata
            merged_content: list[dict[str, Any]] = []
            for evt in pending:
                merged_content.extend(evt.message.content)

            last = pending[-1]
            merged_message = AssistantMessage(
                role="assistant",
                model=last.message.model,
                id=last.message.id,
                content=merged_content,
                stop_reason=last.message.stop_reason,
                usage=last.message.usage,
            )
            merged_event = last.model_copy(update={"message": merged_message})
            result.append(merged_event)

    for event in events:
        if isinstance(event, AssistantEvent) and event.message.id is not None:
            msg_id = event.message.id
            if msg_id == pending_id:
                # Same group — accumulate
                pending.append(event)
            else:
                # New group — flush previous, start new
                _flush_pending()
                pending = [event]
                pending_id = msg_id
        else:
            # Non-assistant or no id — flush and pass through
            _flush_pending()
            pending = []
            pending_id = None
            result.append(event)

    _flush_pending()
    return result


def parse_content_block(
    raw: dict[str, Any],
) -> ContentText | ContentThinking | ContentToolUse | dict[str, Any]:
    """Parse a content block from assistant message.

    Args:
        raw: Raw content block dictionary

    Returns:
        Typed content block, or original dict if unknown type
    """
    block_type = raw.get("type", "")

    if block_type == "text":
        return ContentText.model_validate(raw)
    elif block_type == "thinking":
        return ContentThinking.model_validate(raw)
    elif block_type == "tool_use":
        return ContentToolUse.model_validate(raw)
    else:
        # Return raw dict for unknown types
        return raw


def parse_tool_result(raw: dict[str, Any]) -> ContentToolResult | None:
    """Parse a tool result content block.

    Args:
        raw: Raw content block dictionary

    Returns:
        ContentToolResult if valid, None otherwise
    """
    if raw.get("type") != "tool_result":
        return None
    return ContentToolResult.model_validate(raw)

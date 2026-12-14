"""Pydantic models for the Codex CLI rollout JSONL format.

Codex persists each thread as a rollout file
(``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<ts>-<thread-id>.jsonl``) where
every line is an envelope ``{"timestamp", "type", "payload"}`` (plus an
optional ``ordinal`` for paginated threads). The ``type``/``payload`` pair is
an adjacently-tagged ``RolloutItem``; ``response_item`` and ``event_msg``
payloads are further discriminated on ``payload["type"]``.

A thread is written in one of two history modes. A paginated thread (the
only mode current codex writes) records each finished turn item as an
``item_completed`` event and each model response's usage as a
``token_usage_record`` line. A legacy thread has one event type per kind of
item, and cumulative ``token_count`` events from before codex wrote usage
records.

The rollout format is a moving target (there is no format-version field), so
parsing is deliberately lenient: models use ``extra="ignore"``, unknown item
and event types are silently dropped, and validation failures skip the line
with a warning. Ground truth: ``codex-rs/protocol/src/protocol.rs`` and
``codex-rs/protocol/src/models.rs`` in openai/codex.
"""

from collections.abc import Iterable, Sequence
from logging import getLogger
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    model_validator,
)

logger = getLogger(__name__)


class RolloutEvent(BaseModel):
    """Base class for parsed rollout lines.

    ``timestamp`` (RFC3339 string) and ``ordinal`` (the line's position in
    a paginated thread) are taken from the line envelope.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    timestamp: str | None = None
    ordinal: int | None = None


# ── session_meta ─────────────────────────────────────────────────────────


class GitInfo(BaseModel):
    """Git metadata collected at session start."""

    model_config = ConfigDict(extra="ignore")

    commit_hash: str | None = None
    branch: str | None = None
    repository_url: str | None = None


class HistoryBase(BaseModel):
    """Exclusive prefix of another rollout inherited by reference."""

    model_config = ConfigDict(extra="ignore")

    thread_id: str
    end_ordinal_exclusive: int


# Sub-agent threads codex starts for its own housekeeping
_INTERNAL_SUBAGENTS = ("compact", "memory_consolidation")
# The thread that reviews an approval request has a kind codex names itself
_GUARDIAN_SUBAGENT = "guardian"

ThreadKind = Literal["primary", "review", "spawned", "internal"]
"""How a thread relates to other threads.

- ``primary``: started by the user or a client (cli, exec, mcp, ...)
- ``review``: a review-mode thread
- ``spawned``: a sub-agent started with ``spawn_agent``
- ``internal``: housekeeping (compaction, memory consolidation, the guardian
  that reviews approval requests)
"""


class SessionMetaEvent(RolloutEvent):
    """The ``session_meta`` line (first line of every rollout file).

    Fork-copied files may contain a second ``session_meta`` mid-file (the
    source thread's); readers treat the first as the file's identity.

    A field whose value has a type this model does not expect is read as
    absent, so a change to one field does not cost the whole file.
    """

    id: str | None = None
    session_id: str | None = None
    forked_from_id: str | None = None
    parent_thread_id: str | None = None
    cwd: str | None = None
    originator: str | None = None
    cli_version: str | None = None
    # "cli" | "vscode" | "exec" | "mcp" | {"custom": ...} | {"subagent": ...} | ...
    source: str | dict[str, Any] | None = None
    agent_nickname: str | None = None
    agent_role: str | None = None
    model_provider: str | None = None
    history_mode: str = "legacy"
    history_base: HistoryBase | None = None
    # A sub-agent's file starts with a copy of its parent's history. Its own
    # lines start at this ordinal.
    subagent_history_start_ordinal: int | None = None
    git: GitInfo | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _drop_invalid_fields(
        cls, data: Any, handler: ModelWrapValidatorHandler["SessionMetaEvent"]
    ) -> "SessionMetaEvent":
        try:
            return handler(data)
        except ValidationError as ex:
            if not isinstance(data, dict):
                raise
            invalid = {error["loc"][0] for error in ex.errors() if error["loc"]}
            logger.warning(f"Ignoring invalid session_meta fields: {sorted(invalid)}")
            return handler({k: v for k, v in data.items() if k not in invalid})

    @model_validator(mode="after")
    def _backfill_ids(self) -> "SessionMetaEvent":
        # Older files have only id; newer files carry both id and session_id.
        if self.id is None:
            self.id = self.session_id
        if self.session_id is None:
            self.session_id = self.id
        return self

    @property
    def thread_id(self) -> str | None:
        """The thread id (rollout identity)."""
        return self.id

    def subagent_source(self) -> str | dict[str, Any] | None:
        """The subagent classification, if this is a subagent thread.

        Returns e.g. ``"review"``, ``"compact"`` or ``{"thread_spawn": {...}}``.
        """
        if isinstance(self.source, dict):
            subagent = self.source.get("subagent")
            if isinstance(subagent, (str, dict)):
                return subagent
        return None

    def thread_kind(self) -> ThreadKind:
        """Classify the thread from its ``source``.

        A sub-agent kind this code does not know is reported as ``primary``,
        so importers keep the thread instead of dropping it.
        """
        if isinstance(self.source, dict) and "internal" in self.source:
            return "internal"
        subagent = self.subagent_source()
        if subagent is None:
            return "primary"
        if isinstance(subagent, dict):
            if "thread_spawn" in subagent:
                return "spawned"
            is_guardian = subagent.get("other") == _GUARDIAN_SUBAGENT
            return "internal" if is_guardian else "primary"
        if subagent == "review":
            return "review"
        return "internal" if subagent in _INTERNAL_SUBAGENTS else "primary"


# ── response_item variants ───────────────────────────────────────────────


def message_content_kinds(passthrough: Any) -> list[str]:
    """What codex says each content item of a message is, e.g. ``user.text``.

    Args:
        passthrough: The message item's
            ``internal_chat_message_metadata_passthrough`` value.

    Returns:
        One kind per content item. Empty when the file does not say (written
        before codex annotated messages).
    """
    kinds = (
        passthrough.get("content_item_kinds") if isinstance(passthrough, dict) else None
    )
    if not isinstance(kinds, list):
        return []
    return [kind for kind in kinds if isinstance(kind, str)]


class ResponseItem(RolloutEvent):
    """A ``response_item`` line: one item of the model-visible conversation.

    ``id`` is the item's own id. Files written before codex recorded item
    ids have none.

    The rest comes from the line's ``metadata``. ``compaction_output`` is
    set for an item that a compaction's model call returned. Codex writes
    those when it makes the compaction itself. They are no turn of the
    conversation.

    ``history_sequence`` numbers the item in the thread's history. On an
    item of a model response, ``sampled_through`` is the sequence of the
    last item the request held: codex records what arrives while a
    response is on its way before the response's own items.
    """

    id: str | None = None
    compaction_output: bool = False
    history_sequence: int | None = None
    sampled_through: int | None = None


class ResponseMessage(ResponseItem):
    """A ``message`` response item (user / assistant / developer)."""

    role: str = "user"
    content: list[dict[str, Any]] | str = Field(default_factory=list)
    internal_chat_message_metadata_passthrough: dict[str, Any] | None = None

    @property
    def content_kinds(self) -> list[str]:
        """What codex says each content item is (see ``message_content_kinds``)."""
        return message_content_kinds(self.internal_chat_message_metadata_passthrough)


class ResponseAgentMessage(ResponseItem):
    """An ``agent_message`` item: a message from another agent of the session.

    A parent's task for a sub-agent and the sub-agent's reply both arrive
    this way. ``author`` and ``recipient`` are agent paths (``/root``,
    ``/root/<task name>``).
    """

    author: str | None = None
    recipient: str | None = None
    content: list[dict[str, Any]] | str = Field(default_factory=list)


class ResponseReasoning(ResponseItem):
    """A ``reasoning`` response item.

    ``summary`` holds readable summaries; ``content`` holds plaintext
    reasoning (rare — only some providers); ``encrypted_content`` is opaque.
    """

    summary: list[dict[str, Any]] = Field(default_factory=list)
    content: list[dict[str, Any]] | None = None
    encrypted_content: str | None = None


class ResponseFunctionCall(ResponseItem):
    """A ``function_call`` response item (shell, update_plan, MCP, ...)."""

    name: str = ""
    arguments: str = ""  # JSON-encoded string
    call_id: str = ""


class ResponseFunctionCallOutput(ResponseItem):
    """A ``function_call_output`` response item.

    ``output`` is polymorphic on the wire: a plain string, an array of
    content items, or (in very old files) a JSON-encoded string of
    ``{"output": ..., "metadata": {"exit_code": ...}}``.

    ``name`` is the tool the output is from. Codex sets it on an output it
    adds to a call that already has one.
    """

    call_id: str = ""
    name: str | None = None
    output: Any = None


class ResponseLocalShellCall(ResponseItem):
    """A ``local_shell_call`` item (models with the hosted local-shell tool)."""

    call_id: str | None = None
    status: str | None = None
    action: dict[str, Any] = Field(default_factory=dict)


class ResponseCustomToolCall(ResponseItem):
    """A ``custom_tool_call`` item (freeform tools, e.g. apply_patch)."""

    call_id: str = ""
    name: str = ""
    input: str = ""


class ResponseCustomToolCallOutput(ResponseItem):
    """A ``custom_tool_call_output`` item."""

    call_id: str = ""
    name: str | None = None
    output: Any = None


class ResponseWebSearchCall(ResponseItem):
    """A ``web_search_call`` hosted-tool item (no separate output item)."""

    status: str | None = None
    action: dict[str, Any] | None = None


class ResponseCompaction(ResponseItem):
    """A remote/server-side compaction artifact.

    Covers ``compaction`` (alias ``compaction_summary``) and
    ``context_compaction`` items — both carry only encrypted content.
    """

    encrypted_content: str | None = None


# ── other rollout item variants ──────────────────────────────────────────


class TokenUsageRecord(RolloutEvent):
    """A ``token_usage_record`` line: the usage of one completed model response.

    Codex writes it after the response's items, so it also marks where the
    response ends. ``usage`` has the same keys as a ``token_count`` event's
    ``last_token_usage``.
    """

    response_id: str | None = None
    model: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class CompactedEvent(RolloutEvent):
    """A ``compacted`` item (compaction checkpoint).

    ``message`` is the plaintext summary, empty when the summary is an
    encrypted ``compaction`` item. ``replacement_history`` is the complete
    post-compaction in-context history (raw response items).
    ``latest_token_usage_record`` is the usage record of the thread's latest
    model response. It is the compaction call's own when its
    ``response_id`` is ``compaction_response_id``.
    """

    message: str = ""
    replacement_history: list[dict[str, Any]] | None = None
    compaction_response_id: str | None = None
    latest_token_usage_record: TokenUsageRecord | None = None


class TurnContextEvent(RolloutEvent):
    """A ``turn_context`` item — the model in effect for a turn."""

    model: str | None = None


# ── persisted event_msg variants we consume ──────────────────────────────


class TokenCountEvent(RolloutEvent):
    """A ``token_count`` event — cumulative and last-turn usage."""

    info: dict[str, Any] | None = None


class TurnAbortedEvent(RolloutEvent):
    """A ``turn_aborted`` event (interrupt, replacement, budget, ...)."""

    reason: str | None = None


class TurnCompleteEvent(RolloutEvent):
    """A ``task_complete`` / ``turn_complete`` event — carries terminal turn errors."""

    error: str | dict[str, Any] | None = None


class ThreadRolledBackEvent(RolloutEvent):
    """A ``thread_rolled_back`` event — the user undid ``num_turns`` turns.

    Rollout files are append-only, so rolled-back lines remain in the file
    before this marker.
    """

    num_turns: int = 0


class SubAgentActivityEvent(RolloutEvent):
    """A sub-agent lifecycle event linking a spawn to its child thread.

    Legacy threads write it as a ``sub_agent_activity`` event and paginated
    threads as an ``item_completed`` event with a ``SubAgentActivity`` item.

    ``kind`` is "started" | "interacted" | "interrupted" | "completed". The
    "started" event of a ``spawn_agent`` call reuses the call's id as
    ``event_id``. A spawn made from inside another tool call (code mode's
    ``exec``) has no call of its own, and its "started" event has its own id.
    """

    event_id: str
    kind: str | None = None
    agent_thread_id: str
    agent_path: str | None = None


class ReviewModeEvent(RolloutEvent):
    """The start or end of a review.

    Legacy threads write ``entered_review_mode`` / ``exited_review_mode``
    events and paginated threads write ``item_completed`` events with an
    ``EnteredReviewMode`` / ``ExitedReviewMode`` item.

    ``review`` is the review request, or the review output on exit, surfaced
    on the converted InfoEvent. ``thread_id`` is the reviewed thread, which
    only the paginated form records.
    """

    entered: bool = True
    review: dict[str, Any] | None = None
    thread_id: str | None = None


class TurnItemEvent(RolloutEvent):
    """An ``item_completed`` event for an item this code reads nothing from.

    ``thread_id`` is the thread the item belongs to. While a review runs,
    the reviewing thread's items are written to its parent's rollout too,
    which is how the parent's file names the review thread.
    """

    thread_id: str | None = None


# ── parsing ──────────────────────────────────────────────────────────────

_RESPONSE_ITEM_TYPES: dict[str, type[RolloutEvent]] = {
    "message": ResponseMessage,
    "reasoning": ResponseReasoning,
    "function_call": ResponseFunctionCall,
    "function_call_output": ResponseFunctionCallOutput,
    "local_shell_call": ResponseLocalShellCall,
    "custom_tool_call": ResponseCustomToolCall,
    "custom_tool_call_output": ResponseCustomToolCallOutput,
    "web_search_call": ResponseWebSearchCall,
    "agent_message": ResponseAgentMessage,
    "compaction": ResponseCompaction,
    "compaction_summary": ResponseCompaction,
    "context_compaction": ResponseCompaction,
}

_EVENT_MSG_TYPES: dict[str, type[RolloutEvent]] = {
    "token_count": TokenCountEvent,
    "turn_aborted": TurnAbortedEvent,
    # codex writes task_complete; turn_complete is the name it also reads
    "task_complete": TurnCompleteEvent,
    "turn_complete": TurnCompleteEvent,
    "thread_rolled_back": ThreadRolledBackEvent,
    "sub_agent_activity": SubAgentActivityEvent,
}


def _turn_item_event(payload: dict[str, Any]) -> RolloutEvent | None:
    """The event for an ``item_completed`` payload."""
    item = payload.get("item")
    if not isinstance(item, dict):
        return None
    item_type = item.get("type")
    if item_type == "SubAgentActivity":
        return SubAgentActivityEvent.model_validate(
            {**item, "event_id": item.get("id")}
        )
    if item_type in ("EnteredReviewMode", "ExitedReviewMode"):
        review = {k: v for k, v in item.items() if k not in ("type", "id")}
        thread_id = payload.get("thread_id")
        return ReviewModeEvent(
            entered=item_type == "EnteredReviewMode",
            review=review or None,
            thread_id=thread_id if isinstance(thread_id, str) else None,
        )
    return TurnItemEvent.model_validate(payload)


def parse_rollout_event(raw: dict[str, Any]) -> RolloutEvent | None:
    """Parse a single raw rollout line into a typed model.

    Returns None for unknown/unpersisted item types (deliberate — the format
    adds new types over time) and for lines that fail validation.
    """
    payload = raw.get("payload")
    if not isinstance(payload, dict):
        return None
    line_type = raw.get("type")
    payload_type = payload.get("type")

    try:
        event = _parse_payload(line_type, payload_type, payload)
    except ValidationError as ex:
        logger.warning(f"Failed to parse rollout {line_type} payload: {ex}")
        return None
    if event is None:
        return None

    # Envelope timestamp wins when present (a payload-level timestamp — e.g.
    # session_meta's — is already populated by model_validate as a fallback).
    envelope_ts = _envelope_timestamp(raw)
    if envelope_ts is not None:
        event.timestamp = envelope_ts
    ordinal = _int(raw.get("ordinal"))
    if ordinal is not None:
        event.ordinal = ordinal
    metadata = raw.get("metadata")
    if isinstance(event, ResponseItem) and isinstance(metadata, dict):
        if _is_delivery_record(event, metadata):
            return None
        event.compaction_output = bool(metadata.get("compaction_output"))
        event.history_sequence = _int(metadata.get("history_sequence"))
        event.sampled_through = _int(metadata.get("sampled_through_sequence"))
    return event


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_delivery_record(event: ResponseItem, metadata: dict[str, Any]) -> bool:
    """Whether a line is codex's record that a tool delivered a message.

    Codex writes it in an assistant message's form, for older clients. No
    model call made it and the model does not see it: the tool's call and
    output are in the rollout. The output carries the same mark.
    """
    return (
        isinstance(event, ResponseMessage)
        and event.role == "assistant"
        and bool(metadata.get("delivered_assistant_message"))
    )


def _parse_payload(
    line_type: Any, payload_type: Any, payload: dict[str, Any]
) -> RolloutEvent | None:
    """The typed model for one line's payload, or None for a type not read."""
    model_cls: type[RolloutEvent] | None = None
    if line_type == "session_meta":
        model_cls = SessionMetaEvent
    elif line_type == "compacted":
        model_cls = CompactedEvent
    elif line_type == "turn_context":
        model_cls = TurnContextEvent
    elif line_type == "token_usage_record":
        model_cls = TokenUsageRecord
    elif line_type == "inter_agent_communication":
        return _inter_agent_message(payload)
    elif line_type == "response_item" and isinstance(payload_type, str):
        model_cls = _RESPONSE_ITEM_TYPES.get(payload_type)
    elif line_type == "event_msg" and isinstance(payload_type, str):
        if payload_type in ("entered_review_mode", "exited_review_mode"):
            review = {k: v for k, v in payload.items() if k != "type"}
            return ReviewModeEvent(
                entered=payload_type == "entered_review_mode", review=review or None
            )
        if payload_type == "item_completed":
            return _turn_item_event(payload)
        model_cls = _EVENT_MSG_TYPES.get(payload_type)
    return model_cls.model_validate(payload) if model_cls is not None else None


def _inter_agent_message(payload: dict[str, Any]) -> ResponseAgentMessage:
    """The agent message of an ``inter_agent_communication`` line.

    Older codex wrote a message from another agent as a line of its own.
    Codex reads it back as the ``agent_message`` item built here
    (``InterAgentCommunication::to_model_input_item``).
    """
    encrypted_content = payload.get("encrypted_content")
    content: dict[str, Any] = (
        {"type": "encrypted_content", "encrypted_content": encrypted_content}
        if isinstance(encrypted_content, str)
        else {"type": "input_text", "text": payload.get("content")}
    )
    return ResponseAgentMessage.model_validate({**payload, "content": [content]})


def parse_session_meta(first_line: dict[str, Any]) -> SessionMetaEvent | None:
    """Parse a rollout file's first line as its ``session_meta``.

    Returns None when the line is not an enveloped ``session_meta``: the file
    is a pre-v0.33 rollout (no envelope) or not a rollout at all.
    """
    if first_line.get("type") != "session_meta":
        return None
    event = parse_rollout_event(first_line)
    return event if isinstance(event, SessionMetaEvent) else None


def history_prefix(
    parent_lines: Iterable[dict[str, Any]], end_ordinal_exclusive: int
) -> list[dict[str, Any]]:
    """The raw lines of a parent rollout that a ``history_base`` inherits.

    Args:
        parent_lines: The parent rollout's raw lines, in file order.
        end_ordinal_exclusive: The reference's ``end_ordinal_exclusive``.

    Returns:
        The parent's lines before that ordinal, without its ``session_meta``.
    """
    prefix: list[dict[str, Any]] = []
    for line in parent_lines:
        if line.get("type") == "session_meta":
            continue
        ordinal = line.get("ordinal")
        if isinstance(ordinal, int) and ordinal >= end_ordinal_exclusive:
            break
        prefix.append(line)
    return prefix


def first_model(events: Sequence[RolloutEvent]) -> str | None:
    """The model in effect at the start of a thread (its first turn_context).

    None for a thread that made no model call of its own, such as one that
    only hosts a review.
    """
    for event in events:
        if isinstance(event, TurnContextEvent) and event.model:
            return event.model
    return None


def _envelope_timestamp(raw: dict[str, Any]) -> str | None:
    ts = raw.get("timestamp")
    return ts if isinstance(ts, str) else None


def parse_rollout_events(raw_lines: list[dict[str, Any]]) -> list[RolloutEvent]:
    """Parse raw rollout lines to typed models, dropping unknown types."""
    events: list[RolloutEvent] = []
    for raw in raw_lines:
        event = parse_rollout_event(raw)
        if event is not None:
            events.append(event)
    return events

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
item and only cumulative ``token_count`` events.

The rollout format is a moving target (there is no format-version field), so
parsing is deliberately lenient: models use ``extra="ignore"``, unknown item
and event types are silently dropped, and validation failures skip the line
with a warning. Ground truth: ``codex-rs/protocol/src/protocol.rs`` and
``codex-rs/protocol/src/models.rs`` in openai/codex.
"""

from collections.abc import Iterable, Sequence
from logging import getLogger
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
    end_byte_offset: int | None = None


ThreadKind = Literal["primary", "review", "spawned", "internal"]
"""How a thread relates to other threads.

- ``primary``: started by the user or a client (cli, exec, mcp, ...)
- ``review``: a review-mode thread
- ``spawned``: a sub-agent started with ``spawn_agent``
- ``internal``: housekeeping (compaction, memory consolidation, ...)
"""


class SessionMetaEvent(RolloutEvent):
    """The ``session_meta`` line (first line of every rollout file).

    Fork-copied files may contain a second ``session_meta`` mid-file (the
    source thread's); readers treat the first as the file's identity.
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
    # Modern field is base_instructions ({"text": ...}); very old files used
    # a plain-string instructions field.
    base_instructions: dict[str, Any] | None = None
    instructions: str | None = None
    history_mode: str = "legacy"
    history_base: HistoryBase | None = None
    # A sub-agent's file starts with a copy of its parent's history. Its own
    # lines start at this ordinal.
    subagent_history_start_ordinal: int | None = None
    git: GitInfo | None = None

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
            return "spawned" if "thread_spawn" in subagent else "primary"
        return "review" if subagent == "review" else "internal"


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
    """

    id: str | None = None


class ResponseMessage(ResponseItem):
    """A ``message`` response item (user / assistant / developer)."""

    role: str = "user"
    content: list[dict[str, Any]] | str = Field(default_factory=list)
    phase: str | None = None  # assistant only: "commentary" | "final_answer"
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
    namespace: str | None = None
    arguments: str = ""  # JSON-encoded string
    call_id: str = ""


class ResponseFunctionCallOutput(ResponseItem):
    """A ``function_call_output`` response item.

    ``output`` is polymorphic on the wire: a plain string, an array of
    content items, or (in very old files) a JSON-encoded string of
    ``{"output": ..., "metadata": {"exit_code": ...}}``.
    """

    call_id: str = ""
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


class CompactedEvent(RolloutEvent):
    """A ``compacted`` item (local compaction checkpoint).

    ``message`` is the plaintext summary; ``replacement_history`` is the
    complete post-compaction in-context history (raw response items).
    """

    message: str = ""
    replacement_history: list[dict[str, Any]] | None = None


class TurnContextEvent(RolloutEvent):
    """A ``turn_context`` item — the model/cwd/policies in effect for a turn."""

    turn_id: str | None = None
    cwd: str | None = None
    approval_policy: str | dict[str, Any] | None = None
    sandbox_policy: str | dict[str, Any] | None = None
    model: str | None = None
    effort: str | None = None


class TokenUsageRecord(RolloutEvent):
    """A ``token_usage_record`` line: the usage of one completed model response.

    Codex writes it after the response's items, so it also marks where the
    response ends. ``usage`` has the same keys as a ``token_count`` event's
    ``last_token_usage``.
    """

    model: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


# ── persisted event_msg variants we consume ──────────────────────────────


class TokenCountEvent(RolloutEvent):
    """A ``token_count`` event — cumulative and last-turn usage."""

    info: dict[str, Any] | None = None
    rate_limits: dict[str, Any] | None = None


class TurnAbortedEvent(RolloutEvent):
    """A ``turn_aborted`` event (interrupt, replacement, budget, ...)."""

    turn_id: str | None = None
    reason: str | None = None


class TurnCompleteEvent(RolloutEvent):
    """A ``task_complete`` / ``turn_complete`` event — carries terminal turn errors."""

    turn_id: str | None = None
    last_agent_message: str | None = None
    error: str | dict[str, Any] | None = None


class ThreadSettingsEvent(RolloutEvent):
    """A ``thread_settings_applied`` event: the settings a thread runs with."""

    thread_settings: dict[str, Any] = Field(default_factory=dict)

    @property
    def model(self) -> str | None:
        model = self.thread_settings.get("model")
        return model if isinstance(model, str) and model else None


class ThreadRolledBackEvent(RolloutEvent):
    """A ``thread_rolled_back`` event — the user undid ``num_turns`` turns.

    Rollout files are append-only, so rolled-back lines remain in the file
    before this marker.
    """

    num_turns: int = 0


class SubAgentActivityEvent(RolloutEvent):
    """A sub-agent lifecycle event linking a spawn call to its child thread.

    Legacy threads write it as a ``sub_agent_activity`` event and paginated
    threads as an ``item_completed`` event with a ``SubAgentActivity`` item.

    The wire payload also carries ``kind`` ("started" | "interacted" |
    "interrupted" | "completed"); it is not declared because nothing consumes
    it — only "started" events reuse the spawn call's id, which is what the
    ``event_id`` correlation relies on.
    """

    event_id: str
    agent_thread_id: str
    agent_path: str | None = None


class ReviewModeEvent(RolloutEvent):
    """The start or end of a review.

    Legacy threads write ``entered_review_mode`` / ``exited_review_mode``
    events and paginated threads write ``item_completed`` events with an
    ``EnteredReviewMode`` / ``ExitedReviewMode`` item.

    ``review`` is the review request, or the review output on exit, surfaced
    on the converted InfoEvent.
    """

    entered: bool = True
    review: dict[str, Any] | None = None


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
    "thread_settings_applied": ThreadSettingsEvent,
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
        return ReviewModeEvent(
            entered=item_type == "EnteredReviewMode", review=review or None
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
    ordinal = raw.get("ordinal")
    if isinstance(ordinal, int) and not isinstance(ordinal, bool):
        event.ordinal = ordinal
    return event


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
    """The model in effect at the start of a thread.

    A thread that only hosts a review has no ``turn_context``, so its
    settings are read too.
    """
    for event in events:
        if isinstance(event, (TurnContextEvent, ThreadSettingsEvent)) and event.model:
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

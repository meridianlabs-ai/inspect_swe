"""Content/usage extraction helpers for Codex rollout conversion."""

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from logging import getLogger
from typing import Any

from inspect_ai.model import (
    Content,
    ContentImage,
    ContentReasoning,
    ContentText,
)
from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
)
from inspect_ai.model._model_output import ModelUsage

from .rollout_models import ResponseReasoning, message_content_kinds

logger = getLogger(__name__)


def parse_timestamp(timestamp_str: str | None) -> datetime | None:
    """Parse an RFC3339 timestamp string to a timezone-aware datetime."""
    if not timestamp_str:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (ValueError, AttributeError):
        return None


# ── pseudo-user message classification ───────────────────────────────────

# Special context blocks codex injects as role="user" response items. See
# the *_OPEN_TAG constants in codex-rs/protocol/src/protocol.rs and
# CONTEXTUAL_USER_FRAGMENT_MATCHERS in
# codex-rs/core/src/context/contextual_user_message.rs.
_CONTEXT_OPEN_TAGS = (
    "<user_instructions>",
    "<environment_context>",
    "<environments_instructions>",
    "<apps_instructions>",
    "<skills_instructions>",
    "<plugins_instructions>",
    "<recommended_plugins>",
    "<tools>",
    "<collaboration_mode>",
    "<multi_agent_mode>",
    "<realtime_conversation>",
    "<context_window>",
    "<context_window_guidance>",
    "<turn_context>",
    "<turn_aborted>",
    "<subagent_notification>",
    "<user_shell_command>",
    "<skill>",
    "<codex_internal_context",
    "<goal_context>",
    "<agent_message_board_notification>",
)

# When a review ends, codex writes its result into the reviewed thread as a
# role="user" message that starts with this tag.
_REVIEW_RESULT_OPEN_TAG = "<user_action>"

# Injected AGENTS.md blocks are bare markdown: a "# AGENTS.md instructions"
# heading followed by the file contents wrapped in <INSTRUCTIONS> markers.
# Codex's own classifiers (codex-rs/memories/write/src/phase1.rs) require both
# the heading and the closing marker, so we do too — a genuine user message
# could plausibly start with the heading alone.
_AGENTS_MD_PREFIX = "# AGENTS.md instructions"
_AGENTS_MD_CLOSE = "</INSTRUCTIONS>"

# Genuine user text bundled with context blocks is prefixed with this marker.
USER_MESSAGE_BEGIN = "## My request for Codex:"


def is_context_message(text: str) -> bool:
    """Whether a role=user message is an injected context block, not user speech.

    Messages that contain the ``USER_MESSAGE_BEGIN`` marker carry genuine
    user text after the context prefix, so they are user speech.
    """
    if USER_MESSAGE_BEGIN in text:
        return False
    stripped = text.lstrip()
    if stripped.startswith(_CONTEXT_OPEN_TAGS):
        return True
    return stripped.startswith(_AGENTS_MD_PREFIX) and _AGENTS_MD_CLOSE in stripped


def is_review_result(content: str | list[Content]) -> bool:
    """Whether a role=user message is the result codex records for a review."""
    return isinstance(content, str) and content.lstrip().startswith(
        _REVIEW_RESULT_OPEN_TAG
    )


def is_instruction_message(
    role: str | None, content: str | list[Content], kinds: Sequence[str] = ()
) -> bool:
    """Whether a non-assistant message item is instructions, not user speech.

    True for developer/system items and for what codex itself writes with
    role="user". These convert to system messages.

    Args:
        role: The item's role.
        content: The item's converted content.
        kinds: What codex says each content item is
            (``ResponseMessage.content_kinds``). Where the file says, that
            decides. Where it does not, the text's opening tag does.
    """
    if role in ("developer", "system"):
        return True
    if any(kind.startswith("user.") for kind in kinds):
        return False
    if kinds and not any(kind in ("", "unknown") for kind in kinds):
        return True
    return isinstance(content, str) and (
        is_context_message(content) or is_review_result(content)
    )


def starts_user_turn(
    role: str | None, content: str | list[Content], kinds: Sequence[str] = ()
) -> bool:
    """Whether a message item starts a user turn, as codex counts them for undo.

    Codex counts every role=user message that is not injected context. A
    review's result is one, though the user did not type it.
    """
    if role != "user":
        return False
    return is_review_result(content) or not is_instruction_message(role, content, kinds)


# ── content conversion ───────────────────────────────────────────────────


def content_items_to_content(
    content: list[Any] | str,
) -> str | list[Content]:
    """Convert Responses-API content items to inspect content.

    Text-only content collapses to a plain string (matching the Claude Code
    converter's behaviour); images preserve interleaving in a content list.
    Entries that are not objects are skipped.
    """
    if isinstance(content, str):
        return content

    blocks: list[Content] = []
    has_image = False
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type in ("input_text", "output_text"):
            text = item.get("text")
            if isinstance(text, str) and text:
                blocks.append(ContentText(text=text))
        elif item_type == "input_image":
            image_url = item.get("image_url")
            if isinstance(image_url, str) and image_url:
                blocks.append(ContentImage(image=image_url))
                has_image = True
            else:
                logger.warning("Skipping input_image with no image_url")
        # input_audio and unknown item types are dropped

    if not has_image:
        return "\n".join(
            block.text for block in blocks if isinstance(block, ContentText)
        )
    return blocks


def reasoning_to_content(item: ResponseReasoning) -> ContentReasoning | None:
    """Convert a reasoning item to ContentReasoning.

    Plaintext reasoning (``content``) is rare; usually only summaries plus an
    opaque ``encrypted_content`` are available, in which case the summary text
    is used and the block is marked redacted (the raw chain-of-thought is not
    recoverable). The encrypted payload itself is not preserved.
    """
    summary_text = "\n\n".join(
        text
        for block in item.summary
        if isinstance(text := block.get("text"), str) and text
    )
    plaintext = ""
    if item.content:
        plaintext = "\n\n".join(
            text
            for block in item.content
            if block.get("type") in ("reasoning_text", "text")
            and isinstance(text := block.get("text"), str)
            and text
        )

    if plaintext:
        return ContentReasoning(
            reasoning=plaintext, summary=summary_text or None, redacted=False
        )
    elif summary_text:
        return ContentReasoning(
            reasoning=summary_text,
            summary=summary_text,
            redacted=item.encrypted_content is not None,
        )
    elif item.encrypted_content is not None:
        return ContentReasoning(reasoning="", redacted=True)
    else:
        return None


# ── tool output conversion ───────────────────────────────────────────────


def output_to_result(
    output: Any,
) -> tuple[str | list[Content], int | None]:
    """Convert a function_call_output payload to a tool result.

    Handles the three wire forms: plain string, array of content items, and
    the legacy JSON-encoded ``{"output": ..., "metadata": {"exit_code": ...}}``
    string written by old codex versions. Returns (result, exit_code) where
    exit_code is only known for the legacy form.
    """
    if isinstance(output, str):
        # Legacy form: JSON-encoded object with output + metadata. Require the
        # exact legacy shape (string output, no extra keys) — a genuine tool
        # output can itself be JSON text (e.g. `cat config.json`) and must
        # pass through verbatim rather than being unwrapped.
        if output.startswith("{"):
            try:
                parsed = json.loads(output)
            except json.JSONDecodeError:
                parsed = None
            if (
                isinstance(parsed, dict)
                and isinstance(parsed.get("output"), str)
                and set(parsed.keys()) <= {"output", "metadata"}
                and isinstance(parsed.get("metadata"), (dict, type(None)))
            ):
                metadata = parsed.get("metadata")
                exit_code = (
                    metadata.get("exit_code") if isinstance(metadata, dict) else None
                )
                return parsed["output"], (
                    exit_code if isinstance(exit_code, int) else None
                )
        return output, None
    elif isinstance(output, list):
        return content_items_to_content(output), None
    elif isinstance(output, dict):
        # FunctionCallOutputBody-style {"content": ...} wrapper
        content = output.get("content")
        if isinstance(content, (str, list)):
            return output_to_result(content)
        return json.dumps(output), None
    elif output is None:
        return "", None
    else:
        return str(output), None


def parse_arguments(arguments: str) -> dict[str, Any]:
    """Parse a function_call arguments JSON string, tolerating bad JSON."""
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {"arguments": arguments}
    if isinstance(parsed, dict):
        return parsed
    return {"arguments": parsed}


# ── usage ────────────────────────────────────────────────────────────────


def usage_from_token_info(info: dict[str, Any]) -> ModelUsage | None:
    """Build ModelUsage from a token_count event's last_token_usage."""
    last = info.get("last_token_usage")
    return usage_from_tokens(last) if isinstance(last, dict) else None


def usage_from_tokens(tokens: dict[str, Any]) -> ModelUsage | None:
    """Build ModelUsage from one response's token counts.

    Codex reports input_tokens inclusive of cached tokens (Responses API
    semantics); inspect's ModelUsage.input_tokens excludes them.
    """

    def _tokens(key: str) -> int:
        value = tokens.get(key)
        return value if isinstance(value, int) else 0

    input_tokens = _tokens("input_tokens")
    cached = _tokens("cached_input_tokens")
    cache_write = _tokens("cache_write_input_tokens")
    output_tokens = _tokens("output_tokens")
    reasoning = _tokens("reasoning_output_tokens")
    total = _tokens("total_tokens") or (input_tokens + output_tokens)

    if total == 0 and input_tokens == 0 and output_tokens == 0:
        return None

    return ModelUsage(
        input_tokens=max(0, input_tokens - cached),
        output_tokens=output_tokens,
        total_tokens=total,
        input_tokens_cache_read=cached if cached else None,
        input_tokens_cache_write=cache_write if cache_write else None,
        reasoning_tokens=reasoning if reasoning else None,
    )


# ── replacement history conversion ───────────────────────────────────────


def history_to_messages(
    items: list[dict[str, Any]], id_prefix: str
) -> list[ChatMessage]:
    """Convert a compacted item's replacement_history to chat messages.

    Only message items are converted (function calls etc. may appear in
    replacement history but have no natural chat-message form without their
    outputs).

    Each message's id is ``id_prefix`` plus the item's position. Codex keeps
    some messages from before the compaction, under the ids they had there.
    A kept message is a second entry of the transcript's messages, after the
    compaction, so it can't share the id of the first.
    """
    messages: list[ChatMessage] = []
    for position, item in enumerate(items):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        role = item.get("role")
        raw_content = item.get("content")
        content: list[dict[str, Any]] | str
        if isinstance(raw_content, (list, str)):
            content = raw_content
        else:
            continue
        converted = content_items_to_content(content)
        if not converted:
            continue
        message_id = f"{id_prefix}-{position}"
        kinds = message_content_kinds(
            item.get("internal_chat_message_metadata_passthrough")
        )
        if role == "assistant":
            messages.append(ChatMessageAssistant(id=message_id, content=converted))
        elif is_instruction_message(role, converted, kinds):
            messages.append(ChatMessageSystem(id=message_id, content=converted))
        else:
            messages.append(ChatMessageUser(id=message_id, content=converted))
    return messages

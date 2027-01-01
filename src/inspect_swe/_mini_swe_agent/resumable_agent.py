"""Agent classes inspect_swe loads into mini-swe-agent v2.

Written to sandbox at /var/tmp/resumable_agent.py and loaded via
`mini --agent-class resumable_agent.<class>`:

- ResumableAgent: unattended runs, with multi-turn resume.
- CentaurAgent: the `mini` command in centaur mode.

Env vars:
    MSWEA_RESUME: "true" to resume from prior trajectory
    INSPECT_SWE_MINI_SYSTEM_PROMPT: Caller instructions for a new session.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from typing import Any

from minisweagent.agents import interactive
from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.exceptions import InterruptAgentFlow

# inspect_swe starts mini with only this file's directory on PYTHONPATH, so
# the task's own path can't shadow mini's dependencies, and passes the task's
# value here. Restore it for the commands the model runs, which inherit
# os.environ. The value is "=" plus the task's PYTHONPATH, or "" if the task
# had none. Must match TASK_PYTHONPATH_ENV in setup.py.
_TASK_PYTHONPATH_ENV = "INSPECT_SWE_TASK_PYTHONPATH"

# Must match SYSTEM_PROMPT_ENV in setup.py.
_SYSTEM_PROMPT_ENV = "INSPECT_SWE_MINI_SYSTEM_PROMPT"


def _restore_task_pythonpath(environ: MutableMapping[str, str]) -> None:
    if _TASK_PYTHONPATH_ENV not in environ:
        return
    task_pythonpath = environ.pop(_TASK_PYTHONPATH_ENV)
    if task_pythonpath.startswith("="):
        environ["PYTHONPATH"] = task_pythonpath[1:]
    else:
        environ.pop("PYTHONPATH", None)


_restore_task_pythonpath(os.environ)


# Trajectory format version used by mini-swe-agent v2.x
# https://mini-swe-agent.com/latest/usage/output_files/#trajectory-files-trajjson
_EXPECTED_FORMAT = "mini-swe-agent-1.1"


def _trajectory_to_messages(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate format and return messages from a v2 trajectory.

    Keeps all fields (role, content, tool_calls, tool_call_id, extra).
    Skips any entries that lack a role.
    """
    traj_format = data.get("trajectory_format", "unknown")
    if traj_format != _EXPECTED_FORMAT:
        raise RuntimeError(
            f"Trajectory format '{traj_format}' is not supported. "
            f"Expected '{_EXPECTED_FORMAT}'. The trajectory may have been "
            f"created by a different version of mini-swe-agent."
        )
    return [dict(entry) for entry in data.get("messages", []) if entry.get("role")]


def _fix_dangling_tool_calls(messages: list[dict[str, Any]]) -> None:
    """Remove tool calls from assistant message if they are unanswered tool_calls."""
    if not messages:
        return

    last = messages[-1]
    if last.get("role") != "assistant" or "tool_calls" not in last:
        return

    call_ids = {tc.get("id") for tc in last.get("tool_calls", []) if tc.get("id")}
    answered_ids = {
        msg["tool_call_id"]
        for msg in messages
        if msg.get("role") == "tool" and "tool_call_id" in msg
    }
    if call_ids - answered_ids:
        # Strip tool_calls but keep text content for message alternation
        del last["tool_calls"]
        # If there's no meaningful content left, replace with minimal text
        if not last.get("content"):
            last["content"] = "Task completed."


def _load_trajectory_data(path: str) -> dict[str, Any]:
    """Read and validate a trajectory JSON file.

    Returns the parsed trajectory dict on success, raises RuntimeError
    with a descriptive message on any failure.
    """
    try:
        with open(path) as f:
            data: dict[str, Any] = json.load(f)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Cannot resume: trajectory file not found at {path}. "
            f"The first run may not have completed successfully."
        ) from e
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Cannot resume: trajectory file at {path} contains "
            f"invalid JSON (line {e.lineno}, col {e.colno}). "
            f"The file may have been partially written."
        ) from e

    if not isinstance(data, dict):
        raise RuntimeError(
            f"Cannot resume: trajectory file at {path} contains "
            f"{type(data).__name__} instead of expected JSON object."
        )
    return data


class ResumableAgent(DefaultAgent):
    def run(self, task: str = "", **kwargs: Any) -> dict[str, Any]:
        system_prompt = os.environ.pop(_SYSTEM_PROMPT_ENV, "")
        if os.environ.get("MSWEA_RESUME", "false") != "true":
            if system_prompt:
                # Pass caller text as template data so its delimiters stay literal.
                self.config.system_template = (
                    self.config.system_template.rstrip("\r\n")
                    + "\n\n{{ inspect_swe_system_prompt }}"
                )
                kwargs["inspect_swe_system_prompt"] = system_prompt
            return super().run(task=task, **kwargs)

        data = _load_trajectory_data(str(self.config.output_path))
        self.messages = _trajectory_to_messages(data)

        # Restore cost/call (v2 query() checks self.model.cost, not self.cost)
        info = data.get("info", {})
        stats = info.get("model_stats", {})
        self.cost = stats.get("instance_cost", 0.0)
        self.n_calls = stats.get("api_calls", 0)
        self.model.cost = self.cost  # type: ignore[attr-defined]
        self.model.n_calls = self.n_calls  # type: ignore[attr-defined]

        # Strip exit messages so the agent can continue
        while self.messages and self.messages[-1].get("role") == "exit":
            self.messages.pop()
        _fix_dangling_tool_calls(self.messages)

        # Each resumed task needs its own submission.
        resume_task = (
            f"{task}\n\nWhen you are done, submit by running: "
            "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
        )
        self.add_messages(self.model.format_message(role="user", content=resume_task))

        # Below loop identical to original
        # https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/agents/default.py#L85
        while True:
            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                try:
                    self.save(self.config.output_path)
                except Exception:
                    pass
            if self.messages[-1].get("role") == "exit":
                break

        return self.messages[-1].get("extra", {}) if self.messages else {}


# The bridge encodes reasoning as a <think> block (see inspect_ai's
# reasoning_to_think_tag) and provider state as a base64 content-internal
# marker, which it writes with two pairs of angle brackets. inspect_ai's
# decoder also accepts one pair, so this does too.
_THINK_TAG = re.compile(r"<think([^>]*)>|</think>")
_SUMMARY = re.compile(r"<summary>(.*)</summary>\n?", re.DOTALL)
_LEADING_SUMMARY = re.compile(r"\s*<summary>(.*?)</summary>\n?", re.DOTALL)
# A redacted block is exactly: tag, optional summary, base64 blob, closing tag.
# Matching that shape keeps a summary that quotes a lone <think> or </think>
# from exposing the blob.
_REDACTED_THINK = re.compile(
    r'<think[^>]*redacted="true"[^>]*>\n'
    r"(?:<summary>(.*?)</summary>\n)?"
    r"[A-Za-z0-9+/=_-]*\n</think>",
    re.DOTALL,
)
_CONTENT_INTERNAL = re.compile(
    r"<?<content-internal>([A-Za-z0-9+/=]*)</content-internal>>?"
)


def _readable_think(attributes: str, inner: str) -> str:
    if 'redacted="true"' in attributes:
        # The rest of a redacted block is the encrypted reasoning.
        summary = _SUMMARY.search(inner)
        return summary.group(1).strip() if summary else ""
    # reasoning_to_think_tag puts the summary first; the reasoning after it
    # may mention the tag itself. Show the reasoning, or the summary if the
    # block has nothing else.
    leading = _LEADING_SUMMARY.match(inner)
    body = inner[leading.end() :] if leading else inner
    if body.strip() or not leading:
        return body.strip()
    return leading.group(1).strip()


def _replace_think_blocks(text: str) -> tuple[str, int]:
    # Summary text is not escaped and can quote <think> tags, so match the
    # outer block by nesting depth, as inspect_ai's own parser does.
    parts: list[str] = []
    count = depth = cursor = block_start = inner_start = 0
    attributes = ""
    for match in _THINK_TAG.finditer(text):
        if match.group(0).startswith("<think"):
            if depth == 0:
                block_start, inner_start = match.start(), match.end()
                attributes = match.group(1)
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0:
                parts.append(text[cursor:block_start])
                parts.append(
                    _readable_think(attributes, text[inner_start : match.start()])
                )
                cursor = match.end()
                count += 1
    # Text after the last closed block, including any unclosed one, as is.
    parts.append(text[cursor:])
    return "".join(parts), count


# inspect_ai's decode_internal treats deeper JSON as literal text.
_MAX_INTERNAL_DEPTH = 100


def _nested_deeper_than(value: Any, limit: int) -> bool:
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict | list):
            if depth > limit:
                return True
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return False


def _hide_marker(match: re.Match[str]) -> str:
    # Hide only what inspect_ai would decode as state: base64 JSON within its
    # depth limit. Anything else is literal text.
    try:
        decoded = json.loads(base64.b64decode(match.group(1), validate=True))
    except (ValueError, RecursionError):
        return match.group(0)
    if _nested_deeper_than(decoded, _MAX_INTERNAL_DEPTH):
        return match.group(0)
    return ""


def _clean_outside_redacted(text: str) -> tuple[str, bool]:
    shown, think_count = _replace_think_blocks(text)
    without_markers = _CONTENT_INTERNAL.sub(_hide_marker, shown)
    return without_markers, think_count > 0 or without_markers != shown


def readable_content(text: str) -> str:
    """Assistant text for a human to read, without the bridge's encoded state."""
    # Summaries pulled out of redacted blocks are shown as written; only the
    # text between those blocks is parsed further.
    parts: list[str] = []
    changed = False
    cursor = 0
    for match in _REDACTED_THINK.finditer(text):
        segment, _ = _clean_outside_redacted(text[cursor : match.start()])
        parts += [segment, (match.group(1) or "").strip()]
        changed = True
        cursor = match.end()
    segment, tail_changed = _clean_outside_redacted(text[cursor:])
    parts.append(segment)
    if not changed and not tail_changed:
        return text
    return "".join(parts).strip()


def _readable_message(message: dict[str, Any]) -> dict[str, Any]:
    # Only assistant prose carries the bridge's encoding. Commands and tool
    # output print exactly, since the human approves what they see. A
    # text-based model class puts its commands in the content itself, so
    # those messages print unchanged.
    content = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, str):
        return message
    if message.get("extra", {}).get("actions") and not message.get("tool_calls"):
        return message
    return {**message, "content": readable_content(content)}


@contextmanager
def _readable_display() -> Iterator[None]:
    # InteractiveAgent.add_messages prints get_content_string(msg), looked up
    # in its module at call time; swap it only while printing.
    namespace = vars(interactive)
    if "get_content_string" not in namespace:
        # A mini release that prints differently: show its output unchanged.
        yield
        return
    original = namespace["get_content_string"]
    namespace["get_content_string"] = lambda msg: original(_readable_message(msg))
    try:
        yield
    finally:
        namespace["get_content_string"] = original


class CentaurAgent(InteractiveAgent):
    """InteractiveAgent that prints readable text and stores messages unchanged.

    Stored messages keep the encoded reasoning, which the bridge needs to send
    the reasoning back to the model on the next call.
    """

    def add_messages(self, *messages: dict[str, Any]) -> list[dict[str, Any]]:
        with _readable_display():
            return super().add_messages(*messages)

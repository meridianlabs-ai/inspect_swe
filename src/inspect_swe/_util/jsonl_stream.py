"""Async generator for consuming a subprocess's JSONL output stream.

`jsonl_event_stream` wraps the raw `ExecRemoteProcess` event stream
(which mixes `ExecStdout` / `ExecStderr` / `ExecCompleted`) and yields a
tagged sequence with stdout already parsed into JSONL dicts. The caller
gets a single `async for` loop and doesn't have to manage line-buffering
or JSON parsing inline.

Yields exactly one `ExitEvent` before terminating; trailing partial
stdout lines are flushed before that. A stream that ends without one (the
process was killed, so there is no exit status) raises `RuntimeError`.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, AsyncIterator

from inspect_ai.util import (
    ExecCompleted,
    ExecRemoteProcess,
    ExecResult,
    ExecStderr,
    ExecStdout,
    SandboxEnvironmentLimits,
)
from inspect_ai.util._subprocess import CircularByteBuffer


@dataclass
class JsonlEvent:
    """A single parsed JSONL line from stdout."""

    raw: dict[str, Any]
    line: str


@dataclass
class JsonlParseError:
    """A stdout line that could not be parsed as JSON."""

    line: str


@dataclass
class StderrEvent:
    """A chunk of stderr output."""

    data: str


@dataclass
class ExitEvent:
    """Process exit; always the final event yielded."""

    code: int


JsonlStreamEvent = JsonlEvent | JsonlParseError | StderrEvent | ExitEvent


async def jsonl_event_stream(
    proc: ExecRemoteProcess,
) -> AsyncIterator[JsonlStreamEvent]:
    """Yield parsed JSONL events, stderr, and the subprocess exit event.

    Owns line-buffering across `ExecStdout` chunks and JSON parsing.
    Malformed lines surface as `JsonlParseError`; the caller decides how to
    handle them (typically: append to a debug log). Trailing partial lines
    are flushed when `ExecCompleted` arrives, before the final `ExitEvent`.

    Raises:
        RuntimeError: If the stream ends without an `ExecCompleted`, i.e. the
            process was killed and has no exit status to report.
    """
    buffer = ""
    exited = False
    async for event in proc:
        if isinstance(event, ExecStdout):
            buffer += event.data
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    yield JsonlEvent(raw=json.loads(line), line=line)
                except json.JSONDecodeError:
                    yield JsonlParseError(line=line)
        elif isinstance(event, ExecStderr):
            yield StderrEvent(data=event.data)
        elif isinstance(event, ExecCompleted):
            tail = buffer.strip()
            if tail:
                try:
                    yield JsonlEvent(raw=json.loads(tail), line=tail)
                except json.JSONDecodeError:
                    yield JsonlParseError(line=tail)
                buffer = ""
            yield ExitEvent(code=event.exit_code)
            exited = True

    if not exited:
        raise RuntimeError(
            "Process ended without reporting an exit status "
            "(the process was killed before it completed)."
        )


async def collect_jsonl_output(
    proc: ExecRemoteProcess, on_event: Callable[[dict[str, Any]], None]
) -> ExecResult[str]:
    """Collect bounded diagnostics and deliver JSON objects as they arrive."""
    output_limit = SandboxEnvironmentLimits.MAX_EXEC_OUTPUT_SIZE
    stdout = CircularByteBuffer(output_limit)
    stderr = CircularByteBuffer(output_limit)
    exit_code = 0
    try:
        async for event in jsonl_event_stream(proc):
            if isinstance(event, (JsonlEvent, JsonlParseError)):
                stdout.write((event.line + "\n").encode())
                if isinstance(event, JsonlEvent) and isinstance(event.raw, dict):
                    on_event(event.raw)
            elif isinstance(event, StderrEvent):
                stderr.write(event.data.encode())
            elif isinstance(event, ExitEvent):
                exit_code = event.code
    except TimeoutError:
        # A poll timeout can escape the iterator while the CLI is still running.
        await proc.kill()
        raise
    return ExecResult(
        success=exit_code == 0,
        returncode=exit_code,
        stdout=stdout.getvalue().decode(errors="replace"),
        stderr=stderr.getvalue().decode(errors="replace"),
    )

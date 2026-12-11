import json
from typing import Any, Literal

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool

from tests.conftest import (
    run_example,
    skip_if_no_anthropic,
    skip_if_no_docker,
    skip_if_no_google,
    skip_if_no_openai,
)


@skip_if_no_anthropic
@skip_if_no_docker
def test_claude_code_mcp() -> None:
    check_mcp(
        "claude_code", "anthropic/claude-sonnet-5-5", "mcp__memory__create_entities"
    )


@skip_if_no_openai
@skip_if_no_docker
def test_codex_cli_mcp() -> None:
    check_mcp("codex_cli", "openai/gpt-5.2", "create_entities")


@skip_if_no_google
@skip_if_no_docker
def test_gemini_cli_mcp() -> None:
    check_mcp("gemini_cli", "google/gemini-3.1-pro-preview", None)


@skip_if_no_anthropic
@skip_if_no_docker
def test_opencode_mcp() -> None:
    check_mcp(
        "opencode",
        "anthropic/claude-sonnet-5-5",
        "memory_create_entities",
        code_mode_call="tools.memory.create_entities",
    )


@skip_if_no_anthropic
@skip_if_no_docker
def test_deepseek_harness_mcp() -> None:
    check_mcp(
        "deepseek_harness",
        "anthropic/claude-sonnet-5-5",
        "mcp__memory__create_entities",
    )


def check_mcp(
    agent: Literal[
        "claude_code", "codex_cli", "deepseek_harness", "gemini_cli", "opencode"
    ],
    model: str,
    expected_tool: str | None,
    code_mode_call: str | None = None,
) -> None:
    """Check the model called `expected_tool` and the MCP server answered.

    An agent with a Code Mode (OpenCode 2.x) may instead call the tool as
    `code_mode_call` from the code it passes to its `execute` tool.
    """
    log = run_example("mcp", agent, model)[0]
    assert log.samples
    messages = log.samples[0].messages
    assistant_messages = [m for m in messages if isinstance(m, ChatMessageAssistant)]
    tool_calls = [tc for m in assistant_messages for tc in (m.tool_calls or [])]
    tool_names = {tc.function for tc in tool_calls}

    # Gemini doesn't reliably use MCP tools, so callers may pass None to skip
    if expected_tool is None:
        return

    code_mode_ids = {
        tc.id
        for tc in tool_calls
        if code_mode_call is not None
        and tc.function == "execute"
        and code_mode_call in str(tc.arguments.get("code", ""))
    }

    # the model must have requested the MCP tool
    assert expected_tool in tool_names or code_mode_ids, (
        f"Expected '{expected_tool}' in tool calls, got: {sorted(tool_names)}"
    )

    # ...and the tool must have actually executed and returned a result. The
    # MCP server (not inspect_swe) produces the result, so we can't assert an
    # exact value; we confirm a ChatMessageTool came back for the tool with
    # non-empty content. Note: the `error` field is not populated for these
    # bridged CLI agents, so it can't be used to detect failure here.
    # The code passed to `execute` may only search the tool catalog, and
    # `execute` reports a failed call as text, so its result must be the
    # server's success result.
    tool_results = [
        m
        for m in messages
        if isinstance(m, ChatMessageTool)
        and (m.function == expected_tool or m.tool_call_id in code_mode_ids)
    ]
    assert tool_results, (
        f"No tool result message found for '{expected_tool}' "
        "(tool was requested but never executed?)"
    )
    assert any(
        m.text.strip()
        and (m.tool_call_id not in code_mode_ids or _created_entities(m.text))
        for m in tool_results
    ), f"Tool '{expected_tool}' returned no result: {[m.text for m in tool_results]}"


def _created_entities(text: str) -> bool:
    """Whether `text` is a `create_entities` success result with an entity.

    Code that logs the result instead of returning it gets a `Logs:` prefix.
    """
    try:
        result: Any = json.loads(text.removeprefix("Logs:\n"))
    except json.JSONDecodeError:
        return False
    return isinstance(result, dict) and bool(result.get("entities"))

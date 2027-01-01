"""Bridged calls made through Grok Build's `CallMcpTool`, against the real bridge."""

from typing import Any

import pytest
from inspect_ai.agent import AgentState, SandboxAgentBridge
from inspect_ai.tool import Tool, ToolCall, ToolInfo, tool
from inspect_swe._grok_build.dispatch import recognise_mcp_dispatcher

DISPATCHER = ToolInfo(name="CallMcpTool", description="Call an MCP tool.")


@tool
def lookup() -> Tool:
    async def execute(key: str) -> str:
        """Look up a value.

        Args:
            key: Key to look up.
        """
        return key

    return execute


def _bridge() -> SandboxAgentBridge:
    bridge = SandboxAgentBridge(
        state=AgentState(messages=[]),
        filter=None,
        retry_refusals=None,
        compaction=None,
        port=3001,
        model=None,
        bridged_tools={"tools": {"lookup": lookup()}},
    )
    recognise_mcp_dispatcher(bridge)
    return bridge


def _call(function: str = "CallMcpTool", **arguments: Any) -> ToolCall:
    call = {"server": "tools", "toolName": "lookup", "arguments": {"key": "a"}}
    return ToolCall(id="call_1", function=function, arguments=call | arguments)


def _granted(
    bridge: SandboxAgentBridge, arguments: dict[str, Any], server: str = "tools"
) -> bool:
    grant = bridge.consume_tool_execution_grant(server, "lookup", arguments)
    return grant is not None


def test_without_recognition_the_bridge_denies_the_call() -> None:
    """If this fails, inspect_ai knows the dispatcher and the module can go."""
    bridge = SandboxAgentBridge(
        state=AgentState(messages=[]),
        filter=None,
        retry_refusals=None,
        compaction=None,
        port=3001,
        model=None,
        bridged_tools={"tools": {"lookup": lookup()}},
    )
    bridge.register_tool_execution_grants([_call()], [DISPATCHER])
    assert not _granted(bridge, {"key": "a"})


def test_a_proposed_call_is_granted_once() -> None:
    bridge = _bridge()
    bridge.register_tool_execution_grants([_call()], [DISPATCHER])
    assert _granted(bridge, {"key": "a"})
    assert not _granted(bridge, {"key": "a"})


def test_only_the_exact_proposed_call_is_granted() -> None:
    bridge = _bridge()
    bridge.register_tool_execution_grants([_call()], [DISPATCHER])
    assert not _granted(bridge, {"key": "b"})
    assert not _granted(bridge, {"key": "a", "extra": 1})
    assert not _granted(bridge, {"key": "a"}, server="other")
    assert _granted(bridge, {"key": "a"})


@pytest.mark.parametrize(
    "call",
    [
        _call(server="other"),
        _call(toolName="other"),
        _call(server=None),
        _call(arguments="not an object"),
        _call(arguments='[{"key": "a"}]'),
        _call(arguments='"{}"'),
        _call(arguments='{"key": "a"'),
        _call(arguments="[" * 200_000),
        _call(arguments=None),
        _call(function="Shell"),
    ],
)
def test_other_calls_grant_nothing(call: ToolCall) -> None:
    bridge = _bridge()
    bridge.register_tool_execution_grants([call], [DISPATCHER])
    assert not _granted(bridge, {"key": "a"})
    assert not _granted(bridge, {})


@pytest.mark.parametrize(
    ("arguments", "parsed"),
    [
        ("", {}),
        ("{}", {}),
        ('{"key": "a"}', {"key": "a"}),
        (' {"key": {"b": [1, null]}}\n', {"key": {"b": [1, None]}}),
    ],
)
def test_string_arguments_are_read_as_the_cli_reads_them(
    arguments: str, parsed: dict[str, Any]
) -> None:
    bridge = _bridge()
    call = _call(arguments=arguments)
    [reviewed] = bridge.reviewed_calls(call, [DISPATCHER]).calls
    assert (reviewed.function, reviewed.arguments) == ("lookup", parsed)

    bridge.register_tool_execution_grants([call], [DISPATCHER])
    grant = bridge.consume_tool_execution_grant("tools", "lookup", parsed)
    assert grant is not None
    # the log keeps the call as the model made it
    assert grant.proposal.call == _call(arguments=arguments)


def test_omitted_arguments_are_an_empty_object() -> None:
    bridge = _bridge()
    call = _call()
    del call.arguments["arguments"]
    bridge.register_tool_execution_grants([call], [DISPATCHER])
    assert _granted(bridge, {})


def test_strings_that_are_not_json_grant_nothing() -> None:
    """Python's parser would take this one, but the CLI's does not."""
    bridge = _bridge()
    call = _call(arguments='{"key": NaN}')
    assert bridge.reviewed_calls(call, [DISPATCHER]).targets == [None]


def test_an_undeclared_dispatcher_grants_nothing() -> None:
    bridge = _bridge()
    shell = ToolInfo(name="Shell", description="Run a command.")
    bridge.register_tool_execution_grants([_call()], [shell])
    assert not _granted(bridge, {"key": "a"})


def test_review_and_grant_agree_on_an_undeclared_dispatcher() -> None:
    """The request declares only the name the bridge itself recognises."""
    bridge = _bridge()
    tools = [ToolInfo(name="call_mcp_tool", description="Call an MCP tool.")]
    assert bridge.reviewed_calls(_call(), tools).targets == [None]
    bridge.register_tool_execution_grants([_call()], tools)
    assert not _granted(bridge, {"key": "a"})

    # which is granted when it is the one called, as without this module
    native = _antigravity_call("call_1")
    assert bridge.reviewed_calls(native, tools).targets != [None]
    bridge.register_tool_execution_grants([native], tools)
    assert _granted(bridge, {"key": "a"})


def test_the_bridges_own_dispatcher_name_grants_nothing() -> None:
    """The CLI never declared it, though restating the tools does."""
    bridge = _bridge()
    arguments = {"ServerName": "tools", "ToolName": "lookup", "Arguments": {"key": "a"}}
    call = ToolCall(id="call_1", function="call_mcp_tool", arguments=arguments)
    bridge.register_tool_execution_grants([call], [DISPATCHER])
    assert not _granted(bridge, {"key": "a"})


def _antigravity_call(call_id: str) -> ToolCall:
    arguments = {"ServerName": "tools", "ToolName": "lookup", "Arguments": {"key": "a"}}
    return ToolCall(id=call_id, function="call_mcp_tool", arguments=arguments)


def test_an_undeclared_call_does_not_shift_the_next_calls_pairing() -> None:
    """The bridge pairs each call with its ids by position in the response."""
    bridge = _bridge()
    bridge._proposing_reply_id = "reply"
    bridge._proposing_model_ids = ["model_0", "model_1"]
    bridge._proposing_execution_ids = ["execution_0", "execution_1"]
    bridge.register_tool_execution_grants(
        [_antigravity_call("call_0"), _call()], [DISPATCHER]
    )
    grant = bridge.consume_tool_execution_grant("tools", "lookup", {"key": "a"})
    assert grant is not None
    assert grant.proposal.call.id == "call_1"
    assert grant.proposal.proposal_id == "model_1"
    assert grant.proposal.execution_id == "execution_1"
    assert grant.proposal.reply is not None
    assert grant.proposal.reply.position == 1
    # and the undeclared call was granted nothing
    assert not _granted(bridge, {"key": "a"})


def test_the_grant_records_the_call_the_model_made() -> None:
    """It is what the host tool's event reports as the proposing function."""
    bridge = _bridge()
    call = _call()
    bridge.register_tool_execution_grants([call], [DISPATCHER])
    grant = bridge.consume_tool_execution_grant("tools", "lookup", {"key": "a"})
    assert grant is not None
    assert grant.proposal.call == call == _call()


def test_approval_reviews_an_undeclared_dispatcher_call_as_sent() -> None:
    """It gets no grant, so it must not be reviewed as if it ran the host tool."""
    shell = ToolInfo(name="Shell", description="Run a command.")
    reviewed = _bridge().reviewed_calls(_call(), [shell])
    assert reviewed.calls == [_call()]
    assert reviewed.targets == [None]


def test_approval_reviews_the_named_tool() -> None:
    reviewed = _bridge().reviewed_calls(_call(), [DISPATCHER])
    [call] = reviewed.calls
    assert (call.id, call.function, call.arguments) == (
        "call_1",
        "lookup",
        {"key": "a"},
    )
    # an approver's edit goes back to the CLI in the shape the CLI expects
    assert reviewed.dispatch({"key": "b"}) == _call(arguments={"key": "b"}).arguments


def test_approval_reviews_other_calls_unchanged() -> None:
    """An MCP server in the sandbox isn't a host tool, so its call stays as sent."""
    bridge = _bridge()
    for call in [_call(server="other"), _call(function="Shell")]:
        reviewed = bridge.reviewed_calls(call, [DISPATCHER])
        assert reviewed.calls == [call]
        assert reviewed.dispatch({"x": 1}) == {"x": 1}

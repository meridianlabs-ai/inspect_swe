"""Let the bridge recognise the bridged tool behind Grok Build's MCP dispatcher.

Grok Build offers the model one function for every MCP tool,
`CallMcpTool(server, toolName, arguments)`. The bridge runs a host tool only when
the model proposed that exact call, and it reviews the call under the host tool's
own name. inspect_ai recognises one dispatcher, Antigravity's
`call_mcp_tool(ServerName, ToolName, Arguments)`, so without this module every
bridged call from Grok Build would be denied. `BridgedToolsSpec` can turn that check
off (`require_proposal=False`), but then a policy that names a host tool never sees its
calls, and the model can call host tools from its shell without review.

`recognise_mcp_dispatcher` restates a `CallMcpTool` call in the recognised form
for the bridge's two checks, approval review and grant registration. Both go
through the same restatement, so they can't disagree about what a call runs, and
only when the CLI declared `CallMcpTool` in the request. The grant still binds the
server, the tool and the arguments the model proposed, and still names
`CallMcpTool` as the proposing function in the log. The calls handed to the CLI are
unchanged.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from inspect_ai.agent import SandboxAgentBridge
from inspect_ai.tool import Tool, ToolCall, ToolInfo

GROK_MCP_DISPATCHER = "CallMcpTool"
_BRIDGE_DISPATCHER = "call_mcp_tool"
# a function no request declares, so a call to it denotes nothing
_UNDECLARED = ""


def recognise_mcp_dispatcher(bridge: SandboxAgentBridge) -> None:
    """Make `bridge` review and grant `CallMcpTool` calls as the tools they name."""
    review = bridge.reviewed_calls
    register = bridge.register_tool_execution_grants

    # returns what `review` does, a type inspect_ai doesn't export
    def reviewed_calls(call: ToolCall, tools: Sequence[ToolInfo | Tool]) -> Any:
        if not _declares(tools, GROK_MCP_DISPATCHER):
            return review(call, tools)
        restated = _restate_call(call)
        if restated is call or bridge.dispatched_call(restated) is None:
            return review(call, tools)

        def dispatch(modified: dict[str, Any]) -> dict[str, Any]:
            return {**call.arguments, "arguments": modified}

        return review(restated, _restate_tools(tools))._replace(dispatch=dispatch)

    def register_tool_execution_grants(
        calls: Sequence[ToolCall],
        tools: Sequence[ToolInfo | Tool],
        *,
        span_id: str | None = None,
    ) -> None:
        if not _declares(tools, GROK_MCP_DISPATCHER):
            register(calls, tools, span_id=span_id)
            return

        # Restating declares the bridge's own name for the dispatcher, so a call to
        # that name must be made to denote nothing unless the CLI declared it too.
        # It keeps its place: the bridge pairs calls with their ids by position.
        native = _declares(tools, _BRIDGE_DISPATCHER)
        restated = [
            replace(call, function=_UNDECLARED)
            if call.function == _BRIDGE_DISPATCHER and not native
            else _restate_call(call)
            for call in calls
        ]
        register(restated, _restate_tools(tools), span_id=span_id)

        # The grants are bound, and keep these calls to say in the host tool's event
        # what was proposed, so give them back the name and arguments the model used.
        for new, call in zip(restated, calls, strict=True):
            new.function, new.arguments = call.function, call.arguments

    # sandbox_agent_bridge() constructs the bridge, so the two hooks are replaced
    # on the instance rather than in a subclass
    bridge.reviewed_calls = reviewed_calls  # type: ignore[method-assign]
    bridge.register_tool_execution_grants = register_tool_execution_grants  # type: ignore[method-assign]


def _declares(tools: Sequence[ToolInfo | Tool], name: str) -> bool:
    return any(isinstance(tool, ToolInfo) and tool.name == name for tool in tools)


def _restate_call(call: ToolCall) -> ToolCall:
    if call.function != GROK_MCP_DISPATCHER:
        return call
    return replace(
        call,
        function=_BRIDGE_DISPATCHER,
        arguments={
            "ServerName": call.arguments.get("server"),
            "ToolName": call.arguments.get("toolName"),
            # the CLI sends an empty object when the model leaves this out, but
            # refuses an explicit null
            "Arguments": _parse_arguments(call.arguments.get("arguments", {})),
        },
    )


def _parse_arguments(arguments: Any) -> Any:
    """`arguments` as the CLI reads them (checked with 2.0.31).

    It takes an empty string as no arguments, and parses a string that holds a JSON
    object. Anything else is returned unchanged, and is granted nothing.
    """
    if arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            return arguments
        if isinstance(parsed, dict):
            return parsed
    return arguments


def _reject_constant(name: str) -> None:
    """Python reads `NaN` and `Infinity`, which are not JSON."""
    raise ValueError(f"{name} is not JSON")


def _restate_tools(tools: Sequence[ToolInfo | Tool]) -> list[ToolInfo | Tool]:
    """`tools` with the dispatcher declared under the recognised name."""
    return [
        tool.model_copy(update={"name": _BRIDGE_DISPATCHER})
        if isinstance(tool, ToolInfo) and tool.name == GROK_MCP_DISPATCHER
        else tool
        for tool in tools
    ]

"""MCP servers that carry a credential are connected from the Inspect host.

A coding agent's own tools can read whatever the agent can: its config files,
its environment, its command line (through `/proc`). A credential written to
any of them is one the model can print. So an HTTP server whose configuration
carries one (`headers`, or a user, password or query string in its URL) is
not handed to the agent at all: Inspect connects to it from the host, and its
tools are served to the agent through the model bridge like `bridged_tools`,
under the same server and tool names. Nothing of its configuration enters the
sandbox. This keeps the credential boundary in AGENTS.md.

The cost is reachability: such a server has to be reachable from the host
rather than from the sandbox, and the host needs the `mcp` package.
"""

import contextlib
import functools
import re
from collections.abc import AsyncIterator, Sequence
from fnmatch import fnmatch
from typing import Any, NamedTuple
from urllib.parse import SplitResult, parse_qsl, unquote, urlsplit

from inspect_ai.agent import BridgedToolsSpec
from inspect_ai.tool import (
    MCPServer,
    MCPServerConfig,
    MCPServerConfigHTTP,
    Tool,
    ToolDef,
    ToolError,
    mcp_server_http,
    mcp_server_sse,
)


class HostMCPServer(NamedTuple):
    """An MCP server connected from the Inspect host."""

    config: MCPServerConfigHTTP
    client: MCPServer


def is_host_side(server: MCPServerConfig) -> bool:
    """Whether a server's configuration carries a credential, so stays on the host."""
    return isinstance(server, MCPServerConfigHTTP) and (
        bool(server.headers) or _url_has_credentials(server.url)
    )


def split_mcp_servers(
    mcp_servers: Sequence[MCPServerConfig] | None,
) -> tuple[list[MCPServerConfig], list[HostMCPServer]]:
    """Split servers into those wired into the sandbox and those kept on the host.

    Raises:
        PrerequisiteError: A server is kept on the host and the `mcp` package
            is not installed.
    """
    sandbox_side: list[MCPServerConfig] = []
    host_side: list[HostMCPServer] = []
    for server in mcp_servers or []:
        if isinstance(server, MCPServerConfigHTTP) and is_host_side(server):
            host_side.append(host_mcp_server(server))
        else:
            sandbox_side.append(server)
    return sandbox_side, host_side


def host_mcp_server(config: MCPServerConfigHTTP) -> HostMCPServer:
    """A client for a server that is connected from the host.

    Raises:
        PrerequisiteError: The `mcp` package is not installed.
    """
    create = mcp_server_http if config.type == "http" else mcp_server_sse
    return HostMCPServer(
        config, create(name=config.name, url=config.url, headers=config.headers)
    )


@contextlib.asynccontextmanager
async def host_mcp_tools(
    servers: Sequence[HostMCPServer], agent: str, require_tools: bool = True
) -> AsyncIterator[list[BridgedToolsSpec]]:
    """Connect to host-side servers and offer their tools to the model bridge.

    Each server becomes a bridged MCP server of the same name, so the agent
    sees its tools under the names it would have had (`mcp__<server>__<tool>`),
    with the server's `tools` allowlist applied. One connection per server is
    held for the block. A server left with no tools raises when
    `require_tools`; otherwise it is left out, as an agent shows a server
    that offers it none.

    An error a tool call raises that names one of the server's credentials
    reaches the agent as a `ToolError` with the credentials taken out.
    """
    async with contextlib.AsyncExitStack() as stack:
        specs: list[BridgedToolsSpec] = []
        for server in servers:
            name = server.config.name
            try:
                await stack.enter_async_context(server.client)
                tools = _allowed(await server.client.tools(), server.config)
            except Exception as ex:
                # not chained: the error's own text (an HTTP error names the
                # URL it requested) would carry the credentials into the log
                raise RuntimeError(
                    f"MCP server {name!r} may carry credentials "
                    f"({_host_side_reason(server.config)}), so {agent} "
                    "connects to it from the Inspect host (its configuration "
                    "never enters the sandbox). That failed: "
                    f"{_redacted_error(ex, server.config)}"
                ) from None
            if not tools:
                if not require_tools:
                    continue
                raise RuntimeError(
                    f"MCP server {name!r} (connected from the Inspect host) "
                    "offers no tools"
                    + ("." if server.config.tools == "all" else " its allowlist keeps.")
                )
            specs.append(
                BridgedToolsSpec(
                    name=name,
                    tools=[_redacting(tool, server.config) for tool in tools],
                )
            )
        yield specs


def _allowed(tools: list[Tool], config: MCPServerConfigHTTP) -> list[Tool]:
    if config.tools == "all":
        return tools
    return [
        tool
        for tool in tools
        if any(fnmatch(ToolDef(tool).name, pattern) for pattern in config.tools)
    ]


def _redacting(tool: Tool, config: MCPServerConfigHTTP) -> Tool:
    """The tool, with any error naming the server's credentials redacted.

    The bridge hands a tool's error text to the agent (and so the model). A
    transport error can name the URL it requested, query token included.
    """
    tool_def = ToolDef(tool)
    execute = tool_def.tool

    @functools.wraps(execute)
    async def redacting_execute(*args: Any, **kwargs: Any) -> Any:
        try:
            return await execute(*args, **kwargs)
        except Exception as ex:
            # a group's own message, and each error inside it
            for error in _with_leaves(ex):
                text = str(error)
                redacted = _redact(text, config)
                if redacted != text:
                    raise ToolError(f"{type(error).__name__}: {redacted}") from None
            raise

    return ToolDef(
        redacting_execute,
        name=tool_def.name,
        description=tool_def.description,
        parameters=tool_def.parameters,
        parallel=tool_def.parallel,
        viewer=tool_def.viewer,
        model_input=tool_def.model_input,
        max_output=tool_def.max_output,
        options=tool_def.options,
    ).as_tool()


def _with_leaves(error: BaseException) -> list[BaseException]:
    """An error and, for an exception group, every error inside it."""
    if isinstance(error, BaseExceptionGroup):
        return [error, *(e for inner in error.exceptions for e in _with_leaves(inner))]
    return [error]


def _host_side_reason(config: MCPServerConfigHTTP) -> str:
    try:
        parts = urlsplit(config.url)
    except ValueError:
        parts = None
    reasons = [
        reason
        for reason, present in (
            ("headers", bool(config.headers)),
            (
                "a user or password in its URL",
                bool(parts and (parts.username or parts.password)),
            ),
            ("a query string in its URL", bool(parts and parts.query)),
            ("a URL that can't be parsed", _odd_url(config.url, parts)),
        )
        if present
    ]
    return " and ".join(reasons)


def _redacted_error(error: BaseException, config: MCPServerConfigHTTP) -> str:
    """An error's type and text, with the server's credentials taken out.

    An exception group (the MCP client's task groups raise them) is described
    by its first leaf, which says what actually went wrong.
    """
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    text = _redact(str(error), config)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _redact(text: str, config: MCPServerConfigHTTP) -> str:
    """Text with the server's credentials taken out."""
    for secret in sorted(_secrets(config), key=len, reverse=True):
        text = text.replace(secret, "***")
    # the same, however the client re-encoded the URL
    text = re.sub(r"(://)[^/\s'\"@]+@", r"\1***@", text)
    text = re.sub(r"(://[^\s'\"?]*\?)[^\s'\"#]+", r"\1***", text)
    return text


def _secrets(config: MCPServerConfigHTTP) -> set[str]:
    """Every form a server's credentials could take in an error's text.

    Whole header values and each word of them (`Bearer <token>` quoted as
    the token alone, a cookie's value), the URL's user, password, query and
    each query value, decoded as well as encoded (a URL that can't be parsed
    whole), each also as Python would escape it (a trailing newline quoted as a
    backslash and `n` in an HTTP client's complaint about a header value).
    """
    pieces: list[str] = []
    for value in (config.headers or {}).values():
        # `Bearer <token>`, `session="<id>"; theme=dark`, `a, b`
        words = re.split(r"[\s;,=]+", value)
        pieces += [value, value.strip(), *words, *(w.strip("\"'") for w in words)]
    try:
        parts = urlsplit(config.url)
    except ValueError:
        parts = None
    if parts is not None:
        pieces += [parts.username or "", parts.password or "", parts.query]
        for name_value in parts.query.split("&"):
            pieces += name_value.split("=", 1)[1:]
        pieces += [value for _, value in parse_qsl(parts.query)]
        # as the URL gave them and decoded (`%5F` and `_`)
        pieces += [unquote(piece) for piece in list(pieces)]
    if _odd_url(config.url, parts):
        pieces.append(config.url)
    secrets: set[str] = set()
    for piece in pieces:
        # left out on purpose: replacing a value this short would garble the
        # text around it
        if len(piece) >= 4 and piece.lower() not in _AUTH_SCHEMES:
            secrets |= {
                piece,
                piece.encode("unicode_escape").decode("ascii"),
                # as repr() quotes it in an error message (`\'` or `\"`)
                repr(piece)[1:-1],
                piece.replace("'", "\\'"),
                piece.replace('"', '\\"'),
            }
    return secrets


# words in an Authorization value that aren't the credential
_AUTH_SCHEMES = frozenset({"basic", "bearer", "digest", "token"})


def _url_has_credentials(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        parts = None
    # can't tell what it holds, so it isn't handed to the agent
    if _odd_url(url, parts):
        return True
    assert parts is not None
    return bool(parts.username or parts.password or parts.query)


def _odd_url(url: str, parts: SplitResult | None) -> bool:
    """A URL that doesn't parse, or that another parser could read differently.

    `https:////user:pass@host/mcp` parses here with an empty host and the
    user and password in its path, but a WHATWG parser (Node's `URL`, so the
    agent's) reads the user and password. A backslash, which WHATWG reads as
    `/`, can move where the host ends.
    """
    return parts is None or not parts.netloc or "\\" in url

"""Which MCP servers Grok Build connects from the host, and what their errors show."""

from collections.abc import Callable
from typing import Any

import pytest
from inspect_ai.tool import (
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Tool,
    ToolDef,
    ToolError,
    tool,
)
from inspect_swe import grok_build
from inspect_swe._grok_build.host_mcp import (
    HostMCPServer,
    host_mcp_tools,
    is_host_side,
    stdio_credentials,
)

SECRET = "s3cret-value-0123456789"


def _http(url: str, headers: dict[str, str] | None = None) -> MCPServerConfigHTTP:
    return MCPServerConfigHTTP(type="http", name="vault", url=url, headers=headers)


@pytest.mark.parametrize(
    ("url", "headers", "host_side"),
    [
        ("http://mcp:8080/mcp", None, False),
        ("https://x/v1/mcp", None, False),
        ("https://x/mcp", {"X-Tenant": "acme"}, True),
        ("https://x/mcp", {}, True),
        ("https://user:pass@x/mcp", None, True),
        ("https://token@x/mcp", None, True),
        ("https://x/mcp?project=acme", None, True),
        ("https://x/mcp#token=t", None, True),
        # malformed, so there is no telling what is in it
        ("http://user:pass@[bad/mcp", None, True),
        ("http://user:pass", None, True),
    ],
)
def test_host_side(url: str, headers: dict[str, str] | None, host_side: bool) -> None:
    assert is_host_side(_http(url, headers)) is host_side


@pytest.mark.parametrize("url", [f"http://u:{SECRET}@[bad/mcp", f"http://u:{SECRET}"])
def test_a_malformed_url_is_refused_without_showing_it(url: str) -> None:
    with pytest.raises(ValueError, match="'vault' has an invalid URL") as ex:
        grok_build(mcp_servers=[_http(url)])
    assert SECRET not in str(ex.value)


@tool
def lookup() -> Tool:
    async def execute(key: str) -> str:
        """Look up a value.

        Args:
            key: Key to look up.
        """
        return key

    return execute


class _Client:
    """An MCP client that fails at one stage."""

    def __init__(self, stage: str, error: Exception) -> None:
        self.stage = stage
        self.error = error

    def fail(self, stage: str) -> None:
        if stage == self.stage:
            raise self.error

    async def __aenter__(self) -> "_Client":
        self.fail("connect")
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.fail("disconnect")

    async def tools(self) -> list[Tool]:
        async def execute(key: str) -> str:
            self.fail("call")
            return key

        definition = ToolDef(lookup())
        definition.tool = execute
        return [definition.as_tool()]


async def _use(
    config: MCPServerConfigHTTP, stage: str, error: Exception, body: Any = None
) -> Any:
    client: Any = _Client(stage, error)
    async with host_mcp_tools([HostMCPServer(config, client)], "grok_build") as [spec]:
        if body is not None:
            raise body
        [served] = spec.tools
        definition = ToolDef(served)
        assert definition.name == "lookup"
        assert list(definition.parameters.properties) == ["key"]
        return await served(key="a")


CONFIGS = [
    _http("https://x/mcp", {"Authorization": f"Bearer {SECRET}"}),
    _http(f"https://u:{SECRET}@x/mcp"),
    _http(f"https://x/mcp?api_key={SECRET}"),
    _http(f"https://x/mcp#token={SECRET}"),
    _http(f"https://x/s/{SECRET}/mcp", {}),
]


def _grouped(message: str) -> Exception:
    return ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError(message)])


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("stage", ["connect", "call", "disconnect"])
@pytest.mark.parametrize("make", [RuntimeError, ToolError, _grouped])
async def test_errors_do_not_show_credentials(
    config: MCPServerConfigHTTP, stage: str, make: Callable[[str], Exception]
) -> None:
    error = make(f"HTTP 401 for {config.url} ({SECRET})")
    with pytest.raises(Exception, match="HTTP 401 for") as ex:
        await _use(config, stage, error)
    assert SECRET not in str(ex.value)
    assert ex.value.__suppress_context__
    # the model still sees what it would have seen
    assert isinstance(ex.value, ToolError) == (stage == "call" and make is ToolError)


async def test_other_errors_are_raised_as_they_are() -> None:
    error = TimeoutError("too slow")
    with pytest.raises(TimeoutError) as ex:
        await _use(CONFIGS[0], "call", error)
    assert ex.value is error
    assert await _use(CONFIGS[0], "never", error) == "a"


async def test_a_failed_disconnect_does_not_replace_the_agents_error() -> None:
    body = KeyError("from the agent")
    with pytest.raises(KeyError) as ex:
        await _use(CONFIGS[0], "disconnect", RuntimeError("gone"), body)
    assert ex.value is body


def _stdio(
    *args: str, command: str = "srv", env: dict[str, str] | None = None
) -> MCPServerConfigStdio:
    return MCPServerConfigStdio(name="srv", command=command, args=list(args), env=env)


@pytest.mark.parametrize(
    ("server", "named"),
    [
        (_stdio(env={"GITHUB_TOKEN": "x"}), "env GITHUB_TOKEN"),
        (_stdio(env={"FOO": "ghp_0123456789abcdefghijABCD"}), "env FOO"),
        (_stdio("--api-key", "x"), "argument --api-key"),
        (_stdio("--token=x"), "argument --token"),
        (_stdio("API_KEY=x"), "argument API_KEY=..."),
        (
            _stdio("-c", "cd /srv && export API_TOKEN=x; server", command="sh"),
            "an argument that looks like a credential",
        ),
        (_stdio(command="API_TOKEN=x server"), "the command"),
    ],
)
def test_stdio_credentials_are_named(server: MCPServerConfigStdio, named: str) -> None:
    assert stdio_credentials(server) == [named]


def test_ordinary_stdio_settings_are_let_through() -> None:
    server = _stdio(
        "--no-auth",
        "--token-limit",
        "5",
        "--auth=false",
        "--max-tokens=4096",
        "https://docs.example.com/search?q=mcp",
        "export MODE=fast; server",
        "json.loads(text, token=parse)",
        env={
            "AUTH_DISABLED": "1",
            "SSH_AUTH_SOCK": "/run/ssh",
            "TOKEN_FILE": "/run/token",
            "API_KEY": "",
            "PWD": "/work",
        },
    )
    assert stdio_credentials(server) == []

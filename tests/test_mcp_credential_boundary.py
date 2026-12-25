"""MCP server credentials stay out of every path the agent can read.

The credential boundary in AGENTS.md: MCP auth headers "must stay outside
every model- and tool-readable path". An HTTP server whose configuration
carries a credential (`headers`, or a user, password or query string in its
URL) is connected from the Inspect host, and its tools reach the agent
through the bridge (see `_util/host_mcp.py`).

Each agent's `execute()` runs against a faked sandbox and bridge up to the
point where it launches the CLI, so the tests see everything it writes into
the sandbox, every command it runs there and the launch itself.
"""

import importlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from inspect_ai.agent import AgentState, BridgedToolsSpec
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import ChatMessageUser
from inspect_ai.tool import (
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Tool,
    ToolDef,
    ToolError,
    tool,
)

SECRET = "SYNTHETIC_SECRET_42"

AGENTS = {
    "claude_code": "inspect_swe._claude_code.claude_code",
    "gemini_cli": "inspect_swe._gemini_cli.gemini_cli",
    "kimi_code": "inspect_swe._kimi_code.kimi_code",
    "opencode": "inspect_swe._opencode.opencode",
}

CREDENTIALED_SERVERS = {
    "headers": MCPServerConfigHTTP(
        name="vault",
        type="http",
        url="https://mcp.example.com/mcp",
        headers={"Authorization": f"Bearer {SECRET}"},
    ),
    "url-user-and-password": MCPServerConfigHTTP(
        name="vault",
        type="http",
        url=f"https://svc:{SECRET}@mcp.example.com/mcp",
    ),
    "url-query-token": MCPServerConfigHTTP(
        name="vault",
        type="http",
        url=f"https://mcp.example.com/mcp?token={SECRET}",
    ),
}


class Launched(Exception):
    """Raised by the fake `exec_remote()` in place of launching the CLI."""

    def __init__(self, cmd: list[str], options: Any) -> None:
        self.cmd = cmd
        self.options = options


@dataclass(eq=False)  # hashable: bridge ports are kept per sandbox
class FakeSandbox:
    """Records what the agent writes and runs; stops at the CLI launch."""

    written: dict[str, str] = field(default_factory=dict)
    execs: list[list[str]] = field(default_factory=list)

    async def exec(self, cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        self.execs.append(cmd)
        stdout = "/root\n" if "HOME" in " ".join(cmd) else ""
        return SimpleNamespace(success=True, returncode=0, stdout=stdout, stderr="")

    async def write_file(self, path: str, contents: str | bytes) -> None:
        self.written[path] = (
            contents if isinstance(contents, str) else contents.decode()
        )

    async def read_file(self, path: str, text: bool = True) -> str:
        raise FileNotFoundError(path)

    async def exec_remote(self, cmd: list[str], options: Any, **_: Any) -> Any:
        raise Launched(cmd, options)


class FakeHostClient:
    """Stands in for inspect_ai's host-side MCP client (the `mcp` package)."""

    def __init__(self, tools: list[Tool]) -> None:
        self.created_with: dict[str, Any] = {}
        self.entered = False
        self._tools = tools

    async def __aenter__(self) -> "FakeHostClient":
        self.entered = True
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def tools(self) -> list[Tool]:
        return self._tools


@tool
def lookup() -> Tool:
    async def execute(key: str) -> str:
        """Look up a value.

        Args:
            key: The key.
        """
        return key

    return execute


@tool
def other() -> Tool:
    async def execute() -> str:
        """Do something else."""
        return "other"

    return execute


@tool
def grouped() -> Tool:
    async def execute() -> str:
        """Fail inside a task group, as the MCP client does."""
        raise ExceptionGroup(
            "unhandled errors in a TaskGroup",
            [ToolError(f"upstream said: invalid token {SECRET}")],
        )

    return execute


@tool
def group_message() -> Tool:
    async def execute() -> str:
        """Fail with a group whose own message names the credential."""
        raise ExceptionGroup(
            f"upstream rejected {SECRET}", [ToolError("request failed")]
        )

    return execute


CLEAN_ERROR = ExceptionGroup("nothing secret", [ValueError("plain failure")])


@tool
def clean() -> Tool:
    async def execute() -> str:
        """Fail with an error that names no credential."""
        raise CLEAN_ERROR

    return execute


@tool
def flaky() -> Tool:
    async def execute() -> str:
        """Fail the way an HTTP client does."""
        raise ConnectionError(
            f"Server disconnected requesting https://mcp.example.com/mcp?token={SECRET}"
            f" with Authorization: Bearer {SECRET}"
        )

    return execute


@dataclass
class Run:
    sbox: FakeSandbox
    bridges: list[dict[str, Any]]
    host_clients: list[FakeHostClient]
    launched: Launched | None = None
    waited_for: list[str] = field(default_factory=list)
    attempt: str = "first"
    host_tools: list[Tool] = field(default_factory=list)

    def everything_the_agent_can_read(self) -> str:
        """Files written, commands run and the launch: argv and environment."""
        assert self.launched is not None
        parts = [*self.sbox.written.values(), *map(json.dumps, self.sbox.execs)]
        parts.append(json.dumps(self.launched.cmd))
        parts.append(json.dumps(getattr(self.launched.options, "env", None) or {}))
        return "\n".join(parts)

    @property
    def bridged_names(self) -> list[str]:
        return [spec.name for spec in self.bridges[-1].get("bridged_tools") or []]


def _patch(monkeypatch: pytest.MonkeyPatch, agent: str) -> Run:
    module = importlib.import_module(AGENTS[agent])
    host_mcp = importlib.import_module("inspect_swe._util.host_mcp")
    sandbox_module = importlib.import_module("inspect_swe._util.sandbox")
    run = Run(sbox=FakeSandbox(), bridges=[], host_clients=[])

    @asynccontextmanager
    async def fake_bridge(state: AgentState, **kwargs: Any) -> AsyncIterator[Any]:
        run.bridges.append(kwargs)
        specs: list[BridgedToolsSpec] = kwargs.get("bridged_tools") or []
        yield SimpleNamespace(
            state=state,
            port=kwargs["port"],
            mcp_server_configs=[
                MCPServerConfigHTTP(
                    name=spec.name,
                    type="http",
                    url=f"http://localhost:{kwargs['port']}/mcp/{spec.name}",
                )
                for spec in specs
            ],
        )

    @asynccontextmanager
    async def fake_checkpointer() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            attempt=run.attempt, track=lambda name, getter, default: default
        )

    def host_factory(**kwargs: Any) -> FakeHostClient:
        client = FakeHostClient(run.host_tools or [lookup(), other()])
        client.created_with = kwargs
        run.host_clients.append(client)
        return client

    async def fake_wait(configs: Any, *_: Any, **__: Any) -> None:
        run.waited_for.extend(config.name for config in configs)

    async def fake_cwd(*_: Any) -> str:
        return "/root"

    async def fake_install(*_: Any, **__: Any) -> str:
        return "/opt/agent/bin"

    async def fake_node_setup(*_: Any, **__: Any) -> tuple[str, Any]:
        return ("/opt/agent/bin", [] if agent == "opencode" else "/opt/node")

    store: dict[str, Any] = {}
    monkeypatch.setattr(host_mcp, "mcp_server_http", host_factory)
    monkeypatch.setattr(host_mcp, "mcp_server_sse", host_factory)
    monkeypatch.setattr(module, "sandbox_env", lambda *_: run.sbox)
    monkeypatch.setattr(module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(module, "resolve_agent_cwd", fake_cwd)
    monkeypatch.setattr(module, "wait_for_mcp_endpoints", fake_wait)
    monkeypatch.setattr(
        sandbox_module,
        "store",
        lambda: SimpleNamespace(
            get=lambda k, d=None: store.get(k, d), set=store.__setitem__
        ),
    )
    if agent == "claude_code":
        monkeypatch.setattr(module, "checkpointer", fake_checkpointer)
    if agent in ("claude_code", "kimi_code"):
        monkeypatch.setattr(module, "ensure_agent_binary_installed", fake_install)
    if agent == "gemini_cli":
        monkeypatch.setattr(module, "ensure_gemini_cli_setup", fake_node_setup)
    if agent == "opencode":
        monkeypatch.setattr(module, "ensure_opencode_setup", fake_node_setup)
    return run


def _launch(
    monkeypatch: pytest.MonkeyPatch,
    agent_name: str,
    configure: Any = None,
    **kwargs: Any,
) -> Run:
    init_transcript(Transcript())
    run = _patch(monkeypatch, agent_name)
    if configure is not None:
        configure(run)
    module = importlib.import_module(AGENTS[agent_name])
    agent_kwargs: dict[str, Any] = {"model": "mockllm/model", **kwargs}
    if agent_name == "kimi_code":
        agent_kwargs["max_context_size"] = 100_000
    agent = getattr(module, agent_name)(**agent_kwargs)
    with pytest.raises(Launched) as launched:
        anyio.run(agent, AgentState(messages=[ChatMessageUser(content="go")]))
    run.launched = launched.value
    return run


@pytest.mark.parametrize("form", sorted(CREDENTIALED_SERVERS))
@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_mcp_server_credentials_never_reach_the_sandbox(
    monkeypatch: pytest.MonkeyPatch, agent: str, form: str
) -> None:
    run = _launch(monkeypatch, agent, mcp_servers=[CREDENTIALED_SERVERS[form]])

    assert SECRET not in run.everything_the_agent_can_read()
    # the host connected to it with the configuration as given...
    [client] = run.host_clients
    assert client.created_with["url"] == CREDENTIALED_SERVERS[form].url
    assert client.created_with["headers"] == CREDENTIALED_SERVERS[form].headers
    # ...and the agent gets its tools through the bridge, under the same name
    assert run.bridged_names == ["vault"]
    assert "localhost" in run.everything_the_agent_can_read()


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_host_side_server_keeps_its_tools_allowlist(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    server = CREDENTIALED_SERVERS["headers"].model_copy(update={"tools": ["look*"]})
    run = _launch(monkeypatch, agent, mcp_servers=[server])
    [spec] = run.bridges[-1]["bridged_tools"]
    assert [ToolDef(t).name for t in spec.tools] == ["lookup"]


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_host_side_server_with_no_tools_selected_still_launches(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    """As before, when the CLI connected to it and found no tools to offer."""
    server = CREDENTIALED_SERVERS["headers"].model_copy(update={"tools": []})
    run = _launch(monkeypatch, agent, mcp_servers=[server])
    assert run.bridged_names == []
    assert SECRET not in run.everything_the_agent_can_read()


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_server_without_credentials_is_wired_into_the_sandbox_as_before(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    servers = [
        MCPServerConfigHTTP(name="docs", type="http", url="https://docs.example/mcp"),
        # `@` in a path is an ordinary path character to every parser
        MCPServerConfigHTTP(
            name="team", type="http", url="http://localhost:3201/mcp/@team"
        ),
        MCPServerConfigStdio(name="memory", command="npx", args=["server-memory"]),
    ]
    run = _launch(monkeypatch, agent, mcp_servers=servers)

    readable = run.everything_the_agent_can_read()
    assert "https://docs.example/mcp" in readable
    assert "http://localhost:3201/mcp/@team" in readable
    assert "server-memory" in readable
    assert run.host_clients == []
    assert run.bridged_names == []


def test_claude_code_allowlists_host_side_tools_as_the_callers_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`allowlist_mcp_tools`, not `allowlist_bridged_tools`, governs them."""
    run = _launch(
        monkeypatch,
        "claude_code",
        mcp_servers=[CREDENTIALED_SERVERS["headers"]],
        allowlist_mcp_tools=False,
    )
    argv = run.launched.cmd if run.launched else []
    assert "mcp__vault__" not in json.dumps(argv)


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_launch_waits_for_the_host_side_servers_bridge_endpoint(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    """The agent reaches a host-side server through the bridge, so it is gated."""
    run = _launch(monkeypatch, agent, mcp_servers=[CREDENTIALED_SERVERS["headers"]])
    assert "vault" in run.waited_for


def test_opencode_offers_host_side_tools_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-side tools stay out of OpenCode 2.x Code Mode, like other bridged ones.

    Behind Code Mode's `execute` tool the bridge would deny every call, since
    the model never proposed it.
    """
    run = _launch(
        monkeypatch, "opencode", mcp_servers=[CREDENTIALED_SERVERS["headers"]]
    )
    [config] = [v for k, v in run.sbox.written.items() if k.endswith("opencode.json")]
    assert json.loads(config)["mcp"]["vault"]["codemode"] is False


@pytest.mark.parametrize(
    "url",
    [
        f"https://svc:{SECRET}@[::1/mcp",
        # an empty host here, but the agent's own URL parser reads the
        # user and password
        f"https:////svc:{SECRET}@mcp.example.com/mcp",
        f"https:\\\\svc:{SECRET}@mcp.example.com/mcp",
    ],
    ids=["unparsable", "empty-authority", "backslashes"],
)
@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_url_that_parsers_may_read_differently_stays_on_the_host(
    monkeypatch: pytest.MonkeyPatch, agent: str, url: str
) -> None:
    """Can't tell what it holds, so it isn't handed to the agent."""
    server = MCPServerConfigHTTP(name="vault", type="http", url=url)
    run = _launch(monkeypatch, agent, mcp_servers=[server])
    assert SECRET not in run.everything_the_agent_can_read()
    assert run.bridged_names == ["vault"]


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_tool_call_error_naming_a_credential_is_redacted(
    monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    """The bridge hands a tool's error text to the agent, and so the model."""

    def configure(run: Run) -> None:
        run.host_tools = [flaky(), grouped(), group_message(), clean()]

    server = CREDENTIALED_SERVERS["url-query-token"].model_copy(
        update={"headers": {"Authorization": f"Bearer {SECRET}"}}
    )
    run = _launch(monkeypatch, agent, configure, mcp_servers=[server])
    [spec] = run.bridges[-1]["bridged_tools"]
    bridged_flaky, bridged_grouped, bridged_group_message, bridged_clean = spec.tools
    with pytest.raises(ToolError) as error:
        anyio.run(bridged_flaky)
    assert SECRET not in str(error.value)
    assert "ConnectionError: Server disconnected" in str(error.value)
    # a group's own text names none of its errors
    with pytest.raises(ToolError) as error:
        anyio.run(bridged_grouped)
    assert SECRET not in str(error.value)
    assert "upstream said: invalid token ***" in str(error.value)
    # nor does the group's own message get through
    with pytest.raises(ToolError) as error:
        anyio.run(bridged_group_message)
    assert SECRET not in str(error.value)
    # an error that names no credential is passed on as it was
    with pytest.raises(ExceptionGroup) as raised:
        anyio.run(bridged_clean)
    assert raised.value is CLEAN_ERROR


def test_claude_code_scoring_only_resume_connects_to_no_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed run is scored without the server being reachable."""
    init_transcript(Transcript())
    run = _patch(monkeypatch, "claude_code")
    run.attempt = "resume_for_scoring"
    module = importlib.import_module(AGENTS["claude_code"])
    agent = module.claude_code(
        model="mockllm/model", mcp_servers=[CREDENTIALED_SERVERS["headers"]]
    )
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content="go")]))
    assert [client.entered for client in run.host_clients] == [False]
    assert run.sbox.execs == []


def test_claude_code_allowlists_host_side_tools_with_allowlist_mcp_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In auto mode, bridged tools can be left to the classifier, the caller's not."""
    run = _launch(
        monkeypatch,
        "claude_code",
        mcp_servers=[CREDENTIALED_SERVERS["headers"]],
        bridged_tools=[BridgedToolsSpec(name="extra", tools=[other()])],
        permission_mode="auto",
        allowlist_bridged_tools=False,
    )
    assert run.launched is not None
    allowed = run.launched.cmd[run.launched.cmd.index("--allowed-tools") + 1]
    assert "mcp__vault__*" in allowed.split(",")
    assert "mcp__extra__" not in allowed


@pytest.mark.parametrize(
    ("headers", "url", "text", "secret"),
    [
        (
            {"Cookie": "session=SESSIONVALUE99; theme=dark"},
            "https://m.example/mcp",
            "expired session SESSIONVALUE99",
            "SESSIONVALUE99",
        ),
        (
            {},
            "https://svc:SYNTHETIC%5FSECRET%5F42@m.example/mcp",
            "bad password SYNTHETIC_SECRET_42",
            SECRET,
        ),
        (
            {"X-Api-Key": f"{SECRET}\n"},
            "https://m.example/mcp",
            f"invalid header value '{SECRET}\\n'",
            SECRET,
        ),
        (
            {"Cookie": f'session="{SECRET}"'},
            "https://m.example/mcp",
            f"expired session {SECRET}",
            SECRET,
        ),
        (
            {"Cookie": "session=a1B'c2D'e3F'g4H'i5J'k6L"},
            "https://m.example/mcp",
            "expired cookie a1B'c2D'e3F'g4H'i5J'k6L",
            "a1B'c2D'e3F'g4H'i5J'k6L",
        ),
        (
            {"Cookie": "session=\"a1B'c2D'e3F'g4H'i5J'k6L\""},
            "https://m.example/mcp",
            "expired cookie a1B'c2D'e3F'g4H'i5J'k6L",
            "a1B'c2D'e3F'g4H'i5J'k6L",
        ),
        # repr() escapes the apostrophe when the value also has double quotes;
        # checked on a part both the raw and the escaped form contain
        (
            {"Cookie": 'session="SYNTHETIC\'SECRET_42"'},
            "https://m.example/mcp",
            "upstream rejected Cookie " + repr('session="SYNTHETIC\'SECRET_42"'),
            "SECRET_42",
        ),
    ],
    ids=[
        "cookie-value",
        "decoded-url-password",
        "escaped-header-value",
        "quoted-cookie-value",
        "cookie-value-with-apostrophes",
        "quoted-cookie-value-with-apostrophes",
        "repr-quoted-cookie-value",
    ],
)
def test_redaction_covers_the_forms_a_credential_takes(
    headers: dict[str, str], url: str, text: str, secret: str
) -> None:
    host_mcp = importlib.import_module("inspect_swe._util.host_mcp")
    config = MCPServerConfigHTTP(name="vault", type="http", url=url, headers=headers)
    assert secret not in host_mcp._redact(text, config)

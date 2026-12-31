"""Which MCP servers Grok Build connects from the host, and what their errors show."""

import traceback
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
from inspect_ai.tool._tool import ToolParsingError
from inspect_ai.util import LimitExceededError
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
    raised = await _raised(config, stage, error)
    # an error from a call keeps its type, so the model still sees what it would
    # have seen; the others are described by a RuntimeError
    assert type(raised) is (type(error) if stage == "call" else RuntimeError)
    assert stage == "call" or raised.__suppress_context__
    shown = _shown(raised)
    assert "HTTP 401 for" in shown
    assert SECRET not in shown


async def _raised(
    config: MCPServerConfigHTTP, stage: str, error: Exception
) -> Exception:
    with pytest.raises(Exception) as ex:
        await _use(config, stage, error)
    return ex.value


def _shown(error: BaseException) -> str:
    """All the text in an error, its causes, its context and its members."""
    texts = ["".join(traceback.format_exception(error))]
    seen: set[int] = set()
    pending: list[BaseException | None] = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        texts += [str(current), repr(current), str(vars(current))]
        pending.append(current.__cause__)
        if not current.__suppress_context__:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending += current.exceptions
    return "\n".join(texts)


@pytest.mark.parametrize("make", [RuntimeError, ToolError, _grouped])
@pytest.mark.parametrize(
    ("config", "message", "secrets"),
    [
        (
            _http("http://x/s/tok_9a8b/mcp", {}),
            "401 for url 'http://x/s/tok_9a8b/mcp' (tok_9a8b)",
            ["tok_9a8b"],
        ),
        # too short to look for by itself, and after a redirect to another host
        (_http("http://x/s/k9/mcp", {}), "401 for http://x/s/k9/mcp", ["k9"]),
        (_http("http://x/s/k9/mcp", {}), "401 for https://www.x/s/k9.", ["k9"]),
        (_http("http://x?t=k9"), "401 for https://www.x/?t=k9", ["k9"]),
        (_http("http://x?t=ab"), "401 for https://www.x/s/ab", ["/ab"]),
        (
            _http("http://x/mcp?token=my secret/key!"),
            "401 for url 'http://x/mcp?token=my%20secret/key!'",
            ["my", "secret", "key!"],
        ),
        (
            _http("http://x/mcp?token=my%20secret%2Fkey"),
            "401: my secret/key my%20secret%2Fkey my+secret%2Fkey my%20secret/key",
            ["secret"],
        ),
        (_http("http://x/mcp?t=my secret"), "401 http://x/mcp?t=my secret", ["secret"]),
        (_http("http://u:pw@x/mcp"), "401 for http://u:pw@x/mcp (u:pw)", ["pw"]),
        (_http("http://u:p@w@x/mcp"), "401 for http://u:p@w@x/mcp", ["p@w", "w@x"]),
    ],
)
async def test_call_errors_do_not_show_credentials_however_written(
    config: MCPServerConfigHTTP,
    message: str,
    secrets: list[str],
    make: Callable[[str], Exception],
) -> None:
    error = make(message)
    raised = await _raised(config, "call", error)
    assert type(raised) is type(error)
    leaf = raised.exceptions[0] if isinstance(raised, ExceptionGroup) else raised
    assert str(leaf).startswith("401")
    text = _shown(raised).replace("secrets", "")
    assert [secret for secret in secrets if secret in text] == []


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
async def test_call_errors_do_not_show_credentials_in_their_causes(link: str) -> None:
    error = RuntimeError("request failed")
    cause = ToolError(f"401 for {SECRET}")
    cause.add_note(f"sent {SECRET}")
    setattr(error, link, cause)
    raised = await _raised(CONFIGS[0], "call", error)
    assert type(raised) is RuntimeError
    assert str(raised) == "request failed"
    linked = getattr(raised, link)
    assert type(linked) is ToolError
    assert str(linked) == linked.message == "401 for ***"
    assert SECRET not in _shown(raised)


class _StatusError(Exception):
    """Can't be made from its text alone, like `httpx.HTTPStatusError`."""

    def __init__(self, message: str, *, status: int) -> None:
        super().__init__(message)
        self.status = status


class _ComputedError(ToolError):
    """Its text isn't in its arguments."""

    def __str__(self) -> str:
        return f"computed {'-'.join(['s3cret', 'value', '0123456789'])}"


@pytest.mark.parametrize(
    "error",
    [
        LimitExceededError("token", value=100, limit=50, message=f"hit {SECRET}"),
        ToolParsingError(f"bad argument {SECRET}"),
        TimeoutError(f"no reply to {SECRET}"),
        _StatusError(f"401 {SECRET}", status=401),
        _ComputedError("x"),
        # the text comes from fields outside `args`
        ConnectionRefusedError(111, f"refused {SECRET}", f"/{SECRET}"),
        KeyError(SECRET),
        ValueError({"key": SECRET}, 5),
        ExceptionGroup(
            f"tasks {SECRET}",
            [
                ToolError("fine"),
                ExceptionGroup("inner", [FileNotFoundError(2, "no", SECRET)]),
            ],
        ),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_an_error_that_showed_a_credential_keeps_its_type(
    error: Exception,
) -> None:
    raised = await _raised(CONFIGS[0], "call", error)
    assert isinstance(raised, type(error))
    assert type(raised).__name__ == type(error).__name__
    assert SECRET not in _shown(raised)
    assert "***" in str(raised)
    if isinstance(error, LimitExceededError):
        assert isinstance(raised, LimitExceededError)
        assert (raised.type, raised.value, raised.limit) == ("token", 100, 50)
        assert raised.source is error.source
    if isinstance(error, _StatusError):
        assert isinstance(raised, _StatusError) and raised.status == 401
    if isinstance(raised, ExceptionGroup):
        fine, inner = raised.exceptions
        assert type(fine) is ToolError and str(fine) == "fine"
        assert isinstance(inner, ExceptionGroup)
        assert isinstance(inner.exceptions[0], FileNotFoundError)


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("too slow"),
        LimitExceededError("token", value=100, limit=50),
        ToolParsingError("bad argument"),
        ExceptionGroup("tasks", [ToolError("no such page: https://docs.test/a/b")]),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize(
    "config",
    # words that are in the stack trace of every error
    [CONFIGS[0], _http("https://x/mcp?env=host"), _http("https://x", {"X": "execute"})],
)
async def test_other_errors_are_raised_as_they_are(
    config: MCPServerConfigHTTP, error: Exception
) -> None:
    text = _shown_text(error)
    raised = await _raised(config, "call", error)
    assert raised is error
    assert _shown_text(raised) == text
    assert await _use(config, "never", error) == "a"


def _shown_text(error: Exception) -> list[str]:
    members = error.exceptions if isinstance(error, ExceptionGroup) else ()
    return [str(error), *map(str, members)]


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

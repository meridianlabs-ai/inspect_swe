"""MCP servers whose configuration carries a credential, kept out of the sandbox.

A CLI's own tools usually run as the CLI's user, so the model can read whatever
the CLI can. An agent that gives its CLI the MCP servers themselves can use this
module to keep credentials out of what it writes there:

- `is_host_side` picks out the HTTP servers whose configuration carries a
  credential. `host_mcp_tools` connects to them from the Inspect host and offers
  their tools to the model bridge like `bridged_tools`.
- `stdio_credentials` names the settings of a stdio server that look like
  credentials, so the agent can reject it: such a server runs in the sandbox.
"""

import contextlib
import re
from collections.abc import AsyncIterator, Sequence
from fnmatch import fnmatch
from types import TracebackType
from typing import Any, NamedTuple
from urllib.parse import SplitResult, quote, quote_plus, unquote, unquote_plus, urlsplit

from inspect_ai.agent import BridgedToolsSpec
from inspect_ai.tool import (
    MCPServer,
    MCPServerConfig,
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Tool,
    ToolDef,
    mcp_server_http,
    mcp_server_sse,
)

# words that make a name a credential's (`GITHUB_TOKEN`, `--api-key`,
# `client-secret`); `MAX_TOKENS` and `TOKENIZERS_PARALLELISM` are not
_CREDENTIAL_WORDS = frozenset(
    {
        "apikey",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "passphrase",
        "passwd",
        "password",
        "pat",
        "secret",
        "secrets",
        "token",
    }
)

# endings that make a run-together word a credential's name (`PGPASSWORD`,
# `AUTHTOKEN`, `OPENAIAPIKEY`)
_CREDENTIAL_ENDINGS = ("apikey", "passwd", "password", "secret", "token")

# last words that make a name a setting about a credential, not one
# (`--token-limit`, `AUTH_DISABLED`, `SSH_AUTH_SOCK`, `TOKEN_FILE`)
_SETTING_WORDS = frozenset(
    {
        "budget",
        "count",
        "dir",
        "disabled",
        "enabled",
        "file",
        "limit",
        "mode",
        "path",
        "sock",
        "timeout",
        "ttl",
        "type",
    }
)

# values that turn a setting on or off, or leave it out
_SWITCH_VALUES = frozenset(
    {"", "0", "1", "false", "no", "none", "off", "on", "true", "yes"}
)

# an argument's flag, for an error message: a long one up to anything run on
# after its name (`--token:abc`), a short one's letter alone (`-pabc`)
_FLAG_RE = re.compile(r"--[A-Za-z0-9_.-]*|-[A-Za-z0-9]?")

# what a credential looks like whatever it is called: an Authorization value
# or header line, a URL with a password, and the well-known key formats
_CREDENTIAL_VALUE_RE = re.compile(
    r"^\s*(?:bearer|basic)\s+\S+"
    r"|\b(?:proxy-)?authorization\s*:\s*\S+"
    r"|\b(?:x-api-key|api-key|cookie)\s*:\s*\S+"
    r"|://[^/\s:@]+:[^/\s@]+@"
    r"|\bsk-[a-z0-9_-]{16,}"
    r"|\bgh[pousr]_[a-z0-9]{20,}"
    r"|\bgithub_pat_[a-z0-9_]{20,}"
    r"|\bglpat-[a-z0-9_-]{16,}"
    r"|\bxox[abprs]-[a-z0-9-]{10,}"
    r"|\bakia[0-9a-z]{16}\b"
    r"|\baiza[0-9a-z_-]{30,}"
    r"|\bhf_[a-z0-9]{30,}"
    r"|\beyj[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}",
    re.IGNORECASE,
)

_ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.DOTALL)

# a variable set inside a shell command (`export API_TOKEN=abc; server`)
_SHELL_ASSIGNMENT_RE = re.compile(
    r"(?:^|[;&|]|\bexport\s|\benv\s)\s*([A-Za-z_][A-Za-z0-9_]*)=([^\s;&|]*)"
)

# a parameter's name in a URL's query or fragment, wherever the URL sits in a
# value (alone, in a JSON blob, one of a list)
_URL_PARAMETER_RE = re.compile(r"[?&;#]([^=&;#?\s]+)=")

# a URL in an error's text: what comes before its path, and the rest
_URL_RE = re.compile(r"://([^/?#\s'\"]*)([^\s'\"]*)")


class HostMCPServer(NamedTuple):
    """An MCP server connected from the Inspect host."""

    config: MCPServerConfigHTTP
    client: MCPServer


def is_host_side(server: MCPServerConfig) -> bool:
    """Whether a server is connected from the host.

    That is one whose configuration carries a credential. A credential in the
    path of a URL can't be told from an ordinary path, so setting `headers`, even
    to an empty dict, keeps any server on the host.
    """
    return isinstance(server, MCPServerConfigHTTP) and (
        server.headers is not None or _url_has_credentials(server.url)
    )


def stdio_credentials(server: MCPServerConfigStdio) -> list[str]:
    """The `env` entries and arguments of a stdio server that look like credentials.

    Named for an error message, never with their values. This is a screen for
    the ways credentials are usually passed, not proof that none is: a secret
    under an innocent name, in a shape of its own, gets through.
    """
    found = [
        f"env {name}"
        for name, value in (server.env or {}).items()
        if _sets_credential(name, value) or _carries_credential(value)
    ]
    if _carries_credential(server.command):
        found.append("the command")
    for argument in server.args:
        if argument.startswith("-"):
            flag, assigned, value = argument.partition("=")
            shown = _FLAG_RE.match(flag)
            shown_flag = shown.group(0) if shown is not None else "-"
            named = (
                _sets_credential(flag, value) if assigned else _names_credential(flag)
            )
            if named or _carries_credential(value):
                found.append(f"argument {shown_flag}")
            continue
        assignment = _ASSIGNMENT_RE.fullmatch(argument)
        if assignment is not None and _sets_credential(*assignment.groups()):
            found.append(f"argument {assignment.group(1)}=...")
        elif _carries_credential(argument):
            found.append("an argument that looks like a credential")
    return found


def host_mcp_server(config: MCPServerConfigHTTP) -> HostMCPServer:
    """A client for a server that is connected from the host.

    Raises:
        ValueError: The URL can't be parsed.
        PrerequisiteError: The `mcp` package is not installed.
    """
    if _split_url(config.url) is None:
        # without the URL, which may hold a credential
        raise ValueError(f"MCP server '{config.name}' has an invalid URL.")
    create = mcp_server_http if config.type == "http" else mcp_server_sse
    return HostMCPServer(
        config, create(name=config.name, url=config.url, headers=config.headers)
    )


@contextlib.asynccontextmanager
async def host_mcp_tools(
    servers: Sequence[HostMCPServer], agent: str
) -> AsyncIterator[list[BridgedToolsSpec]]:
    """Connect to host-side servers and offer their tools to the model bridge.

    Each server becomes a bridged MCP server of the same name, so the CLI sees
    its tools under the names it would have had, with the server's `tools`
    allowlist applied. One connection per server is held for the block. `agent`
    names the agent in errors. No error, from connecting, a tool call or
    disconnecting, shows a server's credentials.
    """
    async with contextlib.AsyncExitStack() as stack:
        specs: list[BridgedToolsSpec] = []
        for server in servers:
            name = server.config.name
            try:
                await server.client.__aenter__()
                stack.push_async_exit(_disconnect(server))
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
                raise RuntimeError(
                    f"MCP server {name!r} (connected from the Inspect host) "
                    "offers no tools"
                    + ("." if server.config.tools == "all" else " its allowlist keeps.")
                )
            specs.append(
                BridgedToolsSpec(
                    name=name, tools=[_redacting(tool, server.config) for tool in tools]
                )
            )
        yield specs


def _disconnect(server: HostMCPServer) -> Any:
    """An `AsyncExitStack` callback that closes a server's connection."""

    async def disconnect(
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            await server.client.__aexit__(exc_type, exc, tb)
        except Exception as ex:
            # an error already on its way out says more than this one
            if exc is None:
                raise RuntimeError(
                    f"Disconnecting from MCP server {server.config.name!r} failed: "
                    f"{_redacted_error(ex, server.config)}"
                ) from None

    return disconnect


def _redacting(tool: Tool, config: MCPServerConfigHTTP) -> Tool:
    """`tool`, with the server's credentials taken out of the errors it raises.

    The error keeps its type, which decides whether the model sees it or the
    sample ends. One that shows no credential is raised as it is.
    """
    definition = ToolDef(tool)

    async def execute(**kwargs: Any) -> Any:
        try:
            return await tool(**kwargs)
        except Exception as ex:
            error = ex
        # raised out here so that an error replaced by another isn't its context
        raise _redact_exception(error, config, {})

    definition.tool = execute
    return definition.as_tool()


def _redact_exception(
    ex: BaseException, config: MCPServerConfigHTTP, done: dict[int, BaseException]
) -> BaseException:
    """`ex` with credentials taken out of its text, and of the errors it leads to.

    That is its causes, its context and a group's members, each found in `done`
    if already seen. They are changed in place, which keeps everything else about
    them (a limit error's `source` says who handles it). One whose text can't be
    changed is replaced by another of its type.
    """
    if id(ex) in done:
        return done[id(ex)]
    done[id(ex)] = new = _redact_text(ex, config)
    if isinstance(new, BaseExceptionGroup):
        members = [_redact_exception(e, config, done) for e in new.exceptions]
        message = _redact(new.message, config)
        if message != new.message or any(
            member is not e for member, e in zip(members, new.exceptions, strict=True)
        ):
            # both are read-only
            done[id(ex)] = new = _like(ex, _new_group(type(new), message, members))
    if new.__cause__ is not None:
        suppressed = new.__suppress_context__
        new.__cause__ = _redact_exception(new.__cause__, config, done)
        new.__suppress_context__ = suppressed
    if new.__context__ is not None:
        new.__context__ = _redact_exception(new.__context__, config, done)
    return new


def _redact_text(ex: BaseException, config: MCPServerConfigHTTP) -> BaseException:
    """`ex` with credentials taken out of its own text, or a replacement for it."""

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return _redact(value, config)
        shown = repr(value)
        return value if _redact(shown, config) == shown else _redact(shown, config)

    attributes = vars(ex)
    for name, value in attributes.items():
        # such as the `message` of a ToolError, which is what the model is shown
        if isinstance(value, str):
            attributes[name] = clean(value)
    if "__notes__" in attributes:
        attributes["__notes__"] = [clean(note) for note in ex.__notes__]
    if isinstance(ex, BaseExceptionGroup):
        return ex
    args = tuple(clean(arg) for arg in ex.args)
    if args != ex.args:
        ex.args = args
    text = str(ex)
    redacted = _redact(text, config)
    if redacted == text:
        return ex
    # the text comes from somewhere else, such as an OSError's `filename`
    return _like(ex, _new_error(type(ex), redacted))


def _like(ex: BaseException, new: BaseException) -> BaseException:
    """`new`, with the attributes, history and traceback of `ex`."""
    vars(new).update(vars(ex))
    new.__cause__ = ex.__cause__
    new.__context__ = ex.__context__
    new.__suppress_context__ = ex.__suppress_context__
    return new.with_traceback(ex.__traceback__)


def _new_error(error_type: type[BaseException], text: str) -> BaseException:
    """An error that shows `text`, of a subclass of `error_type`.

    Made without `__init__`, whose arguments aren't known. A type that can't be
    subclassed (pydantic's `ValidationError`) gives way to its nearest base.
    """
    for base in error_type.__mro__:
        if not issubclass(base, BaseException):
            continue
        members = {
            "__module__": base.__module__,
            "__qualname__": base.__qualname__,
            "__str__": lambda self: text,
            "__repr__": BaseException.__repr__,
        }
        try:
            subclass: Any = type(base.__name__, (base,), members)
            new: BaseException = subclass.__new__(subclass, text)
        except Exception:
            continue
        new.args = (text,)
        return new
    return RuntimeError(text)


def _new_group(
    group_type: type[BaseExceptionGroup[Any]],
    message: str,
    members: list[BaseException],
) -> BaseException:
    try:
        return group_type.__new__(group_type, message, members)
    except Exception:
        # a subclass with arguments of its own
        return BaseExceptionGroup(message, members)


def _allowed(tools: list[Tool], config: MCPServerConfigHTTP) -> list[Tool]:
    if config.tools == "all":
        return tools
    return [
        tool
        for tool in tools
        if any(fnmatch(ToolDef(tool).name, pattern) for pattern in config.tools)
    ]


def _host_side_reason(config: MCPServerConfigHTTP) -> str:
    parts = _split_url(config.url)
    reasons = [
        reason
        for reason, present in (
            ("headers", config.headers is not None),
            (
                "a user or password in its URL",
                bool(parts and (parts.username or parts.password)),
            ),
            ("a query string in its URL", bool(parts and parts.query)),
            ("a fragment in its URL", bool(parts and parts.fragment)),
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
    # before the URLs, whose end can't be told if one holds a space
    for secret in sorted(_secrets(config), key=len, reverse=True):
        text = text.replace(secret, "***")
    return _redact_urls(text, config)


def _redact_urls(text: str, config: MCPServerConfigHTTP) -> str:
    """`text`, with what may be secret taken out of the URLs in it.

    A credential in a URL is found here however short it is and however the
    client encoded it. For a URL on the server's host, or one that shares a part
    with the server's (a redirect), that is everything after the host. Another
    URL keeps its path, which may be what the error is about.
    """
    parts = _split_url(config.url)
    host = parts.hostname if parts is not None else None
    own_words = (
        _url_words("/".join([parts.path, parts.query, parts.fragment]))
        if parts is not None
        else set()
    )

    def redact(match: re.Match[str]) -> str:
        netloc, rest = match.groups()
        _, at, location = netloc.rpartition("@")
        shown = f"://{'***@' if at else ''}{location}"
        path = re.split(r"[?#]", rest, maxsplit=1)[0]
        found = _split_url(f"http://{location}")
        if len(rest) > 1 and (
            found is None
            or found.hostname == host
            or "***" in path
            or _url_words(rest) & own_words
        ):
            return f"{shown}/***"
        return shown + path + ("?***" if len(rest) > len(path) + 1 else "")

    return _URL_RE.sub(redact, text)


def _url_words(rest: str) -> set[str]:
    """The decoded parts of a URL's path, query and fragment."""
    words = (unquote_plus(w).strip(".,:;()<>[]") for w in re.split(r"[/?#&=]", rest))
    return {word for word in words if word}


def _secrets(config: MCPServerConfigHTTP) -> set[str]:
    """Every form a server's credentials could take in an error's text.

    Whole header values and each word of them (`Bearer <token>` quoted as
    the token alone), the URL's user, password, query and fragment, each value
    in those two, and parts of its path that aren't short words, percent-encoded
    or not, each also as Python would escape it (a trailing newline quoted as a
    backslash and `n` in an HTTP client's complaint about a header value).
    """
    pieces: list[str] = []
    for value in (config.headers or {}).values():
        pieces += [value, value.strip(), *value.split()]
    parts = _split_url(config.url)
    if parts is not None:
        in_url = [parts.username or "", parts.password or ""]
        in_url.append(parts.netloc.rpartition("@")[0])
        for parameters in (parts.query, parts.fragment):
            in_url.append(parameters)
            for parameter in parameters.split("&"):
                in_url += parameter.split("=", 1)[1:]
        # a short part without a digit is more likely an ordinary word (`/tools`)
        in_url += [
            part
            for part in parts.path.split("/")
            if len(part) >= 6 or re.search(r"\d", part)
        ]
        for piece in in_url:
            decoded = unquote(piece)
            pieces += [
                piece,
                decoded,
                unquote_plus(piece),
                quote(decoded, safe=""),
                quote_plus(decoded),
                # what HTTP clients leave alone in a query
                quote(decoded, safe="!$&'()*+,;=:/?@"),
            ]
    secrets: set[str] = set()
    for piece in pieces:
        # too short to be a credential, and would garble the text
        if len(piece) >= 4 and piece.lower() not in _AUTH_SCHEMES:
            secrets |= {piece, piece.encode("unicode_escape").decode("ascii")}
    return secrets


# words in an Authorization value that aren't the credential
_AUTH_SCHEMES = frozenset({"basic", "bearer", "digest", "token"})


def _url_has_credentials(url: str) -> bool:
    parts = _split_url(url)
    # what can't be parsed can't be cleared
    return parts is None or bool(
        parts.username or parts.password or parts.query or parts.fragment
    )


def _split_url(url: str) -> SplitResult | None:
    """The parts of a URL, or None if it is malformed."""
    try:
        parts = urlsplit(url)
        # only parsed on access; `http://user:password` has a bad one
        _ = parts.port
    except ValueError:
        return None
    return parts


def _sets_credential(name: str, value: str) -> bool:
    return _names_credential(name) and value.lower() not in _SWITCH_VALUES


def _names_credential(name: str) -> bool:
    # GITHUB_TOKEN, --api-key and clientSecret alike
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    words = [word for word in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if word]
    # `--no-auth` turns one off
    if not words or words[0] == "no" or words[-1] in _SETTING_WORDS:
        return False
    return (
        # `*_KEY` is how keys are named (`OPENAI_API_KEY`, `--api-key`)
        words[-1] == "key"
        or any(word in _CREDENTIAL_WORDS for word in words)
        or any(word.endswith(_CREDENTIAL_ENDINGS) for word in words)
        # `MYSQL_PWD`, but not `PWD` (the working directory)
        or "pwd" in words[1:]
    )


def _looks_like_credential(value: str) -> bool:
    return bool(value) and _CREDENTIAL_VALUE_RE.search(value) is not None


def _carries_credential(value: str) -> bool:
    """A value that is a credential, sets one (`GITHUB_TOKEN=...`), or is a URL holding one."""
    if _looks_like_credential(value):
        return True
    if any(
        _sets_credential(name, assigned)
        for name, assigned in _SHELL_ASSIGNMENT_RE.findall(value)
    ):
        return True
    return _url_names_credential(value)


def _url_names_credential(value: str) -> bool:
    """Whether a URL in a value has a parameter named like a credential (`?api_key=`)."""
    if "://" not in value:
        return False
    return any(
        _names_credential(unquote_plus(name))
        for name in _URL_PARAMETER_RE.findall(value)
    )

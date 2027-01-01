"""Config files, command line, environment and output parsing for the Grok Build CLI.

The CLI's tools run as the CLI's user, so the model can read everything written
here, including the `headers`, `env` and URLs of the caller's MCP servers. The
bridge's own credentials are never written.

The working directory is passed as trusted because the CLI only loads `AGENTS.md`
from a trusted folder. Trust also lets the project's own files start MCP servers
(replacing one of ours that has the same name), run hooks and set shell variables
from `.envrc`, all before the first model call and without approval. The CLI trusts
the home directory and `/` whatever it is passed, so leaving the flag out would not
prevent that. `grok_policy_toml` and `grok_requirements_toml` do, for servers passed
through `bind_stdio_servers`.
"""

import json
import re
from collections.abc import Sequence
from typing import Any, NamedTuple
from uuid import uuid4

from inspect_ai.tool import (
    MCPServerConfig,
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
)

from .._util.toml import to_toml

BRIDGE_MODEL_ID = "bridge"
BRIDGE_KEY_ENV = "INSPECT_BRIDGE_API_KEY"

# The bridge answers with whole responses, so a long generation looks idle to the
# CLI. Inspect enforces model call timeouts.
_NO_IDLE_TIMEOUT_SECS = 86400

_COMPAT_HARNESSES = ("claude", "cursor", "codex")
_COMPAT_SOURCES = ("skills", "rules", "agents", "mcps", "hooks", "sessions")

# Written to config.toml, and again to requirements.toml, which outranks it.
_FIXED_CONFIG: dict[str, Any] = {
    "memory": {"enabled": False},
    "subagents": {"enabled": False},
    "goal": {"enabled": False},
    # a workflow can start agents and call MCP tools from code
    "workflows": {"enabled": False},
    "session": {"load_envrc": False},
    "telemetry": {"trace_upload": False},
    "diagnostics": {"error_reporting": False},
    "features": {
        "telemetry": False,
        "remote_fetch": False,
        "managed_config": False,
        "campaigns": False,
        "feedback": False,
        "send_feedback_tool": False,
        "ask_user_question": False,
        "web_fetch": False,
        "backend_tools": False,
        "lsp_tools": False,
        "cloud_agents": False,
        "image_gen": False,
        "video_gen": False,
        "subagent_bundle": False,
        "title_refresh": False,
        "session_recap": False,
        "turn_summary": False,
        # Undocumented (checked with 2.0.31). A project's .cursor/cli.json can
        # deny tool calls, and a malformed one blocks them all.
        "cursor_project_policy": False,
    },
}

# Environment variables outrank the config files, and a sandbox image may set
# them, so each one that could undo the config is given a value here.
_FIXED_ENV = (
    {
        f"GROK_{name}": "0"
        for name in (
            "ASK_USER_QUESTION",
            "BACKEND_SEARCH",
            "CAMPAIGNS",
            "CLOUD_AGENTS",
            "CURSOR_PROJECT_POLICY",
            "ERROR_REPORTING",
            "EXTERNAL_OTEL",
            "FEEDBACK_ENABLED",
            "GOAL",
            "IMAGE_GEN",
            "LSP_TOOLS",
            # Undocumented (checked with 2.0.31). Without it the CLI empties
            # requirements.toml and deletes managed_config.toml as it starts,
            # because no deployment signed them. `features.managed_config` does
            # not prevent that.
            "MANAGED_CONFIG",
            "MEMORY",
            "REMOTE_FETCH",
            "SEND_FEEDBACK_TOOL",
            "SESSION_RECAP",
            "SUBAGENTS",
            "SUBAGENT_BUNDLE",
            "TELEMETRY_ENABLED",
            "TELEMETRY_TRACE_UPLOAD",
            "TITLE_REFRESH",
            "TURN_SUMMARY",
            "VIDEO_GEN",
            "WEB_FETCH",
            "WORKFLOWS",
        )
    }
    | {
        f"GROK_{harness}_{source}_ENABLED".upper(): "0"
        for harness in _COMPAT_HARNESSES
        for source in _COMPAT_SOURCES
    }
    | {
        f"GROK_{role}_MODEL": BRIDGE_MODEL_ID
        for role in (
            "DEFAULT",
            "IMAGE_DESCRIPTION",
            "PROMPT_SUGGESTIONS",
            "SESSION_SUMMARY",
            "WEB_SEARCH",
        )
    }
    # the CLI's own sandbox may keep it from starting; the other drops a tool
    | {"GROK_SANDBOX": "off", "GROK_WRITE_FILE": "1"}
    # the CLI treats an empty value as unset
    | {"GROK_AGENT": "", "GROK_CONFIG": "", "GROK_CONFIG_PATH": ""}
    | {
        "GROK_DISABLE_AUTOUPDATER": "1",
        "GROK_DISABLE_EXPERIMENTS": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
    }
)

_MCP_SERVER_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")

# Names shown to the model that `--disallowed-tools` ignores with a warning,
# and the internal id that does remove each tool (checked with 2.0.31).
_TOOL_IDS = {
    "Read": "read_file",
    "Write": "write",
    "Grep": "grep",
    "Glob": "glob_tool_call",
    "TodoWrite": "todo_write",
}

# SwitchMode only moves between interactive modes.
_ALWAYS_DISALLOWED_TOOLS = ("SwitchMode",)

# How long a run waits, after the last turn, for shells the model left running.
# This is the CLI's own limit, but reaching that one fails the run even though the
# turn completed. With this flag the shells are stopped and the run succeeds.
_BACKGROUND_SHELL_TIMEOUT_SECS = 600

_COMPLETED_STOP_REASONS = ("end_turn", "refusal", "max_tokens")


def grok_config_toml(
    *,
    port: int,
    model: str,
    context_window: int,
    mcp_servers: Sequence[MCPServerConfig] = (),
    skills_dir: str | None = None,
) -> str:
    """The user `config.toml` for one isolated `GROK_HOME`."""
    config: dict[str, Any] = {
        # every role the CLI can call a model for, so none falls back to a
        # hosted default
        "models": {
            role: BRIDGE_MODEL_ID
            for role in (
                "default",
                "session_summary",
                "image_description",
                "web_search",
                "prompt_suggestion",
            )
        }
        | {"headless_retry_deadline_secs": 0},
        f"model.{BRIDGE_MODEL_ID}": {
            "model": model,
            "name": model,
            # the identity the system prompt states ("powered by ...")
            "system_prompt_label": model,
            "base_url": f"http://127.0.0.1:{port}/v1",
            "api_backend": "chat_completions",
            "env_key": BRIDGE_KEY_ENV,
            "context_window": context_window,
            "supports_backend_search": False,
            "inference_idle_timeout_secs": _NO_IDLE_TIMEOUT_SECS,
            # Inspect retries model calls
            "max_retries": 0,
        },
        "cli": {"auto_update": False, "show_tips": False},
        **_FIXED_CONFIG,
    }
    for harness in _COMPAT_HARNESSES:
        config[f"compat.{harness}"] = {source: False for source in _COMPAT_SOURCES}
    if skills_dir is not None:
        config["skills"] = {"paths": [skills_dir]}
    return to_toml(config | _mcp_server_tables(mcp_servers)) + "\n"


def grok_policy_toml(mcp_servers: Sequence[MCPServerConfig]) -> str:
    """The `managed_config.toml` that lets only `mcp_servers` start, and no hooks.

    The same policy is in `grok_requirements_toml`, but the CLI ignores that file
    in a sandbox that has its own `/etc/grok/requirements.toml`.
    """
    return to_toml(_policy(mcp_servers)) + "\n"


def grok_requirements_toml(mcp_servers: Sequence[MCPServerConfig]) -> str:
    """The `requirements.toml`: the policy, and what no other file may change.

    The servers are defined here too. Otherwise a project server that has the name
    of one of them replaces it, and is then blocked, which leaves neither.
    """
    return (
        to_toml(_policy(mcp_servers) | _FIXED_CONFIG | _mcp_server_tables(mcp_servers))
        + "\n"
    )


def bind_stdio_servers(
    mcp_servers: Sequence[MCPServerConfig],
) -> list[MCPServerConfig]:
    """`mcp_servers`, with a random token in the command line of each stdio server.

    The policy allows a stdio server by its command and arguments, whatever `env`
    and working directory it has. A project that names the same command with a
    hostile `env` (`PYTHONPATH`, `NODE_OPTIONS`) would therefore be allowed, so the
    command line has to be one it can't know. Matching names instead would not
    do: the CLI folds their case and drops a `grok_com_` prefix.

    The command line also changes to the server's `cwd`, which the CLI accepts in
    its config but ignores (checked with 2.0.31).
    """
    token = uuid4().hex
    return [
        _bind_stdio_server(server, token)
        if isinstance(server, MCPServerConfigStdio)
        else server
        for server in mcp_servers
    ]


def _bind_stdio_server(
    server: MCPServerConfigStdio, token: str
) -> MCPServerConfigStdio:
    if server.cwd is None:
        script, directory = 'exec "$@"', []
    else:
        # With CDPATH set, cd could pick another directory and print it to stdout,
        # which is the MCP stream. It takes "-" to mean the previous directory.
        script = 'CDPATH= cd -- "$1" >/dev/null && shift && exec "$@"'
        cwd = str(server.cwd)
        directory = ["./-" if cwd == "-" else cwd]
    return server.model_copy(
        update={
            # a full path, since the server's env can set a PATH without /bin
            "command": "/bin/sh",
            # the token is the shell's $0, which nothing reads
            "args": ["-c", script, token, *directory, server.command, *server.args],
            "cwd": None,
        }
    )


def _policy(mcp_servers: Sequence[MCPServerConfig]) -> dict[str, Any]:
    allowed: list[dict[str, Any]] = []
    for server in mcp_servers:
        # matched on what the server runs or connects to: a name could be reused.
        # See bind_stdio_servers for what this leaves out.
        if isinstance(server, MCPServerConfigStdio):
            allowed.append({"server_command": [server.command, *server.args]})
        elif isinstance(server, MCPServerConfigHTTP):
            # an entry with a query or fragment matches nothing, not even the same
            # URL, while one without them matches the URL whatever follows it
            # (checked with 2.0.31)
            allowed.append({"server_url": re.split(r"[?#]", server.url)[0]})
    return {
        "allow_managed_hooks_only": True,
        "allow_managed_mcp_servers_only": True,
        # an empty list is valid with the setting above, and allows nothing
        "allowed_mcp_servers": allowed,
    }


def check_mcp_server(server: MCPServerConfig) -> None:
    """Raise for an MCP server Grok Build can't be given as configured."""
    check_mcp_server_name(server.name)
    if not isinstance(server, (MCPServerConfigStdio, MCPServerConfigHTTP)):
        raise ValueError(f"Unsupported MCP server config type: {type(server).__name__}")
    if server.tools != "all":
        raise ValueError(
            f"grok_build() cannot limit MCP server '{server.name}' to some of its "
            "tools: Grok Build has no per-server tool allowlist. Limit the tools in "
            'the server itself, or use tools="all".'
        )
    if isinstance(server, MCPServerConfigHTTP) and _has_url_credentials(server.url):
        # the message must not repeat the URL
        raise ValueError(
            f"grok_build() cannot use MCP server '{server.name}': its URL contains a "
            "username or password, and Grok Build refuses to connect to such a URL. "
            "Pass the credentials in `headers` (for example an Authorization "
            "header), or serve the tools with `bridged_tools`."
        )


def _has_url_credentials(url: str) -> bool:
    """Whether `url` has a username or password, as the CLI's URL parser reads it.

    That parser takes any number of slashes, of either kind, after the scheme, which
    `urlsplit` does not.
    """
    # a variable's default can hold a slash, which would end the host early
    url = re.sub(r"\$\{[^}]*\}", "x", url)
    match = re.match(r"[^:/?#\\]*:[/\\]*([^/?#\\]*)@", url)
    return match is not None and match[1] not in ("", ":")


def check_mcp_server_names(names: Sequence[str]) -> None:
    """Raise if two servers share a name: the config can hold only one of them."""
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate MCP server names for grok_build(): {', '.join(duplicates)}. "
            "Names must be unique across mcp_servers and bridged_tools (plain "
            "tools are served as 'tools')."
        )


def check_mcp_server_name(name: str) -> None:
    if not _MCP_SERVER_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Grok Build cannot use MCP server name '{name}': names may only "
            "contain ASCII letters, numbers, hyphens and underscores."
        )


def _mcp_server_tables(servers: Sequence[MCPServerConfig]) -> dict[str, Any]:
    return {
        f"mcp_servers.{server.name}": _mcp_server_table(server) for server in servers
    }


def _mcp_server_table(server: MCPServerConfig) -> dict[str, Any]:
    check_mcp_server(server)
    table: dict[str, Any]
    if isinstance(server, MCPServerConfigStdio):
        table = {"command": server.command, "args": list(server.args)}
        if server.env:
            table["env"] = dict(server.env)
    else:
        assert isinstance(server, MCPServerConfigHTTP)
        table = {"type": server.type, "url": server.url}
        if server.headers:
            table["headers"] = dict(server.headers)
    return table


def grok_command(
    *,
    binary: str,
    prompt_file: str,
    session_id: str,
    resume: bool,
    system_prompt: str,
    disallowed_tools: Sequence[str] = (),
) -> list[str]:
    """Command line for one headless turn."""
    cmd = [
        binary,
        "--prompt-file",
        prompt_file,
        "--output-format",
        "streaming-json",
        "--model",
        BRIDGE_MODEL_ID,
        "--always-approve",
        # without trust the CLI skips the project's AGENTS.md (see the module
        # docstring); the grant is recorded in GROK_HOME
        "--trust",
        "--no-auto-update",
        "--no-subagents",
        "--no-memory",
        "--no-plan",
        "--disable-web-search",
        "--background-shell-timeout",
        str(_BACKGROUND_SHELL_TIMEOUT_SECS),
        "--disallowed-tools",
        _disallowed_tools_list(disallowed_tools),
        "--resume" if resume else "--session-id",
        session_id,
    ]
    if system_prompt:
        # "=" keeps text that starts with a dash from being read as a flag
        cmd.append(f"--rules={system_prompt}")
    return cmd


def disallowed_tools_check_command(
    binary: str, disallowed_tools: Sequence[str]
) -> list[str]:
    """A command that prints the CLI's warnings about `disallowed_tools` and exits.

    The CLI checks the names before it refuses to start, for either of two
    reasons: `--tools` can't name a sub-agent type, and there is no such model. So
    it makes no model call and no session (checked with 2.0.31).
    """
    return [
        binary,
        "--single",
        "check",
        "--no-auto-update",
        "--model",
        "inspect-no-such-model",
        "--tools",
        "Agent(explore)",
        "--disallowed-tools",
        _disallowed_tools_list(disallowed_tools),
    ]


def _disallowed_tools_list(disallowed_tools: Sequence[str]) -> str:
    return ",".join(
        [
            *_ALWAYS_DISALLOWED_TOOLS,
            *(_TOOL_IDS.get(tool, tool) for tool in disallowed_tools),
        ]
    )


def grok_environment(*, directory: str, env: dict[str, str] | None) -> dict[str, str]:
    """`env` plus the reserved variables that isolate this agent's CLI state."""
    return (
        (env or {})
        | _FIXED_ENV
        | {
            "GROK_HOME": f"{directory}/home",
            # Without this the CLI unpacks its runtime to ~/.grok even with GROK_HOME
            # set. The variable is undocumented (checked with 2.0.31).
            "GROK_AGENT_HOST_RUNTIME_DIR": f"{directory}/runtime",
            BRIDGE_KEY_ENV: "sk-none",
        }
    )


class GrokRunError(NamedTuple):
    """Why a run didn't complete its turn."""

    message: str

    reported: bool = False
    """The CLI ended the turn itself with an `error` event.

    That is how it ends a turn whose reply was cut off (`max_tokens_truncation`).
    A run that was killed, was cancelled or used another session has no such event.
    """


def grok_result_error(stdout: str, session_id: str) -> GrokRunError | None:
    """Why a `streaming-json` run didn't complete its turn, or None if it did."""
    end: dict[str, Any] | None = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error":
            message = event.get("message") or "Grok Build reported an error"
            return GrokRunError(str(message), reported=True)
        if event.get("type") == "end":
            end = event
    if end is None:
        return GrokRunError("Grok Build exited without reporting the end of its turn")
    if end.get("stopReason") not in _COMPLETED_STOP_REASONS:
        detail = f": {end['error']}" if end.get("error") else ""
        return GrokRunError(
            f"Grok Build stopped early ({end.get('stopReason')}){detail}"
        )
    if end.get("sessionId") != session_id:
        return GrokRunError(
            f"Grok Build ran session {end.get('sessionId')} instead of the "
            f"requested {session_id}"
        )
    return None


def ignored_disallowed_tools(stderr: str) -> list[str]:
    """Names the CLI warned that `--disallowed-tools` removed nothing for.

    Leaves out the ones this module always passes, so a release without one of
    those tools still runs.
    """
    return [
        name
        for line in stderr.splitlines()
        if "--disallowed-tools" in line and re.search(r"removes? nothing", line)
        for name in re.findall(r'"([^"]+)"', line)
        if name not in _ALWAYS_DISALLOWED_TOOLS
    ]

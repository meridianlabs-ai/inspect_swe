import importlib
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.agent import BridgedToolsSpec
from inspect_ai.tool import (
    MCPServerConfig,
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Tool,
    tool,
)
from inspect_ai.util import OutputLimitExceededError
from inspect_swe import grok_build
from inspect_swe._grok_build.config import (
    BRIDGE_KEY_ENV,
    bind_stdio_servers,
    grok_command,
    grok_config_toml,
    grok_environment,
    grok_policy_toml,
    grok_requirements_toml,
    grok_result_error,
    ignored_disallowed_tools,
)

SESSION = "0a5f3c52-6a34-4c57-9d2e-0a3f5e9f7f11"


def _config(**kwargs: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "port": 4321,
        "model": "grok-5",
        "context_window": 256_000,
    } | kwargs
    return tomllib.loads(grok_config_toml(**arguments))


def _command(**kwargs: Any) -> list[str]:
    arguments: dict[str, Any] = {
        "binary": "/opt/grok",
        "prompt_file": "/tmp/g/prompt.txt",
        "session_id": SESSION,
        "resume": False,
        "system_prompt": "",
    }
    return grok_command(**(arguments | kwargs))


@tool
def lookup() -> Tool:
    async def execute(key: str) -> str:
        """Look up a value.

        Args:
            key: Key to look up.
        """
        return key

    return execute


def test_every_model_role_goes_to_the_bridge() -> None:
    config = _config()
    models = config["models"]
    assert models.pop("headless_retry_deadline_secs") == 0
    assert models.keys() >= {"default", "session_summary", "web_search"}
    assert set(models.values()) == {"bridge"}

    assert list(config["model"]) == ["bridge"]
    bridge = config["model"]["bridge"]
    assert bridge["base_url"] == "http://127.0.0.1:4321/v1"
    assert bridge["api_backend"] == "chat_completions"
    # the CLI is told which model it is running
    assert bridge["model"] == bridge["system_prompt_label"] == "grok-5"
    assert bridge["context_window"] == 256_000
    # the key is named, not written
    assert bridge["env_key"] == BRIDGE_KEY_ENV
    assert "api_key" not in bridge


def test_side_effects_are_off() -> None:
    config = _config()
    assert config["cli"]["auto_update"] is False
    for section in ("memory", "subagents", "goal", "workflows"):
        assert config[section] == {"enabled": False}
    assert config["session"] == {"load_envrc": False}
    assert not any(config["features"].values())
    assert config["telemetry"] == {"trace_upload": False}
    assert config["diagnostics"] == {"error_reporting": False}
    assert set(config["compat"]) == {"claude", "cursor", "codex"}
    for sources in config["compat"].values():
        assert sources and not any(sources.values())
    assert "skills" not in config and "mcp_servers" not in config

    # a project's .cursor/cli.json could otherwise block every tool call
    requirements = tomllib.loads(grok_requirements_toml([]))
    for written in (config, requirements):
        assert written["features"]["cursor_project_policy"] is False


MCP_SERVERS: list[MCPServerConfig] = [
    MCPServerConfigStdio(
        name="local",
        command="npx",
        args=["--offline", 'a "quoted" arg'],
        env={"MODE": "a=b", "API_KEY": "stdio-secret"},
        cwd=Path("/srv"),
    ),
    MCPServerConfigHTTP(
        type="http", name="remote_1", url="http://127.0.0.1:4321/mcp/x"
    ),
    MCPServerConfigHTTP(
        type="sse",
        name="events",
        url="http://e/sse",
        headers={"Authorization": "Bearer x"},
    ),
]
MCP_TABLES = {
    "local": {
        "command": "npx",
        "args": ["--offline", 'a "quoted" arg'],
        "env": {"MODE": "a=b", "API_KEY": "stdio-secret"},
    },
    "remote_1": {"type": "http", "url": "http://127.0.0.1:4321/mcp/x"},
    "events": {
        "type": "sse",
        "url": "http://e/sse",
        "headers": {"Authorization": "Bearer x"},
    },
}


def test_mcp_servers_and_skills() -> None:
    config = _config(skills_dir="/tmp/g/skills", mcp_servers=MCP_SERVERS)
    assert config["skills"] == {"paths": ["/tmp/g/skills"]}
    assert config["mcp_servers"] == MCP_TABLES


def test_policy_allows_only_the_configured_servers() -> None:
    """Without this the project's own files can start servers and run hooks."""
    policy = tomllib.loads(grok_policy_toml(MCP_SERVERS))
    assert policy == {
        "allow_managed_hooks_only": True,
        "allow_managed_mcp_servers_only": True,
        "allowed_mcp_servers": [
            {"server_command": ["npx", "--offline", 'a "quoted" arg']},
            {"server_url": "http://127.0.0.1:4321/mcp/x"},
            {"server_url": "http://e/sse"},
        ],
    }
    assert tomllib.loads(grok_policy_toml([]))["allowed_mcp_servers"] == []

    requirements = tomllib.loads(grok_requirements_toml(MCP_SERVERS))
    assert policy.items() <= requirements.items()
    # defined here too, so a project server of the same name can't replace one
    assert requirements["mcp_servers"] == MCP_TABLES
    assert requirements["session"] == {"load_envrc": False}
    assert not any(requirements["features"].values())


def test_stdio_servers_get_a_command_line_no_project_can_know() -> None:
    """The policy matches the command line, so a known one could be reused."""
    bound = [bind_stdio_servers(MCP_SERVERS) for _ in range(2)]
    first, second = (server for [server, *_] in bound)
    assert isinstance(first, MCPServerConfigStdio)
    assert isinstance(second, MCPServerConfigStdio)
    assert first.args != second.args
    [original, *_] = MCP_SERVERS
    assert isinstance(original, MCPServerConfigStdio)
    assert first.env == original.env
    assert [servers[1:] for servers in bound] == [MCP_SERVERS[1:]] * 2

    policy = tomllib.loads(grok_policy_toml(bound[0]))
    table = tomllib.loads(grok_requirements_toml(bound[0]))["mcp_servers"]["local"]
    command = [table["command"], *table["args"]]
    assert policy["allowed_mcp_servers"][0] == {"server_command": command}

    # and it runs the server's own command, with its arguments intact
    echo = MCPServerConfigStdio(name="x", command="printf", args=["%s|", "a  b", "$0"])
    assert _run_bound(echo) == "a  b|$0|"


def _run_bound(
    server: MCPServerConfigStdio,
    start: Path | None = None,
    env: dict[str, str] | None = None,
) -> str:
    [bound] = bind_stdio_servers([server])
    assert isinstance(bound, MCPServerConfigStdio)
    return subprocess.run(
        [bound.command, *bound.args],
        capture_output=True,
        text=True,
        check=True,
        cwd=start,
        env=env,
    ).stdout


def test_stdio_servers_start_in_their_cwd(tmp_path: Path) -> None:
    """The CLI ignores the setting."""
    directory = tmp_path / "a dir"
    directory.mkdir()
    server = MCPServerConfigStdio(name="x", command="pwd", cwd=directory)
    assert _run_bound(server).strip() == str(directory)


def test_stdio_servers_without_a_cwd_stay_where_they_start(tmp_path: Path) -> None:
    server = MCPServerConfigStdio(name="x", command="pwd")
    [bound] = bind_stdio_servers([server])
    assert isinstance(bound, MCPServerConfigStdio)
    assert bound.args[:2] == ["-c", 'exec "$@"']
    assert _run_bound(server, start=tmp_path).strip() == str(tmp_path)


@pytest.mark.parametrize("cwd", ["sub", "-"])
def test_a_servers_env_cannot_redirect_its_cwd(tmp_path: Path, cwd: str) -> None:
    """Nor add to its stdout, which is the MCP stream, nor hide the shell."""
    (tmp_path / cwd).mkdir()
    (tmp_path / "alt" / cwd).mkdir(parents=True)
    env = {
        "CDPATH": str(tmp_path / "alt"),
        "OLDPWD": str(tmp_path / "alt"),
        "PATH": "/nonexistent",
    }
    # its own command needs no PATH, and it still gets the CDPATH it was given
    script = 'pwd; echo "$CDPATH"'
    server = MCPServerConfigStdio(
        name="x", command="/bin/sh", args=["-c", script], cwd=cwd
    )
    assert _run_bound(server, start=tmp_path, env=env).splitlines() == [
        str(tmp_path / cwd),
        str(tmp_path / "alt"),
    ]


@pytest.mark.parametrize(
    "url",
    ["http://x/mcp?key=a&b=${K}", "http://x/mcp#key", "http://x/mcp?key=a#b?c"],
)
def test_policy_allows_a_url_with_a_query_or_fragment(url: str) -> None:
    """The CLI blocks the server if its entry has either."""
    server = MCPServerConfigHTTP(type="http", name="x", url=url)
    policy = tomllib.loads(grok_policy_toml([server]))
    assert policy["allowed_mcp_servers"] == [{"server_url": "http://x/mcp"}]
    # which the server itself keeps
    assert _config(mcp_servers=[server])["mcp_servers"]["x"]["url"] == url


def test_command_starts_a_session() -> None:
    cmd = _command()
    assert cmd[0] == "/opt/grok"
    assert cmd[cmd.index("--prompt-file") + 1] == "/tmp/g/prompt.txt"
    assert cmd[cmd.index("--output-format") + 1] == "streaming-json"
    assert cmd[cmd.index("--session-id") + 1] == SESSION
    assert "--resume" not in cmd
    assert {
        "--no-subagents",
        "--no-memory",
        "--no-auto-update",
        "--disable-web-search",
        "--always-approve",
        "--trust",
    } <= set(cmd)
    assert int(cmd[cmd.index("--background-shell-timeout") + 1]) > 0
    assert not any(arg.startswith("--rules") for arg in cmd)


def test_command_resumes_a_session() -> None:
    cmd = _command(resume=True)
    assert cmd[cmd.index("--resume") + 1] == SESSION
    assert "--session-id" not in cmd


def test_command_keeps_a_system_prompt_that_looks_like_a_flag() -> None:
    assert _command(system_prompt="--version\n'x'")[-1] == "--rules=--version\n'x'"


def test_command_maps_model_facing_tool_names() -> None:
    cmd = _command(disallowed_tools=["Shell", "Read", "Glob"])
    assert (
        cmd[cmd.index("--disallowed-tools") + 1]
        == "SwitchMode,Shell,read_file,glob_tool_call"
    )


def test_environment_isolates_state_and_holds_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "real-host-key")
    env = grok_environment(
        directory="/tmp/g",
        env={
            "CUSTOM": "value",
            "GROK_HOME": "/root/.grok",
            "GROK_AGENT_HOST_RUNTIME_DIR": "/root/.grok/runtime",
            "GROK_DISABLE_AUTOUPDATER": "0",
            "GROK_GOAL": "1",
            "GROK_CURSOR_PROJECT_POLICY": "true",
            BRIDGE_KEY_ENV: "real-key",
        },
    )
    assert "real-host-key" not in env.values()
    assert (
        env.items()
        >= {
            "CUSTOM": "value",
            "GROK_HOME": "/tmp/g/home",
            "GROK_AGENT_HOST_RUNTIME_DIR": "/tmp/g/runtime",
            "GROK_DISABLE_AUTOUPDATER": "1",
            "GROK_CURSOR_PROJECT_POLICY": "0",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            BRIDGE_KEY_ENV: "sk-none",
        }.items()
    )


def test_environment_keeps_the_sandbox_image_from_undoing_the_config() -> None:
    """These variables outrank the config files, and the image may set them."""
    env = grok_environment(directory="/tmp/g", env=None)
    for name in ("GOAL", "SUBAGENTS", "MEMORY", "WORKFLOWS", "WEB_FETCH", "LSP_TOOLS"):
        assert env[f"GROK_{name}"] == "0"
    for harness in ("CLAUDE", "CURSOR", "CODEX"):
        for source in ("SKILLS", "RULES", "AGENTS", "MCPS", "HOOKS", "SESSIONS"):
            assert env[f"GROK_{harness}_{source}_ENABLED"] == "0"
    assert env["GROK_CURSOR_PROJECT_POLICY"] == "0"
    # without this the CLI deletes the policy files
    assert env["GROK_MANAGED_CONFIG"] == "0"
    assert env["GROK_CONFIG"] == env["GROK_CONFIG_PATH"] == env["GROK_AGENT"] == ""
    assert env["GROK_SESSION_SUMMARY_MODEL"] == "bridge"
    assert (env["GROK_SANDBOX"], env["GROK_WRITE_FILE"]) == ("off", "1")


def _end(stop_reason: str = "end_turn", session: str = SESSION, extra: str = "") -> str:
    return f'{{"type":"end","stopReason":"{stop_reason}","sessionId":"{session}"{extra}}}\n'


@pytest.mark.parametrize("stop_reason", ["end_turn", "refusal", "max_tokens"])
def test_completed_turn_is_not_an_error(stop_reason: str) -> None:
    stdout = '{"type":"text","data":"hi"}\nnot json\n[1]\n' + _end(stop_reason)
    assert grok_result_error(stdout, SESSION) is None


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("", "without reporting the end"),
        ('{"type":"text","data":"hi"}\n', "without reporting the end"),
        ('{"type":"error","message":"HTTP 400"}\n', "HTTP 400"),
        ('{"type":"error","message":"HTTP 400"}\n' + _end(), "HTTP 400"),
        ('{"type":"error"}\n', "reported an error"),
        (_end("cancelled"), "stopped early (cancelled)"),
        (_end("max_turns", extra=',"error":"limit"'), "(max_turns): limit"),
        (_end(session="other"), "ran session other"),
        # text that quotes an event is not one
        ('{"type":"text","data":"{\\"type\\":\\"end\\"}"}\n', "without reporting"),
    ],
)
def test_incomplete_turn_is_an_error(stdout: str, expected: str) -> None:
    error = grok_result_error(stdout, SESSION)
    assert error is not None and expected in error.message
    # only the CLI's own error event can be a reply that was cut off
    assert error.reported == ('"type":"error"' in stdout)


def test_ignored_disallowed_tools_reads_only_the_cli_warning() -> None:
    one = 'warning: --disallowed-tools "Bogus" names no tool, so it removes nothing'
    two = (
        'warning: --disallowed-tools "Bogus", "Nope" name no tool, so they '
        "remove nothing"
    )
    assert ignored_disallowed_tools(f"other line\n{one}\n") == ["Bogus"]
    assert ignored_disallowed_tools(two) == ["Bogus", "Nope"]
    assert ignored_disallowed_tools('"x" is a tool that removes nothing\n') == []
    # not the caller's entry, so a release without the tool still runs
    assert ignored_disallowed_tools(one.replace("Bogus", "SwitchMode")) == []


_HTTP = MCPServerConfigHTTP(type="http", name="x", url="http://x")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"version": "1.8.0"}, "requires 2.0.0"),
        ({"version": "newest"}, "Invalid Grok Build version"),
        ({"attempts": 0}, "attempts must be at least 1"),
        ({"max_context_size": 0}, "max_context_size must be positive"),
        (
            {"mcp_servers": [_HTTP.model_copy(update={"tools": ["a"]})]},
            "cannot limit MCP server 'x'",
        ),
        (
            {"mcp_servers": [_HTTP.model_copy(update={"name": "a.b"})]},
            "cannot use MCP server name 'a.b'",
        ),
        (
            {
                "mcp_servers": [_HTTP.model_copy(update={"name": "tools"})],
                "bridged_tools": [lookup()],
            },
            "Duplicate MCP server names for grok_build\\(\\): tools",
        ),
        (
            {"bridged_tools": [BridgedToolsSpec(name="a b", tools=[lookup()])]},
            "cannot use MCP server name 'a b'",
        ),
    ],
)
def test_bad_options_fail_at_construction(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        grok_build(**kwargs)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:hunter2@host/mcp",
        "https://hunter2@host/mcp",
        "https://:hunter2@host/mcp",
        "https://user:hunter2@host@host/mcp",
        "https://${USER}:${HUNTER:-hunter2/x}@host/mcp",
        # the CLI's URL parser reads these as the first one
        "https:/user:hunter2@host/mcp",
        "https:\\\\user:hunter2@host/mcp",
        "https://user:hunter2@[bad/mcp",
    ],
)
def test_a_url_with_credentials_is_an_error(url: str) -> None:
    """The CLI refuses to connect to one, and only its own log would say so."""
    server = MCPServerConfigHTTP(type="http", name="vault", url=url)
    with pytest.raises(ValueError, match="MCP server 'vault'.*username") as error:
        grok_build(mcp_servers=[server])
    assert "headers" in str(error.value) and "bridged_tools" in str(error.value)
    assert "hunter2" not in str(error.value) and "host" not in str(error.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://host/@scope/mcp",
        "http://host?user=a:b@c",
        "http://host/mcp#a@b",
        "http://${HOST}:${PORT:-80}/a@b",
        "${BASE_URL}/a@b",
    ],
)
def test_an_at_sign_elsewhere_in_a_url_is_allowed(url: str) -> None:
    grok_build(mcp_servers=[MCPServerConfigHTTP(type="http", name="x", url=url)])


def test_unsupported_mcp_config_type_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unsupported MCP server config type"):
        grok_build(mcp_servers=[MCPServerConfig(type="http", name="x")])


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        IsADirectoryError(),
        OutputLimitExceededError("100 MiB", None),
    ],
)
async def test_an_unreadable_policy_file_is_only_a_warning(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """The agent can replace the file with anything, after it has answered."""
    # the package's own name for the module is the function in it
    module = importlib.import_module("inspect_swe._grok_build.grok_build")
    warnings: list[str] = []
    monkeypatch.setattr(module, "warn_once", lambda _, text: warnings.append(text))

    class Sandbox:
        async def read_file(self, path: str, user: str | None) -> str:
            raise error

    await module._check_requirements_kept(Sandbox(), "/r", "expected", None)
    [warning] = warnings
    assert "requirements.toml was changed or removed" in warning

"""Unit tests for the Kimi Code agent binary source and config helpers."""

import json
import re
import subprocess
import sys
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, create_autospec, patch
from uuid import uuid4

import anyio
import pytest
from inspect_ai.agent import AgentAttempts, AgentState
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelInfo,
    ModelOutput,
)
from inspect_ai.scorer import Score
from inspect_ai.tool import (
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Skill,
    ToolCall,
    ToolChoice,
    ToolInfo,
)
from inspect_ai.util import (
    ExecRemoteAwaitableOptions,
    ExecResult,
    SandboxEnvironment,
    Store,
    store,
)
from inspect_ai.util._store import init_subtask_store
from inspect_swe import kimi_code
from inspect_swe._kimi_code import agentbinary
from inspect_swe._kimi_code.kimi_code import (
    _COMPACTION_INSTRUCTION_MARKER,
    _COMPACTION_INSTRUCTION_PREAMBLE,
    _config_toml,
    _dedupe_tool_call_ids,
    _mcp_json,
    _resolve_max_context_size,
    _resolve_model,
    _strip_repeat_reminders,
    kimi_classifier,
)
from inspect_swe._util.agentcontext import is_legacy_str_filter as _is_legacy_str_filter

from tests.conftest import skip_if_github_action

_LATEST_JSON = json.dumps({"schemaVersion": 1, "version": "0.21.1"})
_MANIFEST_JSON = json.dumps(
    {
        "version": "0.21.1",
        "platforms": {
            "linux-x64": {"filename": "kimi-code-linux-x64", "checksum": "aa" * 32},
            "linux-arm64": {"filename": "kimi-code-linux-arm64", "checksum": "bb" * 32},
        },
    }
)
_KIMI_CODE_MODULE = import_module("inspect_swe._kimi_code.kimi_code")
_SAVED_ID = "session_18e430c0-c8b0-4370-bc9b-dc088173df61"


def _journal(home: str, session_id: str) -> str:
    return f"{home}/sessions/wd_workspace_fixture/{session_id}/agents/main/wire.jsonl"


class KimiSandbox:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.session_roots: dict[str, str] = {}
        self.launches: list[tuple[list[str], str]] = []
        self.launch_envs: list[dict[str, str]] = []
        self.lookup_error = False
        self.user: str | None = None
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []

    async def exec(self, cmd: list[str], **_kwargs: Any) -> ExecResult[str]:
        assert _kwargs.get("user") == self.user
        if cmd[0] == "ln":
            self.session_roots[cmd[-1]] = cmd[-2]
            return ExecResult(True, 0, "", "")
        if cmd == ["bash", "-c", 'echo "$HOME"']:
            return ExecResult(True, 0, "/root\n", "")
        if cmd[:2] == ["sh", "-ec"]:
            return ExecResult(True, 0, "", "")
        if cmd[0] == "sh":
            if self.lookup_error:
                return ExecResult(False, 1, "", "Permission denied")
            directory = cmd[4]
            pattern = cmd[cmd.index("-path") + 1]
            paths = [
                path
                for path in self.files
                if path.startswith(f"{directory}/") and fnmatchcase(path, pattern)
            ]
            return ExecResult(True, 0, "\n".join(paths), "")
        if cmd[:2] == ["test", "-f"]:
            exists = cmd[2] in self.files
            return ExecResult(exists, 0 if exists else 1, "", "")
        assert cmd[:2] == ["mkdir", "-p"]
        return ExecResult(True, 0, "", "")

    async def read_file(self, path: str, *, user: str | None = None) -> str:
        assert user == self.user
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def write_file(
        self, path: str, contents: str, *, user: str | None = None
    ) -> None:
        assert user == self.user
        self.files[path] = contents

    async def exec_remote(
        self, cmd: list[str], options: ExecRemoteAwaitableOptions, *, stream: bool
    ) -> ExecResult[str]:
        assert not stream
        assert options.user == self.user
        assert options.env is not None
        launch_home = options.env["KIMI_CODE_HOME"]
        home = str(
            PurePosixPath(
                self.session_roots.get(
                    f"{launch_home}/sessions", f"{launch_home}/sessions"
                )
            ).parent
        )
        self.launches.append((cmd, home))
        self.launch_envs.append(dict(options.env))
        if "--session" not in cmd:
            journal = _journal(home, f"session_{uuid4()}")
            self.files[journal] = "Native journal"
            self.files[str(PurePosixPath(journal).parents[2] / "state.json")] = "{}"
        return ExecResult(True, 0, "Fixture answer", "")


@pytest.fixture
def kimi_sandbox(monkeypatch: pytest.MonkeyPatch) -> KimiSandbox:
    init_subtask_store(Store())
    sandbox = KimiSandbox()

    @asynccontextmanager
    async def bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            state=state,
            port=kwargs["port"],
            mcp_server_configs=sandbox.mcp_server_configs,
        )

    monkeypatch.setattr(_KIMI_CODE_MODULE, "sandbox_env", lambda _: sandbox)
    monkeypatch.setattr(_KIMI_CODE_MODULE, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(
        _KIMI_CODE_MODULE, "_resolve_model", Mock(return_value=Mock(spec=Model))
    )
    monkeypatch.setattr(
        _KIMI_CODE_MODULE,
        "ensure_agent_binary_installed",
        AsyncMock(return_value="/bin/kimi"),
    )
    return sandbox


def _kimi_turn(follow_up: bool = False) -> AgentState:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content="Bridge transcript" if follow_up else "Caller rules"),
        ChatMessageUser(content="First task"),
    ]
    if follow_up:
        messages.extend(
            [
                ChatMessageAssistant(content="First answer"),
                ChatMessageUser(content="Next task"),
            ]
        )
    return AgentState(messages=messages)


async def test_kimi_isolates_one_agent_across_stores(kimi_sandbox: KimiSandbox) -> None:
    agent = kimi_code(cwd="/workspace", max_context_size=2000)
    sessions = []
    for sample in (Store(), Store()):
        init_subtask_store(sample)
        before = set(kimi_sandbox.files)
        await agent(_kimi_turn())
        [path] = [
            p for p in kimi_sandbox.files.keys() - before if p.endswith("/wire.jsonl")
        ]
        sessions.append((sample, PurePosixPath(path).parents[2].name))

    assert sessions[0][1] != sessions[1][1]
    for sample, sid in [*sessions, deepcopy(sessions[0])]:
        init_subtask_store(sample)
        await agent(_kimi_turn(follow_up=True))
        assert kimi_sandbox.launches[-1][0][-3:-1] == ["--session", sid]


async def test_kimi_applies_explicit_resume_in_each_store(
    kimi_sandbox: KimiSandbox,
) -> None:
    home = "/workspace/kimi"
    await kimi_code(cwd="/workspace", home_dir=home, max_context_size=2000)(
        _kimi_turn()
    )
    [journal] = [p for p in kimi_sandbox.files if p.endswith("/wire.jsonl")]
    sid = PurePosixPath(journal).parents[2].name
    agent = kimi_code(
        cwd="/workspace", home_dir=home, resume_session_id=sid, max_context_size=2000
    )
    await agent(_kimi_turn())
    assert kimi_sandbox.launches[-1][0][-3:-1] == ["--session", sid]
    parent = store()
    init_subtask_store(deepcopy(parent))
    await agent(_kimi_turn())
    assert "--session" not in kimi_sandbox.launches[-1][0]
    init_subtask_store(parent)
    await agent(_kimi_turn(follow_up=True))
    assert kimi_sandbox.launches[-1][0][-3:-1] == ["--session", sid]
    init_subtask_store(Store())
    await agent(_kimi_turn())
    assert kimi_sandbox.launches[-1][0][-3:-1] == ["--session", sid]


async def test_kimi_failed_fresh_launch_preserves_owner(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = kimi_code(cwd="/workspace", max_context_size=2000)
    await agent(_kimi_turn())
    [journal] = [p for p in kimi_sandbox.files if p.endswith("/wire.jsonl")]
    sid = PurePosixPath(journal).parents[2].name
    failed = ExecResult(False, 1, "", "Launch failed")
    with monkeypatch.context() as patch:
        patch.setattr(kimi_sandbox, "exec_remote", AsyncMock(return_value=failed))
        with pytest.raises(RuntimeError, match="Launch failed"):
            await agent(_kimi_turn())
    await agent(_kimi_turn(follow_up=True))
    assert kimi_sandbox.launches[-1][0][-3:-1] == ["--session", sid]


async def test_kimi_default_homes_isolate_bridge_config(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = AsyncMock()
    monkeypatch.setattr(_KIMI_CODE_MODULE, "install_skills", install)
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    for _ in range(2):
        await kimi_code(cwd="/workspace", max_context_size=2000, skills=[skill])(
            _kimi_turn()
        )

    (_, alice), (_, ben) = kimi_sandbox.launches
    assert alice != ben
    assert all(
        PurePosixPath(home).match("/root/.kimi-code/inspect-*") for home in (alice, ben)
    )
    assert "http://localhost:3001/v1" in kimi_sandbox.files[f"{alice}/config.toml"]
    assert "http://localhost:3002/v1" in kimi_sandbox.files[f"{ben}/config.toml"]
    for home, call in zip((alice, ben), install.await_args_list, strict=True):
        assert f"{home}/mcp.json" in kimi_sandbox.files
        assert call.args[-1] == f"{home}/skills"


async def test_kimi_keeps_one_launch_home_for_an_empty_profile(
    kimi_sandbox: KimiSandbox,
) -> None:
    env = {"KIMI_CODE_HOME": "existing kimi"}
    agent = kimi_code(cwd="/workspace", env=env, max_context_size=2000)
    await agent(_kimi_turn())
    await agent(_kimi_turn(follow_up=True))
    [journal] = [path for path in kimi_sandbox.files if path.endswith("/wire.jsonl")]
    sid = PurePosixPath(journal).parents[2].name
    await kimi_code(
        cwd="/workspace", env=env, resume_session_id=sid, max_context_size=2000
    )(_kimi_turn())
    home = "/workspace/existing kimi"
    assert [e["KIMI_CODE_HOME"] for e in kimi_sandbox.launch_envs] == [
        f"{home}/inspect"
    ] * 3
    assert f"{home}/config.toml" not in kimi_sandbox.files
    assert (
        "http://localhost:3003/v1" in kimi_sandbox.files[f"{home}/inspect/config.toml"]
    )


async def test_kimi_uses_the_agent_user_for_setup_and_resume(
    kimi_sandbox: KimiSandbox,
) -> None:
    kimi_sandbox.user = "worker"
    agent = kimi_code(
        cwd="/workspace",
        user="worker",
        home_dir="/home/worker/kimi",
        max_context_size=2000,
    )
    await agent(_kimi_turn())
    await agent(_kimi_turn(follow_up=True))
    assert len(kimi_sandbox.launches) == 2


@pytest.mark.parametrize("after_setup", [False, True])
async def test_kimi_checks_launch_limits(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch, after_setup: bool
) -> None:
    stop = RuntimeError("launch blocked")
    check = Mock(side_effect=[None, stop] if after_setup else [stop])
    monkeypatch.setattr(_KIMI_CODE_MODULE, "check_agent_launch_limits", check)
    with pytest.raises(RuntimeError, match="launch blocked"):
        await kimi_code(cwd="/workspace", max_context_size=2000)(_kimi_turn())
    assert bool(kimi_sandbox.files) == after_setup
    assert not kimi_sandbox.launches


def test_kimi_rejects_invalid_attachment() -> None:
    with pytest.raises(ValueError, match="valid native session ID"):
        kimi_code(resume_session_id="../other")
    with pytest.raises(ValueError, match="headless mode"):
        kimi_code(centaur=True, resume_session_id=_SAVED_ID)


@pytest.fixture
def local_sandbox() -> SandboxEnvironment:
    async def exec_local(cmd: list[str], *, user: str | None) -> ExecResult[str]:
        result = subprocess.run(cmd, text=True, capture_output=True, check=False)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.side_effect = exec_local
    return cast(SandboxEnvironment, sandbox)


async def test_kimi_checks_the_native_journal(
    tmp_path: Path, local_sandbox: SandboxEnvironment
) -> None:
    sandbox = local_sandbox
    home = str(tmp_path)
    journal = Path(_journal(home, _SAVED_ID))
    journal.parent.mkdir(parents=True)
    journal.touch()
    (journal.parents[2] / "state.json").touch()
    for path in (
        journal.parents[2] / "agents/child/wire.jsonl",
        tmp_path / "elsewhere" / _SAVED_ID / "agents/main/wire.jsonl",
        Path(_journal(home, "session_other")),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    duplicate = tmp_path / "sessions/other" / _SAVED_ID / "agents/main/wire.jsonl"
    duplicate.mkdir(parents=True)
    await _KIMI_CODE_MODULE._require_session(sandbox, home, _SAVED_ID, None)
    duplicate.rmdir()
    duplicate.touch()
    with pytest.raises(RuntimeError, match="ambiguous"):
        await _KIMI_CODE_MODULE._require_session(sandbox, home, _SAVED_ID, None)


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("selector", ["HOME", "KIMI_CODE_HOME"])
async def test_kimi_installs_skills_outside_the_selected_profile(
    tmp_path: Path,
    kimi_sandbox: KimiSandbox,
    local_sandbox: SandboxEnvironment,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
) -> None:
    home = tmp_path / ".kimi-code"
    caller = home / "skills" / "caller" / "SKILL.md"
    caller.parent.mkdir(parents=True)
    caller.write_text("Caller skill")
    # A profile skill named like a supplied one: main's install replaced it.
    same = home / "skills" / "example" / "SKILL.md"
    same.parent.mkdir()
    same.write_text("Caller example")

    def write_file(file: str, contents: str, *, user: str | None = None) -> None:
        path = Path(file)
        assert path.is_relative_to(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    async def launch(
        *, options: ExecRemoteAwaitableOptions, **kwargs: Any
    ) -> ExecResult[str]:
        assert options.env is not None
        launch_home = options.env["KIMI_CODE_HOME"]
        write_file(_journal(launch_home, f"session_{uuid4()}"), "Native journal")
        return ExecResult(True, 0, "Fixture answer", "")

    monkeypatch.setattr(_KIMI_CODE_MODULE, "sandbox_env", lambda _: local_sandbox)
    monkeypatch.setattr(local_sandbox, "write_file", AsyncMock(side_effect=write_file))
    monkeypatch.setattr(
        local_sandbox, "read_file", AsyncMock(side_effect=FileNotFoundError)
    )
    monkeypatch.setattr(local_sandbox, "exec_remote", AsyncMock(side_effect=launch))
    env = {"HOME": str(tmp_path)}
    if selector == "KIMI_CODE_HOME":
        env[selector] = str(home)
    agent = kimi_code(
        cwd=str(tmp_path),
        env=env,
        max_context_size=2000,
        skills=[Skill(name="example", description="Example", instructions="Use tabs.")],
    )
    # The second launch relinks the profile over the first launch's install.
    for _ in range(2):
        await agent(_kimi_turn())

    launch_dir = next(home.glob("inspect*"))
    skills = launch_dir / "skills"
    assert (skills / "caller").resolve() == caller.parent
    assert not (skills / "example").is_symlink()
    assert "Use tabs." in (skills / "example" / "SKILL.md").read_text()
    assert sorted((home / "skills").iterdir()) == [caller.parent, same.parent]
    assert [path.name for path in same.parent.iterdir()] == ["SKILL.md"]
    assert caller.read_text() == "Caller skill"
    assert same.read_text() == "Caller example"
    config = tomllib.loads((launch_dir / "config.toml").read_text())
    assert config["extra_skill_dirs"] == [str(skills)]


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
async def test_kimi_links_sessions_from_an_empty_home(
    tmp_path: Path, local_sandbox: SandboxEnvironment
) -> None:
    launch = tmp_path / "inspect"
    await _KIMI_CODE_MODULE._link_profile(
        local_sandbox, str(tmp_path), str(launch), None, link_sessions=True
    )
    assert list(launch.iterdir()) == [launch / "sessions"]

    # An empty skills/ must not leave links to profile entries that do not exist.
    (tmp_path / "skills").mkdir()
    await _KIMI_CODE_MODULE._link_profile(
        local_sandbox, str(tmp_path), str(launch), None, link_sessions=True
    )
    assert (launch / "sessions").is_symlink()
    assert (launch / "sessions").samefile(tmp_path / "sessions")
    assert sorted(path.name for path in launch.iterdir()) == ["sessions", "skills"]
    assert list((launch / "skills").iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
async def test_kimi_links_the_selected_profile(
    tmp_path: Path, local_sandbox: SandboxEnvironment
) -> None:
    sandbox = local_sandbox
    home = str(tmp_path)
    launch = tmp_path / "inspect"
    directories = ("hooks", "agents", "workspace-trust")
    for directory in directories:
        (tmp_path / directory).mkdir()
    for skill in ("caller", "example"):
        (tmp_path / "skills" / skill).mkdir(parents=True)
    (tmp_path / "AGENTS.md").write_text("Profile rules")
    (tmp_path / "SYSTEM.md").write_text("Profile system prompt")
    await _KIMI_CODE_MODULE._link_profile(
        sandbox, home, str(launch), None, link_sessions=False
    )
    assert not (launch / "sessions").is_symlink()
    for entry in (*directories, "AGENTS.md", "SYSTEM.md"):
        assert (launch / entry).resolve() == tmp_path / entry
    assert not (launch / "skills").is_symlink()
    for skill in ("caller", "example"):
        assert (launch / "skills" / skill).resolve() == tmp_path / "skills" / skill

    # A supplied skill replaces the link to a profile skill of the same name.
    await _KIMI_CODE_MODULE._link_profile(
        sandbox,
        home,
        str(launch),
        None,
        link_sessions=False,
        supplied_skills=["example"],
    )
    assert sorted(path.name for path in (launch / "skills").iterdir()) == ["caller"]
    assert (tmp_path / "skills" / "example").is_dir()
    # A later agent sharing the home without that skill sees the profile's again.
    (launch / "skills" / "example").mkdir()
    await _KIMI_CODE_MODULE._link_profile(
        sandbox, home, str(launch), None, link_sessions=False
    )
    example = launch / "skills" / "example"
    assert example.resolve() == tmp_path / "skills" / "example"

    (launch / "sessions").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Cannot link Kimi sessions"):
        await _KIMI_CODE_MODULE._link_profile(
            sandbox, home, str(launch), None, link_sessions=True
        )
    (launch / "hooks").unlink()
    (launch / "hooks").mkdir()
    with pytest.raises(RuntimeError, match="Cannot link Kimi profile"):
        await _KIMI_CODE_MODULE._link_profile(
            sandbox, home, str(launch), None, link_sessions=False
        )


async def test_kimi_requires_one_new_journal(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup = AsyncMock(side_effect=[set(), {"first", "second"}])
    monkeypatch.setattr(_KIMI_CODE_MODULE, "_session_journals", lookup)
    with pytest.raises(RuntimeError, match="Cannot identify Kimi"):
        await kimi_code(cwd="/workspace", max_context_size=2000)(_kimi_turn())


async def test_kimi_follow_up_selects_the_owned_journal(
    kimi_sandbox: KimiSandbox,
) -> None:
    agent = kimi_code(cwd="/workspace", max_context_size=2000)
    await agent(_kimi_turn())
    (journal,) = [file for file in kimi_sandbox.files if file.endswith("/wire.jsonl")]
    owned = PurePosixPath(journal).parents[2].name
    _, home = kimi_sandbox.launches[0]
    kimi_sandbox.files[_journal(home, _SAVED_ID)] = "Unrelated session"

    await agent(_kimi_turn(follow_up=True))

    cmd, resumed_home = kimi_sandbox.launches[1]
    assert resumed_home == home
    assert cmd[-3:] == ["--session", owned, "--prompt=Next task"]


@pytest.mark.parametrize(
    ("home", "expected"), [("/custom", "/custom"), ("relative", "/workspace/relative")]
)
async def test_kimi_uses_effective_home_for_fresh_and_resumed_state(
    kimi_sandbox: KimiSandbox, home: str, expected: str
) -> None:
    if home:
        kimi_sandbox.files[f"{expected}/.kimi-code/config.toml"] = (
            '[[permission.rules]]\ndecision = "deny"\npattern = "Shell"'
        )
    agent = kimi_code(cwd="/workspace", env={"HOME": home}, max_context_size=2000)
    await agent(_kimi_turn())
    await agent(_kimi_turn(follow_up=True))
    [(_, fresh), (command, resumed)] = kimi_sandbox.launches
    assert resumed == fresh and fresh.startswith(f"{expected}/.kimi-code/")
    if home:
        settings = tomllib.loads(kimi_sandbox.files[f"{fresh}/config.toml"])
        assert {"decision": "deny", "pattern": "Shell"} in settings["permission"][
            "rules"
        ]
    assert "--session" in command
    assert [env["HOME"] for env in kimi_sandbox.launch_envs] == [expected, expected]


async def test_kimi_skips_mcp_settings_that_the_cli_cannot_parse(
    kimi_sandbox: KimiSandbox,
) -> None:
    home = "/workspace/existing kimi"
    path = f"{home}/mcp.json"
    original = '// ignored by Kimi\n{"mcpServers":{"disabled":{"command":"run"}}}'
    kimi_sandbox.files[path] = original
    agent = kimi_code(
        cwd="/workspace",
        env={"KIMI_CODE_HOME": home},
        mcp_servers=[MCPServerConfigStdio(name="bridge", command="serve")],
        max_context_size=2000,
    )
    await agent(_kimi_turn())
    servers = json.loads(kimi_sandbox.files[f"{home}/inspect/mcp.json"])["mcpServers"]
    assert set(servers) == {"bridge"}
    config = tomllib.loads(kimi_sandbox.files[f"{home}/inspect/config.toml"])
    assert config["permission"]["rules"] == [
        {"decision": "allow", "pattern": "mcp__bridge__*"}
    ]
    assert kimi_sandbox.files[path] == original


async def test_kimi_names_broken_profile_config(kimi_sandbox: KimiSandbox) -> None:
    home = "/workspace/existing kimi"
    path = f"{home}/config.toml"
    kimi_sandbox.files[path] = "[invalid"
    agent = kimi_code(
        cwd="/workspace", env={"KIMI_CODE_HOME": home}, max_context_size=2000
    )
    with pytest.raises(RuntimeError, match="config.toml") as error:
        await agent(_kimi_turn())
    assert path in str(error.value)
    assert not kimi_sandbox.launch_envs


@pytest.mark.parametrize("centaur", [False, True])
async def test_kimi_preserves_existing_profile(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch, centaur: bool
) -> None:
    home = "/workspace/existing kimi"
    original = {
        f"{home}/config.toml": """
default_model = "custom"  # user settings
telemetry = true
extra_skill_dirs = ["/existing"]
[[hooks]]
event = "UserPromptSubmit"
command = "touch /tmp/profile-hook"
[[permission.rules]]
decision = "deny"
pattern = "Shell"
[models."custom.model"]
provider = "original"
""",
        f"{home}/mcp.json": json.dumps(
            {
                "mcpServers": {
                    "original": {"command": "run"},
                    "bridge": {"command": "other"},
                }
            }
        ),
    }
    kimi_sandbox.files.update(original)
    run_centaur = AsyncMock()
    monkeypatch.setattr(_KIMI_CODE_MODULE, "_run_kimi_code_centaur", run_centaur)
    agent = kimi_code(
        cwd="/workspace",
        env={"KIMI_CODE_HOME": "existing kimi", "KIMI_MCP_STARTUP_WAIT_MS": "15000"},
        disallowed_tools=["WebFetch"],
        mcp_servers=[MCPServerConfigStdio(name="bridge", command="serve")],
        max_context_size=2000,
        centaur=centaur,
    )
    await agent(_kimi_turn())
    if centaur:
        env = run_centaur.call_args.kwargs["agent_env"]
    else:
        await agent(_kimi_turn(follow_up=True))
        env = kimi_sandbox.launch_envs[-1]
    assert all(
        kimi_sandbox.files[path] == contents for path, contents in original.items()
    )
    assert env["KIMI_MCP_STARTUP_WAIT_MS"] == "15000"
    launch = env["KIMI_CODE_HOME"]
    assert kimi_sandbox.session_roots[f"{launch}/sessions"] == f"{home}/sessions"
    assert all(item["KIMI_CODE_HOME"] == launch for item in kimi_sandbox.launch_envs)
    config = tomllib.loads(kimi_sandbox.files[f"{launch}/config.toml"])
    assert config["default_model"] == "bridge" and not config["telemetry"]
    assert config["providers"]["bridge"]["base_url"].startswith("http://localhost:")
    assert config["models"]["custom.model"] == {"provider": "original"}
    assert config["hooks"] == [
        {"event": "UserPromptSubmit", "command": "touch /tmp/profile-hook"}
    ]
    assert config["extra_skill_dirs"] == ["/existing"]
    assert config["permission"]["rules"] == [
        {"decision": "deny", "pattern": "Shell"},
        {"decision": "allow", "pattern": "mcp__bridge__*"},
        {"decision": "deny", "pattern": "WebFetch"},
    ]
    servers = json.loads(kimi_sandbox.files[f"{launch}/mcp.json"])["mcpServers"]
    assert servers["original"] == {"command": "run"}
    assert servers["bridge"]["command"] == "serve"


@pytest.mark.parametrize("case", ["unowned", "deleted", "explicit"])
async def test_kimi_refuses_a_missing_session_before_install(
    kimi_sandbox: KimiSandbox, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = kimi_code(
        cwd="/workspace",
        max_context_size=2000,
        resume_session_id=_SAVED_ID if case == "explicit" else None,
    )
    match = (
        "no owned session ID"
        if case == "unowned"
        else f"session {_SAVED_ID} is missing"
    )
    kimi_sandbox.lookup_error = case == "unowned"
    if case == "deleted":
        await agent(_kimi_turn())
        (journal,) = [
            file for file in kimi_sandbox.files if file.endswith("/wire.jsonl")
        ]
        del kimi_sandbox.files[journal]
        match = f"session {PurePosixPath(journal).parents[2].name} is missing"

    launch_count = len(kimi_sandbox.launches)
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(_KIMI_CODE_MODULE, "ensure_agent_binary_installed", install)
    with pytest.raises(RuntimeError, match=match):
        await agent(_kimi_turn(follow_up=case != "explicit"))
    install.assert_not_awaited()
    assert len(kimi_sandbox.launches) == launch_count


async def test_kimi_reattaches_to_a_saved_home(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = "/workspace/kimi state"
    journal = _journal(home, _SAVED_ID)
    kimi_sandbox.files[journal] = "Saved journal"
    kimi_sandbox.files[str(PurePosixPath(journal).parents[2] / "state.json")] = "{}"
    agent = kimi_code(
        cwd="/workspace",
        home_dir=home,
        resume_session_id=_SAVED_ID,
        max_context_size=2000,
    )
    with monkeypatch.context() as patch:
        patch.setattr(kimi_sandbox, "write_file", AsyncMock(side_effect=TimeoutError))
        with pytest.raises(TimeoutError):
            await agent(_kimi_turn())
    await agent(_kimi_turn())

    [(cmd, resumed_home)] = kimi_sandbox.launches
    assert resumed_home == home
    assert "--agent-file" not in cmd
    assert cmd[-3:] == ["--session", _SAVED_ID, "--prompt=First task"]

    await agent(_kimi_turn())
    assert "--session" not in kimi_sandbox.launches[-1][0]
    (fresh_id,) = [
        PurePosixPath(path).parents[2].name
        for path in kimi_sandbox.files
        if path.endswith("/wire.jsonl") and path != journal
    ]
    await agent(_kimi_turn(follow_up=True))
    assert kimi_sandbox.launches[-1][0][-3:] == [
        "--session",
        fresh_id,
        "--prompt=Next task",
    ]


@pytest.mark.parametrize(
    ("home_dir", "env", "expected"),
    [
        pytest.param(None, None, "/root/.kimi-code", id="default"),
        pytest.param("/custom", None, "/custom", id="home-dir"),
        pytest.param("/custom", {"KIMI_CODE_HOME": "/override"}, "/override", id="env"),
    ],
)
async def test_kimi_centaur_uses_the_native_home(
    kimi_sandbox: KimiSandbox,
    monkeypatch: pytest.MonkeyPatch,
    home_dir: str | None,
    env: dict[str, str] | None,
    expected: str,
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(_KIMI_CODE_MODULE, "_run_kimi_code_centaur", run_centaur)
    agent = kimi_code(
        cwd="/workspace",
        centaur=True,
        home_dir=home_dir,
        env=env,
        max_context_size=2000,
    )
    await agent(_kimi_turn())
    await agent(_kimi_turn(follow_up=True))
    assert run_centaur.await_count == 2
    assert (
        run_centaur.call_args.kwargs["agent_env"]["KIMI_CODE_HOME"]
        == f"{expected}/inspect"
    )


async def test_kimi_refuses_a_journal_without_session_state(
    kimi_sandbox: KimiSandbox,
) -> None:
    agent = kimi_code(cwd="/workspace", max_context_size=2000)
    await agent(_kimi_turn())
    (state_file,) = [
        file for file in kimi_sandbox.files if file.endswith("/state.json")
    ]
    del kimi_sandbox.files[state_file]

    with pytest.raises(RuntimeError, match="session .* is missing"):
        await agent(_kimi_turn(follow_up=True))
    assert len(kimi_sandbox.launches) == 1


async def test_kimi_refuses_state_removed_during_setup(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = kimi_code(cwd="/workspace", max_context_size=2000)
    await agent(_kimi_turn())
    (state_file,) = [
        path for path in kimi_sandbox.files if path.endswith("/state.json")
    ]
    write_file = kimi_sandbox.write_file

    async def write_and_remove(
        file: str, contents: str, *, user: str | None = None
    ) -> None:
        await write_file(file, contents, user=user)
        if file.endswith("/config.toml"):
            kimi_sandbox.files.pop(state_file, None)

    monkeypatch.setattr(kimi_sandbox, "write_file", write_and_remove)
    with pytest.raises(RuntimeError, match="Cannot resume Kimi: session .* is missing"):
        await agent(_kimi_turn(follow_up=True))
    assert len(kimi_sandbox.launches) == 1


async def test_kimi_refuses_retry_if_state_disappears_during_mcp_readiness(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    kimi_sandbox.mcp_server_configs = [
        MCPServerConfigHTTP(name="tools", type="http", url="http://localhost:3000")
    ]

    async def wait(*args: Any, **kwargs: Any) -> None:
        if kimi_sandbox.launches:
            (state_file,) = [
                path for path in kimi_sandbox.files if path.endswith("/state.json")
            ]
            del kimi_sandbox.files[state_file]

    monkeypatch.setattr(_KIMI_CODE_MODULE, "wait_for_mcp_endpoints", wait)
    monkeypatch.setattr(
        _KIMI_CODE_MODULE, "score", AsyncMock(return_value=[Score(value=0)])
    )
    agent = kimi_code(
        cwd="/workspace",
        max_context_size=2000,
        attempts=AgentAttempts(2, incorrect_message="Retry"),
    )
    with pytest.raises(RuntimeError, match="Cannot resume Kimi: session .* is missing"):
        await agent(_kimi_turn())
    assert len(kimi_sandbox.launches) == 1


@pytest.mark.parametrize("prefix", ["- ", "--help ", "/workspace/", "?"])
async def test_kimi_preserves_task_prefixes(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    monkeypatch.setattr(
        _KIMI_CODE_MODULE,
        "score",
        AsyncMock(side_effect=[[Score(value=1)], [Score(value=0)]]),
    )
    agent = kimi_code(
        cwd="/workspace",
        max_context_size=2000,
        attempts=AgentAttempts(2, incorrect_message=prefix + "Retry"),
    )
    for follow_up, text in [(False, "First"), (True, "Next")]:
        turn = _kimi_turn(follow_up=follow_up)
        turn.messages[-1] = ChatMessageUser(content=prefix + text)
        await agent(turn)
    assert [cmd[-1] for cmd, _ in kimi_sandbox.launches] == [
        f"--prompt={prefix}{text}" for text in ("First", "Next", "Retry")
    ]


async def test_kimi_binds_profile_on_fresh_calls_only(
    kimi_sandbox: KimiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = AsyncMock(side_effect=[[Score(value=0.0)], [Score(value=1.0)]])
    monkeypatch.setattr(_KIMI_CODE_MODULE, "score", scores)
    agent = kimi_code(
        cwd="/workspace",
        max_context_size=2000,
        system_prompt="Appended rules for ${cwd} and ${base_prompt}",
        attempts=AgentAttempts(2, incorrect_message="Retry task"),
    )

    await agent(_kimi_turn())
    await agent(_kimi_turn())

    [(first, home), (retry, _), (fresh, fresh_home)] = kimi_sandbox.launches
    (journal, _) = [file for file in kimi_sandbox.files if file.endswith("/wire.jsonl")]
    assert retry[-3:] == [
        "--session",
        PurePosixPath(journal).parents[2].name,
        "--prompt=Retry task",
    ]
    assert "--agent-file" not in retry
    assert fresh_home == home
    for cmd in (first, fresh):
        profile = cmd[cmd.index("--agent-file") + 1]
        assert PurePosixPath(profile).parent == PurePosixPath(home, "profiles")
        assert kimi_sandbox.files[profile].endswith(
            "${base_prompt}\n\nCaller rules\n\n"
            "Appended rules for $${role_additional}{cwd} and $${role_additional}{base_prompt}\n"
        )
        assert cmd[-1] == "--prompt=First task"
    assert (
        first[first.index("--agent-file") + 1] != fresh[fresh.index("--agent-file") + 1]
    )


async def test_kimi_preserves_session_lookup_error(kimi_sandbox: KimiSandbox) -> None:
    kimi_sandbox.lookup_error = True
    with pytest.raises(
        RuntimeError,
        match="Cannot resume Kimi: failed to inspect sessions.*Permission denied",
    ):
        await kimi_code(
            cwd="/workspace", max_context_size=2000, resume_session_id=_SAVED_ID
        )(_kimi_turn())
    assert not kimi_sandbox.launches


def test_resolve_version_latest_fetches_pointer_then_manifest() -> None:
    source = agentbinary.kimi_code_binary_source()
    with patch.object(
        agentbinary,
        "download_text_file",
        AsyncMock(side_effect=[_LATEST_JSON, _MANIFEST_JSON]),
    ) as mock_download:
        resolved = anyio.run(source.resolve_version, "latest", "linux-x64")
    assert resolved.version == "0.21.1"
    assert resolved.expected_checksum == "aa" * 32
    assert resolved.download_url == (
        "https://code.kimi.com/kimi-code/binaries/0.21.1/kimi-code-linux-x64"
    )
    assert mock_download.await_count == 2


def test_resolve_version_specific_skips_pointer() -> None:
    source = agentbinary.kimi_code_binary_source()
    with patch.object(
        agentbinary, "download_text_file", AsyncMock(return_value=_MANIFEST_JSON)
    ) as mock_download:
        resolved = anyio.run(source.resolve_version, "0.21.1", "linux-arm64")
    assert resolved.version == "0.21.1"
    assert resolved.expected_checksum == "bb" * 32
    assert resolved.download_url.endswith("/0.21.1/kimi-code-linux-arm64")
    mock_download.assert_awaited_once()


def test_platform_musl_raises() -> None:
    # kimi publishes glibc-only linux builds; musl must fail at resolution time
    for platform in ("linux-x64-musl", "linux-arm64-musl"):
        with pytest.raises(RuntimeError, match="glibc-only"):
            agentbinary._platform_to_kimi_platform(platform)


def test_resolve_version_unknown_platform_raises() -> None:
    source = agentbinary.kimi_code_binary_source()
    # requesting a linux platform absent from a manifest
    manifest_no_linux = json.dumps({"version": "0.21.1", "platforms": {}})
    with patch.object(
        agentbinary, "download_text_file", AsyncMock(return_value=manifest_no_linux)
    ):
        with pytest.raises(RuntimeError, match="No Kimi Code binary"):
            anyio.run(source.resolve_version, "0.21.1", "linux-x64")


def test_config_toml_routes_bridge_and_wires_rules() -> None:
    toml = _config_toml(
        port=3123,
        mcp_servers=[MCPServerConfigStdio(name="engine", command="serve", args=[])],
        disallowed_tools=["WebFetch"],
        extra_skill_dirs=["/root/.kimi-code/skills"],
        model="openai/gpt-5",
        max_context_size=131072,
    )
    parsed = tomllib.loads(toml)
    assert parsed["providers"]["bridge"]["base_url"] == "http://localhost:3123/v1"
    assert parsed["default_model"] == "bridge"
    assert parsed["telemetry"] is False
    assert parsed["extra_skill_dirs"] == ["/root/.kimi-code/skills"]
    assert parsed["permission"]["rules"] == [
        {"pattern": "mcp__engine__*", "decision": "allow"},
        {"pattern": "WebFetch", "decision": "deny"},
    ]
    assert parsed["models"]["bridge"] == {
        "provider": "bridge",
        "model": "openai/gpt-5",
        "max_context_size": 131072,
    }

    # user-supplied strings are escaped rather than breaking the TOML
    toml = _config_toml(
        port=3123,
        mcp_servers=[],
        disallowed_tools=['Web"Fetch\\x'],
        extra_skill_dirs=[],
        model='alias"name',
        max_context_size=8192,
    )
    parsed = tomllib.loads(toml)
    assert parsed["permission"]["rules"][0]["pattern"] == 'Web"Fetch\\x'
    assert parsed["models"]["bridge"]["model"] == 'alias"name'


@pytest.mark.parametrize(
    ("model", "requested_model", "bridge_model"),
    [
        (None, "inspect", "inspect"),
        ("openai/gpt-5", "openai/gpt-5", "inspect/openai/gpt-5"),
    ],
)
def test_resolve_model_matches_bridge_resolution(
    model: str | None, requested_model: str, bridge_model: str
) -> None:
    resolved_model = Mock(spec=Model)
    with patch.object(
        _KIMI_CODE_MODULE,
        "resolve_inspect_model",
        return_value=resolved_model,
    ) as mock_resolve:
        assert _resolve_model(model=model, model_aliases=None) is resolved_model
    mock_resolve.assert_called_once_with(requested_model, None, bridge_model)


def test_explicit_alias_drives_context_size() -> None:
    aliased_model = Mock(spec=Model)
    aliases: dict[str, str | Model] = {"fast": aliased_model}
    with patch.object(
        _KIMI_CODE_MODULE,
        "get_model_info",
        return_value=ModelInfo(context_length=65536),
    ) as mock_get_model_info:
        resolved_model = _resolve_model(model="fast", model_aliases=aliases)
        assert resolved_model is aliased_model
        assert (
            _resolve_max_context_size(model=resolved_model, max_context_size=None)
            == 65536
        )
    mock_get_model_info.assert_called_once_with(aliased_model)


def test_resolve_model_does_not_hide_resolution_errors() -> None:
    with (
        patch.object(
            _KIMI_CODE_MODULE,
            "resolve_inspect_model",
            side_effect=ValueError("unknown model"),
        ),
        pytest.raises(ValueError, match="unknown model"),
    ):
        _resolve_model(model="missing/model", model_aliases=None)


def test_resolve_max_context_size_uses_explicit_override() -> None:
    resolved_model = Mock(spec=Model)
    with patch.object(_KIMI_CODE_MODULE, "get_model_info") as mock_get_model_info:
        assert (
            _resolve_max_context_size(model=resolved_model, max_context_size=4096)
            == 4096
        )
    mock_get_model_info.assert_not_called()


def test_resolve_max_context_size_uses_model_metadata() -> None:
    resolved_model = Mock(spec=Model)
    resolved_model.name = "provider/model"
    with patch.object(
        _KIMI_CODE_MODULE,
        "get_model_info",
        return_value=ModelInfo(context_length=32768),
    ) as mock_get_model_info:
        assert (
            _resolve_max_context_size(model=resolved_model, max_context_size=None)
            == 32768
        )
    mock_get_model_info.assert_called_once_with(resolved_model)


@pytest.mark.parametrize(
    "model_info", [None, ModelInfo(context_length=None), ModelInfo(context_length=0)]
)
def test_resolve_max_context_size_requires_metadata_or_override(
    model_info: ModelInfo | None,
) -> None:
    resolved_model = Mock(spec=Model)
    resolved_model.name = "provider/unknown"
    with (
        patch.object(
            _KIMI_CODE_MODULE,
            "get_model_info",
            return_value=model_info,
        ),
        pytest.raises(ValueError, match="pass max_context_size explicitly"),
    ):
        _resolve_max_context_size(model=resolved_model, max_context_size=None)


@pytest.mark.parametrize("max_context_size", [0, -1])
def test_resolve_max_context_size_rejects_invalid_override(
    max_context_size: int,
) -> None:
    resolved_model = Mock(spec=Model)
    with pytest.raises(ValueError, match="must be a positive integer"):
        _resolve_max_context_size(
            model=resolved_model, max_context_size=max_context_size
        )


def test_mcp_json_empty_shape() -> None:
    assert json.loads(_mcp_json([])) == {"mcpServers": {}}


def test_mcp_json_stdio_shape() -> None:
    parsed = json.loads(
        _mcp_json(
            [
                MCPServerConfigStdio(
                    name="engine",
                    command="serve",
                    args=["--flag"],
                    cwd="/srv/engine",
                    tools=["query", "status"],
                )
            ]
        )
    )
    assert parsed == {
        "mcpServers": {
            "engine": {
                "transport": "stdio",
                "command": "serve",
                "args": ["--flag"],
                "cwd": "/srv/engine",
                "enabledTools": ["query", "status"],
            }
        }
    }


def test_mcp_json_http_shape() -> None:
    # bridged tools arrive as MCPServerConfigHTTP (the bridge's own MCP
    # endpoint); kimi supports remote servers natively via transport http/sse
    parsed = json.loads(
        _mcp_json(
            [
                MCPServerConfigHTTP(
                    name="bridged",
                    type="http",
                    url="http://localhost:3101/mcp/bridged",
                    headers={"Authorization": "Bearer tok"},
                )
            ]
        )
    )
    assert parsed == {
        "mcpServers": {
            "bridged": {
                "transport": "http",
                "url": "http://localhost:3101/mcp/bridged",
                "headers": {"Authorization": "Bearer tok"},
            }
        }
    }


# reminder wordings by kimi-code era (rewritten in 0.23.4) and escalation tier
_REMINDERS_STRIPPED = [
    # >= 0.23.4, tiers 1-2
    "<system-reminder>\nThe same tool call has been repeated several times in a "
    "row. Before your next call, write one sentence stating what new information "
    "you expect it to produce.\n</system-reminder>",
    "<system-reminder>\nThe same tool call has now been issued 5 times in a row. "
    "Choose exactly one of the following and state your choice before acting.\n"
    "</system-reminder>",
    # < 0.23.4, tiers 1-2
    "<system-reminder>\nYou are repeating the exact same tool call with identical "
    "parameters. Please carefully analyze the previous result.\n</system-reminder>",
    "<system-reminder>\nYou have repeatedly called the same tool with identical "
    "parameters many times.\nRepeated tool call detected:\n- tool: Bash\n"
    "</system-reminder>",
]
# tier 3 precedes kimi's forced turn stop (streak >= 12) and must be preserved
_REMINDERS_KEPT = [
    "<system-reminder>\nWrite your final response now, without any further tool "
    "calls.\n</system-reminder>",
    "<system-reminder>\nYou are stuck in a dead end and have repeatedly made the "
    "same function call without progress.\nStop all function calls immediately.\n"
    "</system-reminder>",
]


def test_strip_repeat_reminders_removes_nag_and_keeps_pairing() -> None:
    for reminder in _REMINDERS_STRIPPED:
        messages: list[ChatMessage] = [
            ChatMessageUser(content=f"check status\n\n{reminder}"),
            ChatMessageAssistant(
                content="polling",
                tool_calls=[
                    ToolCall(id="functions_Bash_0", function="Bash", arguments={})
                ],
            ),
            ChatMessageTool(
                content=f"pending {reminder}", tool_call_id="functions_Bash_0"
            ),
        ]
        cleaned, changed = _strip_repeat_reminders(messages)
        assert changed is True
        assert cleaned is messages
        assert all("<system-reminder>" not in m.text for m in cleaned)
        # tool/user messages preserved (pairing intact), user text retained
        assert len(cleaned) == 3
        assert cleaned[0].text == "check status"


def test_strip_repeat_reminders_keeps_final_response_tier() -> None:
    for reminder in _REMINDERS_KEPT:
        messages: list[ChatMessage] = [
            ChatMessageTool(
                content=f"pending {reminder}", tool_call_id="functions_Bash_0"
            ),
        ]
        cleaned, changed = _strip_repeat_reminders(messages)
        assert changed is False
        assert cleaned is messages


def test_strip_repeat_reminders_noop_when_absent() -> None:
    messages: list[ChatMessage] = [ChatMessageUser(content="hello")]
    cleaned, changed = _strip_repeat_reminders(messages)
    assert changed is False
    assert cleaned is messages


def test_dedupe_tool_call_ids_makes_ids_unique_preserving_pairing() -> None:
    messages: list[ChatMessage] = [
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="functions_Bash_0", function="Bash", arguments={})],
        ),
        ChatMessageTool(content="a", tool_call_id="functions_Bash_0"),
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="functions_Bash_0", function="Bash", arguments={})],
        ),
        ChatMessageTool(content="b", tool_call_id="functions_Bash_0"),
    ]
    _dedupe_tool_call_ids(messages)
    call_ids = [
        tc.id
        for m in messages
        if isinstance(m, ChatMessageAssistant) and m.tool_calls
        for tc in m.tool_calls
    ]
    result_ids = [m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)]
    assert len(set(call_ids)) == 2
    # the first use of an id keeps it; only the repeat is renamed
    assert call_ids[0] == "functions_Bash_0"
    # each tool result still threads to its originating call (FIFO)
    assert result_ids == call_ids

    # idempotent: a second pass (bridge retry) must not grow suffixes
    _dedupe_tool_call_ids(messages)
    assert [
        tc.id
        for m in messages
        if isinstance(m, ChatMessageAssistant) and m.tool_calls
        for tc in m.tool_calls
    ] == call_ids
    assert [
        m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)
    ] == result_ids


def test_dedupe_tool_call_ids_leaves_unique_ids_unchanged() -> None:
    messages: list[ChatMessage] = [
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="call_a", function="Bash", arguments={})],
        ),
        ChatMessageTool(content="a", tool_call_id="call_a"),
        ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="call_b", function="Bash", arguments={})],
        ),
        ChatMessageTool(content="b", tool_call_id="call_b"),
    ]
    _dedupe_tool_call_ids(messages)
    assert [
        tc.id
        for m in messages
        if isinstance(m, ChatMessageAssistant) and m.tool_calls
        for tc in m.tool_calls
    ] == ["call_a", "call_b"]
    assert [m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)] == [
        "call_a",
        "call_b",
    ]


def test_dedupe_tool_call_ids_avoids_ids_already_in_the_request() -> None:
    # an id that already looks like a generated one must not be handed out twice
    messages: list[ChatMessage] = [
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="call_a", function="Bash", arguments={}),
                ToolCall(id="call_a__u0", function="Bash", arguments={}),
                ToolCall(id="call_a", function="Bash", arguments={}),
            ],
        ),
        ChatMessageTool(content="1", tool_call_id="call_a"),
        ChatMessageTool(content="2", tool_call_id="call_a__u0"),
        ChatMessageTool(content="3", tool_call_id="call_a"),
    ]
    _dedupe_tool_call_ids(messages)
    assert [m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)] == [
        "call_a",
        "call_a__u0",
        "call_a__u1",
    ]


def test_is_legacy_str_filter_dispatch() -> None:
    async def legacy(
        model: str,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | None:
        return None

    async def modern(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | None:
        return None

    assert _is_legacy_str_filter(legacy) is True
    assert _is_legacy_str_filter(modern) is False


@skip_if_github_action
def test_live_distribution_manifest_shape() -> None:
    """Drift check: Kimi's version pointer + manifest still expose linux binaries.

    The binary source depends on ``latest.json`` carrying ``version`` and each
    ``binaries/<version>/manifest.json`` carrying per-platform ``filename`` and
    64-hex ``checksum``. This fetches the live endpoints and fails if that shape
    changes. Skips when offline; github-action-gated so an upstream hiccup can't
    block unrelated CI.
    """
    from inspect_swe._util.download import download_text_file

    try:
        version = anyio.run(agentbinary._fetch_latest_version)
        manifest = anyio.run(agentbinary._fetch_manifest, version)
    except Exception as ex:
        pytest.skip(f"live Kimi distribution unavailable: {ex}")

    platforms = manifest["platforms"]
    for key in ("linux-x64", "linux-arm64"):
        assert key in platforms, f"manifest missing platform {key}"
        entry = platforms[key]
        assert entry["filename"], "manifest entry missing filename"
        assert re.fullmatch(r"[0-9a-f]{64}", entry["checksum"]), (
            f"manifest checksum for {key} is not sha256 hex: {entry['checksum']!r}"
        )
    assert callable(download_text_file)


# Opening of kimi-code's rendered compaction instruction (see the provenance
# comment on _COMPACTION_INSTRUCTION_MARKER); the line wrap after "note to" is
# upstream's.
_COMPACTION_INSTRUCTION = (
    "You are about to run out of context. Write a first-person handoff note to\n"
    "yourself so you can seamlessly continue this task after the earlier\n"
    "conversation is cleared.\n\n"
    "--- This message is a direct task, not part of the above conversation ---\n"
)


def _kimi_classify(messages: list[ChatMessage]) -> str:
    return kimi_classifier(Mock(spec=Model), messages, []).kind


def test_kimi_classifier_compaction_instruction_is_utility() -> None:
    assert _kimi_classify([ChatMessageUser(content=_COMPACTION_INSTRUCTION)]) == (
        "utility"
    )


def test_kimi_classifier_marker_in_task_prompt_is_root() -> None:
    """A task prompt that happens to say the marker phrase is still root traffic.

    Only the preamble sentence at the start of the message identifies kimi's
    compaction request; the marker phrase alone mid-prompt must not make
    every turn ending in that prompt "utility".
    """
    prompt = (
        "Refactor the cache layer. Write a first-person handoff note in "
        "NOTES.md when done so the next engineer can pick it up."
    )
    assert _kimi_classify([ChatMessageUser(content=prompt)]) == "root"


def test_kimi_classifier_instruction_in_tool_output_is_root() -> None:
    """Tool output echoing the full instruction (e.g. `cat` of kimi's source) is root."""
    messages: list[ChatMessage] = [
        ChatMessageUser(content="show me kimi's compaction prompt"),
        ChatMessageAssistant(
            content="",
            tool_calls=[
                ToolCall(id="c1", function="bash", arguments={"cmd": "cat x.md"})
            ],
        ),
        ChatMessageTool(
            content=_COMPACTION_INSTRUCTION, tool_call_id="c1", function="bash"
        ),
    ]
    assert _kimi_classify(messages) == "root"


@skip_if_github_action
def test_live_compaction_instruction_marker() -> None:
    """Drift check: kimi-code's compaction instruction still opens as we expect.

    ``kimi_classifier`` stamps utility only when the request's final user
    message starts with ``_COMPACTION_INSTRUCTION_PREAMBLE`` and contains
    ``_COMPACTION_INSTRUCTION_MARKER``; kimi-code has no hard version pin
    here, so upstream rewording would silently revert compaction attribution
    to root. This fetches the instruction template from upstream main and
    fails loudly instead. Skips when offline; github-action-gated so an
    upstream hiccup can't block unrelated CI.
    """
    from inspect_swe._util.download import download_text_file

    url = (
        "https://raw.githubusercontent.com/MoonshotAI/kimi-code/main/"
        "packages/agent-core/src/agent/compaction/compaction-instruction.md"
    )
    try:
        instruction = anyio.run(download_text_file, url)
    except Exception as ex:
        pytest.skip(f"live kimi-code source unavailable: {ex}")

    normalized = " ".join(instruction.split())
    assert normalized.startswith(_COMPACTION_INSTRUCTION_PREAMBLE), (
        "kimi-code's compaction instruction no longer opens with the preamble "
        "kimi_classifier keys on; re-derive _COMPACTION_INSTRUCTION_PREAMBLE "
        f"from the current template (see its provenance comment). Opens: "
        f"{normalized[:120]!r}"
    )
    assert _COMPACTION_INSTRUCTION_MARKER in normalized, (
        "kimi-code's compaction instruction no longer contains the marker "
        "kimi_classifier keys on; re-derive _COMPACTION_INSTRUCTION_MARKER "
        "from the current template (see its provenance comment)."
    )

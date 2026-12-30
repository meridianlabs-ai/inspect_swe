"""opencode receives its prompt on stdin, not as a positional argument.

``opencode run`` quote-wraps a positional message that contains spaces and
backslash-escapes the double quotes inside it (``packages/opencode/src/cli/cmd/
run.ts``), so the prompt the model saw -- and the user message crossing the
agent bridge -- differed from the task input. The bridge anchors main-thread
tracking on the task input, and for prompts containing ``"`` the mismatch let
opencode's session-title generation call be surfaced as the sample's final
answer (GAIA level 1, opencode 1.18.29 + gpt-5.5: 4 of 10 samples). Piped stdin
is used verbatim, so the prompt is delivered via ``exec_remote(input=...)``.

The agent's sandbox plumbing is faked at the module level so the test drives
``execute()`` itself and inspects the exact ``exec_remote`` call it makes.
"""

import importlib
import json
import os
import shlex
import sqlite3
import subprocess
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, Mock

import anyio
import pytest
from inspect_ai.agent import AgentAttempts, AgentState
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import Score
from inspect_ai.tool import Skill
from inspect_ai.tool._mcp._config import MCPServerConfigHTTP
from inspect_ai.util import ExecResult, Store, store
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_ai.util._store import init_subtask_store

# the package re-exports the agent function under the module's name
opencode_module = importlib.import_module("inspect_swe._opencode.opencode")

# embedded double quotes, blank lines, and no trailing newline
PROMPT = 'Write the opposite of the word "left".\n\nAnswer with one word'


class FakeSandbox:
    def __init__(self) -> None:
        self.exec_remote_calls: list[dict[str, Any]] = []
        self.user: str | None = None
        self.written: dict[str, str] = {}
        self.links: dict[str, str] = {}
        self.sessions: set[str] = set()
        self.sqlite_cwd: Path | None = None
        self.session_queries: list[str] = []
        self.run_help = ""
        self.help_success = True
        self.link_success = True
        self.help_options: list[dict[str, Any]] = []
        self.profile_links: list[list[str]] = []
        self.omit_session = False
        self.reported_session: str | None = None

    async def exec(self, cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        assert kwargs.get("user") == self.user
        if cmd[:2] == ["bash", "-c"] and "HOME" in cmd[2]:
            return ExecResult(True, 0, "/root\n", "")
        if cmd[:2] == ["bash", "-ec"]:
            self.profile_links.append(cmd)
            return ExecResult(self.link_success, 0 if self.link_success else 1, "", "")
        if cmd[1:] == ["run", "--help"]:
            self.help_options.append(kwargs)
            return ExecResult(
                self.help_success, 0 if self.help_success else 1, self.run_help, ""
            )
        if cmd[0] == "python3":
            self.session_queries.append(cmd[-1])
            assert cmd[1:3] == ["-I", "-c"]
            assert "?mode=ro" in cmd[3]
            if self.sqlite_cwd is not None:
                probe = subprocess.run(
                    cmd,
                    cwd=self.sqlite_cwd,
                    env=dict(os.environ) | kwargs["env"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                return ExecResult(
                    probe.returncode == 0,
                    probe.returncode,
                    probe.stdout,
                    probe.stderr,
                )
            exists = cmd[-1] in self.sessions
            return ExecResult(exists, 0 if exists else 3, "", "")
        if cmd[0] == "ln":
            if not self.link_success:
                return ExecResult(False, 1, "", "File exists")
            self.links[cmd[-1]] = cmd[-2]
        if cmd[0] == "readlink":
            target = self.links.get(cmd[1])
            return ExecResult(
                target is not None, 0 if target is not None else 1, target or "", ""
            )
        if cmd[:2] == ["test", "-f"]:
            exists = cmd[-1] in self.written
            return ExecResult(exists, 0 if exists else 1, "", "")
        return ExecResult(True, 0, "", "")

    async def write_file(
        self, path: str, contents: str, *, user: str | None = None
    ) -> None:
        assert user == self.user
        self.written[path] = contents

    async def exec_remote(
        self, cmd: list[str], options: ExecRemoteAwaitableOptions, stream: bool
    ) -> ExecResult[str]:
        assert options.user == self.user
        assert options.env is not None
        config = json.loads(self.written[options.env["OPENCODE_CONFIG"]])
        self.exec_remote_calls.append(
            {"cmd": cmd, "options": options, "config": config}
        )
        session_id = (
            cmd[cmd.index("--session") + 1]
            if "--session" in cmd
            else f"ses_fake{len(self.exec_remote_calls)}"
        )
        self.sessions.add(session_id)
        stdout = "OpenCode startup\n{}\n[]\n"
        if not self.omit_session:
            stdout += json.dumps(
                {"type": "step_start", "sessionID": self.reported_session or session_id}
            )
        return ExecResult(True, 0, stdout, "")

    def config_path(self, index: int) -> str:
        options = self.exec_remote_calls[index]["options"]
        return str(options.env["OPENCODE_CONFIG"])

    def config(self, index: int) -> dict[str, Any]:
        value: dict[str, Any] = self.exec_remote_calls[index]["config"]
        return value


class FakeBridge:
    mcp_server_configs: list[Any] = []

    def __init__(self, state: AgentState, port: int) -> None:
        self.state = state
        self.port = port


@pytest.fixture
def opencode_sandbox(monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    sbox = FakeSandbox()
    init_subtask_store(Store())

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, *, port: int, **_: Any
    ) -> AsyncIterator[FakeBridge]:
        yield FakeBridge(state, port)

    async def fake_cwd(*_: Any) -> str:
        return "/root"

    async def fake_setup(*_: Any) -> tuple[str, list[str]]:
        return "/opt/opencode/opencode", ["/opt/node/bin"]

    monkeypatch.setattr(opencode_module, "sandbox_env", lambda *_: sbox)
    monkeypatch.setattr(opencode_module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(opencode_module, "resolve_agent_cwd", fake_cwd)
    monkeypatch.setattr(opencode_module, "ensure_opencode_setup", fake_setup)
    return sbox


def run_opencode(sbox: FakeSandbox, messages: list[Any], **kwargs: Any) -> FakeSandbox:
    agent = opencode_module.opencode(**kwargs)
    anyio.run(agent, AgentState(messages=messages))
    return sbox


def test_rejects_invalid_or_interactive_attachment() -> None:
    with pytest.raises(ValueError, match="valid native session ID"):
        opencode_module.opencode(resume_session_id="ses_../other")
    with pytest.raises(ValueError, match="headless"):
        opencode_module.opencode(centaur=True, resume_session_id="ses_existing")


@pytest.mark.parametrize("after_setup", [False, True])
def test_checks_limits_before_setup_and_dispatch(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch, after_setup: bool
) -> None:
    stop = RuntimeError("launch blocked")
    check = Mock(side_effect=[None, stop] if after_setup else [stop])
    monkeypatch.setattr(opencode_module, "check_agent_launch_limits", check)
    with pytest.raises(RuntimeError, match="launch blocked"):
        run_opencode(opencode_sandbox, [ChatMessageUser(content=PROMPT)])
    assert bool(opencode_sandbox.written) == after_setup
    assert not opencode_sandbox.exec_remote_calls


def test_failed_standalone_probe_is_retried(opencode_sandbox: FakeSandbox) -> None:
    sbox = opencode_sandbox
    sbox.help_success = False
    sbox.run_help = "  --standalone    Run with a private server"
    messages = [ChatMessageUser(content=PROMPT)]
    run_opencode(sbox, messages)
    sbox.help_success = True
    run_opencode(sbox, messages)
    assert "--standalone" not in sbox.exec_remote_calls[0]["cmd"]
    assert "--standalone" in sbox.exec_remote_calls[1]["cmd"]


@pytest.mark.parametrize("reported", [None, "invalid"])
def test_fresh_launch_requires_native_id(
    opencode_sandbox: FakeSandbox, reported: str | None
) -> None:
    opencode_sandbox.omit_session = reported is None
    opencode_sandbox.reported_session = reported
    with pytest.raises(RuntimeError, match="did not report its native session ID"):
        run_opencode(opencode_sandbox, [ChatMessageUser(content=PROMPT)])


def test_instruction_link_failure_is_reported(opencode_sandbox: FakeSandbox) -> None:
    opencode_sandbox.link_success = False
    with pytest.raises(RuntimeError, match="Cannot save instructions"):
        run_opencode(
            opencode_sandbox, [ChatMessageUser(content=PROMPT)], system_prompt="Rules"
        )


def test_prompt_is_delivered_on_stdin_not_argv(opencode_sandbox: FakeSandbox) -> None:
    sbox = run_opencode(opencode_sandbox, [ChatMessageUser(content=PROMPT)])

    (call,) = sbox.exec_remote_calls
    options = call["options"]
    assert isinstance(options, ExecRemoteAwaitableOptions)
    # verbatim: embedded quotes, blank lines, no trailing newline
    assert options.input == PROMPT
    # opencode's own argv, with no message appended (and no shell wrapper)
    assert call["cmd"][0] == "/opt/opencode/opencode"
    assert call["cmd"][1] == "run"
    assert PROMPT not in call["cmd"]
    assert not any(PROMPT in arg for arg in call["cmd"])
    # nothing is staged on disk apart from opencode's config
    assert list(sbox.written) == [sbox.config_path(0)]


@pytest.mark.parametrize("supported", [True, False])
def test_headless_launch_uses_private_server_when_supported(
    opencode_sandbox: FakeSandbox, supported: bool
) -> None:
    sbox = opencode_sandbox
    messages = [ChatMessageUser(content=PROMPT)]
    if supported:
        sbox.run_help = "  --standalone    Run with a private server"
    sbox.user = "worker"
    run_opencode(sbox, messages, user="worker", env={"HOME": "/home/worker"})
    assert ("--standalone" in sbox.exec_remote_calls[0]["cmd"]) == supported
    [probe] = sbox.help_options
    launch = sbox.exec_remote_calls[0]["options"]
    assert (probe["cwd"], probe["env"], probe["user"]) == (
        launch.cwd,
        launch.env,
        launch.user,
    )
    assert probe["env"]["PATH"].startswith("/opt/node/bin:")


@pytest.mark.parametrize("supported", [True, False])
def test_standalone_probe_runs_once_per_binary(
    opencode_sandbox: FakeSandbox, supported: bool
) -> None:
    sbox = opencode_sandbox
    sbox.run_help = "--standalone" if supported else ""
    with pytest.raises(RuntimeError, match="session .* is missing"):
        run_opencode(
            sbox, [ChatMessageUser(content=PROMPT)], resume_session_id="ses_missing"
        )
    assert not sbox.help_options
    for _ in range(2):
        run_opencode(sbox, [ChatMessageUser(content=PROMPT)])
        assert ("--standalone" in sbox.exec_remote_calls[-1]["cmd"]) == supported
    assert len(sbox.help_options) == 1


def test_relative_profile_is_resolved_before_launch(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = AsyncMock()
    monkeypatch.setattr(opencode_module, "install_skills", install)
    sbox = opencode_sandbox
    run_opencode(
        sbox,
        [ChatMessageUser(content=PROMPT)],
        env={"HOME": "profile", "XDG_DATA_HOME": "data", "OPENCODE_CONFIG": ""},
        skills=[Skill(name="example", description="Example", instructions="Use tabs.")],
    )
    env = sbox.exec_remote_calls[0]["options"].env
    assert env["HOME"] == "/root/profile"
    assert env["XDG_DATA_HOME"] == "/root/data"
    assert env["OPENCODE_CONFIG"].startswith("/root/profile/.config/opencode/")
    [call] = install.await_args_list
    directory = str(Path(sbox.config_path(0)).with_suffix(""))
    assert env["OPENCODE_CONFIG_DIR"] == directory
    assert call.args[-1] == f"{directory}/skills"
    assert sbox.profile_links[0][-2:] == ["/root/profile/.config/opencode", directory]
    assert "skills" not in sbox.config(0)


@pytest.mark.parametrize(
    ("overrides", "profile"),
    [
        ({"XDG_CONFIG_HOME": "other"}, "/root/other/opencode"),
        ({"OPENCODE_CONFIG_DIR": "/my profile"}, "/my profile"),
        ({"OPENCODE_CONFIG": "/config.jsonc"}, "/root/.config/opencode"),
    ],
)
def test_opencode_keeps_supplied_skills_below_custom_paths(
    opencode_sandbox: FakeSandbox,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, str],
    profile: str,
    tmp_path: Path,
) -> None:
    sbox = opencode_sandbox
    sbox.user = "worker"
    sbox.written["/config.jsonc"] = "{}"
    install = AsyncMock()
    monkeypatch.setattr(opencode_module, "install_skills", install)
    original = overrides.copy()
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    run_opencode(
        sbox,
        [ChatMessageUser(content=PROMPT)],
        env=overrides,
        user="worker",
        skills=[skill],
    )
    assert overrides == original
    env = sbox.exec_remote_calls[0]["options"].env
    directory = env["OPENCODE_CONFIG_DIR"]
    [call] = install.await_args_list
    assert call.args[1:] == (sbox, "worker", f"{directory}/skills")
    [command] = sbox.profile_links
    assert command[-2:] == [profile, directory]
    config = (
        json.loads(env["OPENCODE_CONFIG_CONTENT"])
        if "OPENCODE_CONFIG" in overrides
        else sbox.config(0)
    )
    assert "skills" not in config

    caller = tmp_path / "caller profile"
    launch = caller / "inspect-bridge-1"
    (launch / "skills/example").mkdir(parents=True)
    (caller / "skills/example").mkdir(parents=True)
    (caller / "skills/other").mkdir()
    (caller / "opencode.jsonc").write_text(
        '// caller\n{"skills":{"paths":["/custom"]}}'
    )
    (caller / ".settings").write_text("local")
    subprocess.run([*command[:-2], str(caller), str(launch)], check=True)
    assert not (launch / "skills/example").is_symlink()
    assert (launch / "skills/other").resolve() == caller / "skills/other"
    assert (launch / "opencode.jsonc").resolve() == caller / "opencode.jsonc"
    assert (launch / ".settings").resolve() == caller / ".settings"
    assert not (launch / launch.name).exists()
    assert not (caller / "skills/example").is_symlink()
    subprocess.run([*command[:-2], str(tmp_path / "absent"), str(launch)], check=True)
    assert not (launch / "*").is_symlink()


def test_opencode_refuses_a_partial_skill_profile(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    opencode_sandbox.link_success = False
    monkeypatch.setattr(opencode_module, "install_skills", AsyncMock())
    with pytest.raises(RuntimeError, match="Cannot link OpenCode profile"):
        run_opencode(
            opencode_sandbox,
            [ChatMessageUser(content=PROMPT)],
            skills=[
                Skill(name="example", description="Example", instructions="Use tabs.")
            ],
        )
    assert not opencode_sandbox.exec_remote_calls


def test_opencode_isolates_one_agent_across_stores(
    opencode_sandbox: FakeSandbox,
) -> None:
    agent = opencode_module.opencode()
    samples = [(Store(), "ses_fake1"), (Store(), "ses_fake2")]
    for sample, _ in samples:
        init_subtask_store(sample)
        anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
    for sample, sid in [*samples, deepcopy(samples[0])]:
        init_subtask_store(sample)
        followup = AgentState(
            messages=[
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Next"),
            ]
        )
        anyio.run(agent, followup)
        assert opencode_sandbox.exec_remote_calls[-1]["cmd"][-2:] == ["--session", sid]


def test_opencode_failed_fresh_launch_preserves_owner(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = opencode_module.opencode()
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
    failed = ExecResult(False, 1, "", "Launch failed")
    with monkeypatch.context() as patch:
        patch.setattr(opencode_sandbox, "exec_remote", AsyncMock(return_value=failed))
        with pytest.raises(RuntimeError, match="Launch failed"):
            anyio.run(agent, AgentState(messages=[ChatMessageUser(content="New task")]))
    followup = AgentState(
        messages=[ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    anyio.run(agent, followup)
    assert opencode_sandbox.exec_remote_calls[-1]["cmd"][-2:] == [
        "--session",
        "ses_fake1",
    ]


def test_opencode_applies_explicit_resume_in_each_store(
    opencode_sandbox: FakeSandbox,
) -> None:
    fresh = AgentState(messages=[ChatMessageUser(content=PROMPT)])
    followup = AgentState(
        messages=[ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    anyio.run(opencode_module.opencode(), fresh)
    agent = opencode_module.opencode(resume_session_id="ses_fake1")
    anyio.run(agent, fresh)
    assert opencode_sandbox.exec_remote_calls[-1]["cmd"][-2:] == [
        "--session",
        "ses_fake1",
    ]
    parent = store()
    init_subtask_store(deepcopy(parent))
    anyio.run(agent, fresh)
    assert "--session" not in opencode_sandbox.exec_remote_calls[-1]["cmd"]
    init_subtask_store(parent)
    anyio.run(agent, followup)
    assert opencode_sandbox.exec_remote_calls[-1]["cmd"][-2:] == [
        "--session",
        "ses_fake1",
    ]
    init_subtask_store(Store())
    anyio.run(agent, fresh)
    assert opencode_sandbox.exec_remote_calls[-1]["cmd"][-2:] == [
        "--session",
        "ses_fake1",
    ]


def test_instructions_are_reused_across_owned_and_explicit_resumes(
    opencode_sandbox: FakeSandbox,
) -> None:
    agent = opencode_module.opencode(system_prompt="Answer in English.")
    first = AgentState(
        messages=[
            ChatMessageSystem(content="Be terse."),
            ChatMessageUser(content=PROMPT),
        ]
    )
    anyio.run(agent, first)
    sbox = run_opencode(
        opencode_sandbox,
        [ChatMessageUser(content="Start B.")],
        system_prompt="Other rules.",
    )
    assert sbox.sessions == {"ses_fake1", "ses_fake2"}
    (path,) = sbox.config(0)["instructions"]
    assert Path(path).parent == Path("/root/.config/opencode/inspect-instructions")
    assert sbox.written[path] == "Be terse.\n\nAnswer in English."
    assert sbox.exec_remote_calls[0]["options"].input == PROMPT

    first.messages = [
        ChatMessageSystem(content="Native instructions reflected by the bridge."),
        ChatMessageUser(content=PROMPT),
        ChatMessageAssistant(content="ok"),
        ChatMessageUser(content="New assignment"),
    ]
    anyio.run(agent, first)
    run_opencode(
        sbox,
        [ChatMessageUser(content="Attach to A")],
        resume_session_id="ses_fake1",
    )
    for index, assignment in [(2, "New assignment"), (3, "Attach to A")]:
        assert sbox.config(index)["instructions"] == [path]
        assert sbox.exec_remote_calls[index]["cmd"][-2:] == ["--session", "ses_fake1"]
        assert sbox.exec_remote_calls[index]["options"].input == assignment
    (other_path,) = sbox.config(1)["instructions"]
    assert other_path != path
    assert sbox.written[other_path] == "Other rules."
    assert [p for p in sbox.written if Path(p).suffix == ".md"] == [path, other_path]


def test_explicit_session_id_is_eligible_until_launch(
    opencode_sandbox: FakeSandbox,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_opencode(opencode_sandbox, [ChatMessageUser(content="Original")])
    agent = opencode_module.opencode(resume_session_id="ses_fake1")

    async def interrupt(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(opencode_sandbox, "write_file", interrupt)
        with pytest.raises(TimeoutError):
            anyio.run(agent, AgentState(messages=[ChatMessageUser(content="Attach")]))
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content="Attach")]))
    fresh = ChatMessageUser(content="Start fresh")
    anyio.run(agent, AgentState(messages=[fresh]))
    anyio.run(
        agent,
        AgentState(
            messages=[
                fresh,
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Follow-up"),
            ]
        ),
    )

    _, attached, independent, continued = opencode_sandbox.exec_remote_calls
    assert attached["cmd"][-2:] == ["--session", "ses_fake1"]
    assert "--session" not in independent["cmd"]
    assert continued["cmd"][-2:] == ["--session", "ses_fake3"]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"OPENCODE_CONFIG_DIR": "/workspace/profile"},
        {"OPENCODE_CONFIG_CONTENT": ""},
    ],
)
def test_headless_session_keeps_caller_config_and_saved_instructions(
    opencode_sandbox: FakeSandbox, overrides: dict[str, str]
) -> None:
    sbox = opencode_sandbox
    sbox.user = "worker"
    custom_config = "/workspace/profile.json"
    settings = '{"permission": {"bash": "deny"}}'
    sbox.written[custom_config] = settings
    env = {"OPENCODE_CONFIG": custom_config, **overrides}
    run_opencode(
        sbox,
        [ChatMessageUser(content=PROMPT)],
        system_prompt="Original rules.",
        user="worker",
        env=env,
    )
    run_opencode(
        sbox,
        [ChatMessageUser(content="Continue.")],
        resume_session_id="ses_fake1",
        user="worker",
        env=env,
    )
    instructions = []
    for call in sbox.exec_remote_calls:
        launch_env = call["options"].env
        assert launch_env["OPENCODE_CONFIG"] == custom_config
        # A new config directory would hide global instructions and skills.
        assert launch_env.get("OPENCODE_CONFIG_DIR") == overrides.get(
            "OPENCODE_CONFIG_DIR"
        )
        config = json.loads(launch_env["OPENCODE_CONFIG_CONTENT"])
        assert config["provider"]["anthropic"]["options"]["baseURL"].startswith(
            "http://localhost:"
        )
        (path,) = config["instructions"]
        assert sbox.written[path] == "Original rules."
        instructions.append(path)
    assert instructions[0] == instructions[1]
    assert sbox.written[custom_config] == settings
    assert env == {"OPENCODE_CONFIG": custom_config, **overrides}


@pytest.mark.parametrize("config_home", [None, "/profile/config"])
def test_headless_config_preserves_caller_inline_settings(
    opencode_sandbox: FakeSandbox,
    config_home: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env = {
        "OPENCODE_CONFIG": "/workspace/profile.json",
        "OPENCODE_CONFIG_CONTENT": '{"permission":{"bash":"deny"}}',
    }
    if config_home:
        env["XDG_CONFIG_HOME"] = config_home
    opencode_sandbox.written[env["OPENCODE_CONFIG"]] = "{}"
    opencode_sandbox.user = "worker"
    sbox = run_opencode(
        opencode_sandbox, [ChatMessageUser(content=PROMPT)], env=env, user="worker"
    )
    launch_env = sbox.exec_remote_calls[0]["options"].env
    assert launch_env.items() >= env.items()
    directory = launch_env["OPENCODE_CONFIG_DIR"]
    install = AsyncMock()
    monkeypatch.setattr(opencode_module, "install_skills", install)
    run_opencode(
        sbox,
        [ChatMessageUser(content="Another task")],
        env=env,
        user="worker",
        skills=[Skill(name="example", description="Example", instructions="Use tabs.")],
    )
    other = sbox.exec_remote_calls[-1]["options"].env["OPENCODE_CONFIG_DIR"]
    assert other != directory
    profile = f"{config_home or '/root/.config'}/opencode"
    first, second = sbox.profile_links
    assert first[-2:] == [profile, directory]
    assert second[-2:] == [profile, other]
    config = json.loads(sbox.written[f"{directory}/opencode.json"])
    assert "skills" not in config
    assert "skills" not in json.loads(sbox.written[f"{other}/opencode.json"])
    [call] = install.await_args_list
    assert call.args[-1] == f"{other}/skills"

    caller = tmp_path / "profile"
    (caller / "skills/original").mkdir(parents=True)
    (caller / "opencode.json").write_text("original")
    (caller / "opencode.jsonc").write_text("// settings")
    (caller / "AGENTS.md").write_text("Use tabs.")
    launch = tmp_path / "launch"
    launch.mkdir()
    (launch / "opencode.json").write_text("bridge")
    subprocess.run([*first[:-2], str(caller), str(launch)], check=True)
    assert (launch / "opencode.json").read_text() == "bridge"
    assert (caller / "opencode.json").read_text() == "original"
    for name in ("opencode.jsonc", "AGENTS.md", "skills/original"):
        assert (launch / name).resolve() == caller / name
    assert not (launch / "skills").is_symlink()
    assert config["provider"]["anthropic"]["options"]["baseURL"].startswith(
        "http://localhost:"
    )
    with pytest.raises(ValueError, match="OPENCODE_CONFIG_DIR"):
        run_opencode(
            sbox,
            [ChatMessageUser(content=PROMPT)],
            env=env | {"OPENCODE_CONFIG_DIR": "/workspace/config"},
            user="worker",
        )


async def test_resume_uses_the_session_selected_before_setup(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = opencode_module.opencode()
    first = ChatMessageUser(content=PROMPT)
    await agent(AgentState(messages=[first]))

    # Another call can finish during setup and record its own instruction file.
    setup = opencode_module.ensure_opencode_setup

    async def interleave(*args: Any) -> tuple[str, list[str]]:
        monkeypatch.setattr(opencode_module, "ensure_opencode_setup", setup)
        await agent(
            AgentState(messages=[ChatMessageSystem(content="Other rules"), first])
        )
        result: tuple[str, list[str]] = await setup(*args)
        return result

    monkeypatch.setattr(opencode_module, "ensure_opencode_setup", interleave)
    await agent(
        AgentState(messages=[first, ChatMessageAssistant(content="Done"), first])
    )
    assert "instructions" in opencode_sandbox.config(1)
    assert "instructions" not in opencode_sandbox.config(2)
    assert opencode_sandbox.exec_remote_calls[2]["cmd"][-2:] == [
        "--session",
        "ses_fake1",
    ]


@pytest.mark.parametrize("removed", ["link", "file", "invalid-target"])
def test_owned_resume_requires_original_instruction_carrier(
    opencode_sandbox: FakeSandbox, removed: str
) -> None:
    sbox = opencode_sandbox
    agent = opencode_module.opencode(system_prompt="Original rules")
    first = ChatMessageUser(content=PROMPT)
    anyio.run(agent, AgentState(messages=[first]))
    (link,) = sbox.links
    if removed == "link":
        del sbox.links[link]
    elif removed == "invalid-target":
        sbox.links[link] = "../other.md"
        sbox.written[f"{Path(link).parent}/../other.md"] = "Other rules"
    else:
        del sbox.written[str(Path(link).with_name(sbox.links[link]))]
    with pytest.raises(
        RuntimeError, match="Cannot resume OpenCode:.*instruction.*missing"
    ):
        anyio.run(
            agent,
            AgentState(messages=[first, ChatMessageAssistant(content="Done"), first]),
        )
    assert len(sbox.exec_remote_calls) == 1


@pytest.mark.parametrize("omitted", [False, True], ids=["mismatch", "omitted"])
def test_resume_checks_reported_id(
    opencode_sandbox: FakeSandbox, omitted: bool
) -> None:
    sbox = opencode_sandbox
    sbox.sessions.add("ses_existing")
    sbox.omit_session = omitted
    sbox.reported_session = "ses_other"
    messages = [ChatMessageUser(content=PROMPT)]
    if omitted:
        run_opencode(sbox, messages, resume_session_id="ses_existing")
        assert "instructions" not in sbox.config(0)
    else:
        with pytest.raises(
            RuntimeError, match="expected session ses_existing, reported ses_other"
        ):
            run_opencode(sbox, messages, resume_session_id="ses_existing")


def _title_args(cmd: list[str]) -> list[str]:
    return [arg for arg in cmd if arg.startswith("--title")]


def test_default_session_title_skips_title_generation(
    opencode_sandbox: FakeSandbox,
) -> None:
    # By default a fixed title is passed as a single `--title=<value>`
    # argument, which makes opencode's session title non-default and skips
    # its automatic title-generation model call.
    sbox = run_opencode(opencode_sandbox, [ChatMessageUser(content=PROMPT)])

    (call,) = sbox.exec_remote_calls
    assert _title_args(call["cmd"]) == ["--title=Inspect eval"]


def test_session_title_none_restores_title_generation(
    opencode_sandbox: FakeSandbox,
) -> None:
    # `None` opts back in to opencode's normal title generation: no `--title`
    # argument of any form is emitted.
    sbox = run_opencode(
        opencode_sandbox, [ChatMessageUser(content=PROMPT)], session_title=None
    )

    (call,) = sbox.exec_remote_calls
    assert _title_args(call["cmd"]) == []


def test_session_title_is_passed_through(opencode_sandbox: FakeSandbox) -> None:
    sbox = run_opencode(
        opencode_sandbox, [ChatMessageUser(content=PROMPT)], session_title="my run"
    )

    (call,) = sbox.exec_remote_calls
    assert _title_args(call["cmd"]) == ["--title=my run"]


def test_title_and_stdin_are_preserved_on_continuation_turns(
    opencode_sandbox: FakeSandbox,
) -> None:
    opencode_sandbox.sessions.add("ses_existing")
    sbox = run_opencode(
        opencode_sandbox,
        [
            ChatMessageUser(content="first"),
            ChatMessageAssistant(content="ok"),
            ChatMessageUser(content=PROMPT),
        ],
        session_title="my run",
        resume_session_id="ses_existing",
    )

    (call,) = sbox.exec_remote_calls
    cmd = call["cmd"]
    assert cmd[-2:] == ["--session", "ses_existing"]
    assert _title_args(cmd) == ["--title=my run"]
    assert call["options"].input == PROMPT
    assert PROMPT not in cmd


def test_dash_prefixed_session_title_is_not_parsed_as_a_flag(
    opencode_sandbox: FakeSandbox,
) -> None:
    # `["--title", "-draft"]` as two argv entries would make opencode's yargs
    # parser treat "-draft" as an unknown option rather than a literal title.
    # A single `--title=-draft` argument is unambiguous.
    sbox = run_opencode(
        opencode_sandbox, [ChatMessageUser(content=PROMPT)], session_title="-draft"
    )

    (call,) = sbox.exec_remote_calls
    cmd = call["cmd"]
    # the value appears exactly once, fused to the flag -- never as its own
    # argv entry that a parser could misread as an option
    assert [arg for arg in cmd if "draft" in arg] == ["--title=-draft"]


def test_continue_prefixed_session_title_does_not_trigger_continuation(
    opencode_sandbox: FakeSandbox,
) -> None:
    # `["--title", "--continue"]` as two argv entries would let opencode's
    # parser read "--continue" as its own flag (leaving the title empty) and
    # make a fresh run resume an unrelated prior session. Encoding the title
    # as one `--title=<value>` argument keeps it a literal value.
    sbox = run_opencode(
        opencode_sandbox, [ChatMessageUser(content=PROMPT)], session_title="--continue"
    )

    (call,) = sbox.exec_remote_calls
    cmd = call["cmd"]
    assert _title_args(cmd) == ["--title=--continue"]
    assert cmd.count("--continue") == 0


@pytest.mark.parametrize("profile", [None, "/workspace/operator's settings.jsonc"])
def test_centaur_alias_preserves_session_title_and_skill_priority(
    profile: str | None,
    monkeypatch: pytest.MonkeyPatch,
    opencode_sandbox: FakeSandbox,
) -> None:
    # Centaur mode aliases the same opencode command for the human operator;
    # the title travels with it so the option means the same thing everywhere.
    captured: dict[str, str] = {}

    async def fake_run_centaur(
        options: Any, instructions: str, bashrc: str, state: AgentState
    ) -> None:
        captured["bashrc"] = bashrc

    monkeypatch.setattr(opencode_module, "run_centaur", fake_run_centaur)
    install = AsyncMock()
    monkeypatch.setattr(opencode_module, "install_skills", install)
    sbox = run_opencode(
        opencode_sandbox,
        [ChatMessageSystem(content="Task rules."), ChatMessageUser(content=PROMPT)],
        centaur=True,
        system_prompt="Agent rules.",
        env={"OPENCODE_CONFIG": profile} if profile else None,
        skills=[Skill(name="example", description="Example", instructions="Use tabs.")],
    )

    [command] = sbox.profile_links
    [call] = install.await_args_list
    exports = {}
    for line in captured["bashrc"].splitlines():
        if line.startswith("export "):
            key, value = shlex.split(line)[1].split("=", 1)
            exports[key] = value
    directory = exports["OPENCODE_CONFIG_DIR"]
    assert command[-2:] == ["/root/.config/opencode", directory]
    assert call.args[-1] == f"{directory}/skills"
    if profile:
        assert exports["OPENCODE_CONFIG"] == profile
        config = json.loads(exports["OPENCODE_CONFIG_CONTENT"])
    else:
        [path] = sbox.written
        assert exports["OPENCODE_CONFIG"] == path
        assert directory == str(Path(path).with_suffix(""))
        config = json.loads(sbox.written[path])
    # A second skills.paths entry would outrank the caller's custom directories.
    assert "skills" not in config
    # The operator's OpenCode session gets no task or agent instructions.
    assert "instructions" not in config
    assert sbox.exec_remote_calls == []
    assert "alias opencode=" in captured["bashrc"]
    assert "--title=Inspect eval" in captured["bashrc"]
    assert "--dangerously-skip-permissions" not in captured["bashrc"]


@pytest.mark.parametrize("case", ["unowned", "deleted", "explicit"])
def test_missing_session_fails_before_install(
    opencode_sandbox: FakeSandbox, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbox = opencode_sandbox
    agent = opencode_module.opencode(
        resume_session_id="ses_fake1" if case == "explicit" else None
    )
    if case == "deleted":
        anyio.run(agent, AgentState(messages=[ChatMessageUser(content="first")]))
        sbox.sessions.clear()
        sbox.exec_remote_calls.clear()
    state = AgentState(messages=[ChatMessageUser(content=PROMPT)])
    if case != "explicit":
        state.messages[:0] = [
            ChatMessageUser(content="first"),
            ChatMessageAssistant(content="ok"),
        ]
    error = (
        "no owned session ID" if case == "unowned" else "session ses_fake1 is missing"
    )
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(opencode_module, "ensure_opencode_setup", install)
    with pytest.raises(RuntimeError, match=error):
        anyio.run(agent, state)
    install.assert_not_awaited()
    assert sbox.session_queries == ([] if case == "unowned" else ["ses_fake1"])
    assert sbox.exec_remote_calls == []


def test_retry_resumes_the_first_attempt(
    monkeypatch: pytest.MonkeyPatch, opencode_sandbox: FakeSandbox
) -> None:
    async def incorrect(_: AgentState) -> list[Score]:
        return [Score(value=0)]

    monkeypatch.setattr(opencode_module, "score", incorrect)
    sbox = run_opencode(
        opencode_sandbox,
        [ChatMessageUser(content=PROMPT)],
        attempts=AgentAttempts(2, incorrect_message="Try again."),
        system_prompt="Be terse.",
    )
    first, second = sbox.exec_remote_calls
    assert "--session" not in first["cmd"]
    assert second["cmd"][-2:] == ["--session", "ses_fake1"]
    assert second["options"].input == "Try again."
    assert sbox.config(0)["instructions"] == sbox.config(1)["instructions"]


def test_resume_rejects_instruction_link_replaced_during_setup(
    opencode_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbox = opencode_sandbox
    first = ChatMessageUser(content=PROMPT)
    run_opencode(sbox, [first], system_prompt="Original")
    run_opencode(sbox, [first], system_prompt="Other")
    original, other = sbox.links
    write = sbox.write_file

    async def replace_link(path: str, contents: str, **kwargs: Any) -> None:
        await write(path, contents, **kwargs)
        sbox.links[original] = sbox.links[other]

    monkeypatch.setattr(sbox, "write_file", replace_link)
    with pytest.raises(RuntimeError, match="changed during setup"):
        run_opencode(sbox, [first], resume_session_id="ses_fake1")
    assert len(sbox.exec_remote_calls) == 2


@pytest.mark.parametrize("removed", ["journal", "carrier"])
@pytest.mark.parametrize("stage", ["setup", "retry-readiness"])
def test_resume_rechecks_state_immediately_before_launch(
    opencode_sandbox: FakeSandbox,
    monkeypatch: pytest.MonkeyPatch,
    removed: str,
    stage: str,
) -> None:
    sbox = opencode_sandbox
    first = ChatMessageUser(content=PROMPT)
    initial = AgentState(messages=[first])

    def remove_state() -> None:
        if removed == "journal":
            sbox.sessions.clear()
        else:
            sbox.links.clear()

    if stage == "setup":
        agent = opencode_module.opencode(system_prompt="Keep these rules.")
        anyio.run(agent, initial)
        write_original = sbox.write_file

        async def write_during_setup(path: str, contents: str, **kwargs: Any) -> None:
            await write_original(path, contents, **kwargs)
            remove_state()

        monkeypatch.setattr(sbox, "write_file", write_during_setup)
        state = AgentState(
            messages=[first, ChatMessageAssistant(content="Done"), first]
        )
    else:

        async def incorrect(_: AgentState) -> list[Score]:
            return [Score(value=0)]

        async def wait_for_mcp(*args: Any, **kwargs: Any) -> None:
            if sbox.exec_remote_calls:
                remove_state()

        monkeypatch.setattr(opencode_module, "score", incorrect)
        monkeypatch.setattr(opencode_module, "wait_for_mcp_endpoints", wait_for_mcp)
        monkeypatch.setattr(
            FakeBridge,
            "mcp_server_configs",
            [
                MCPServerConfigHTTP(
                    type="http", name="tools", url="http://localhost:12345"
                )
            ],
        )
        agent = opencode_module.opencode(
            system_prompt="Keep these rules.",
            attempts=AgentAttempts(2, incorrect_message="Try again."),
        )
        state = initial

    with pytest.raises(RuntimeError, match="Cannot resume OpenCode:.*missing"):
        anyio.run(agent, state)
    assert len(sbox.exec_remote_calls) == 1


@pytest.mark.parametrize("storage", [{}, {"XDG_DATA_HOME": "", "OPENCODE_DB": ""}])
def test_session_lookup_uses_the_selected_home_by_default(
    tmp_path: Path,
    opencode_sandbox: FakeSandbox,
    monkeypatch: pytest.MonkeyPatch,
    storage: dict[str, str],
) -> None:
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("OPENCODE_DB", raising=False)
    opencode_sandbox.sqlite_cwd = tmp_path
    home = tmp_path / "selected home"
    database = home / ".local/share/opencode/opencode.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO session VALUES ('ses_existing')")

    run_opencode(
        opencode_sandbox,
        [ChatMessageUser(content=PROMPT)],
        resume_session_id="ses_existing",
        env={"HOME": str(home), **storage},
    )
    assert len(opencode_sandbox.exec_remote_calls) == 1


@pytest.mark.parametrize("table", ["session", "session_v2"])
def test_explicit_session_checks_the_configured_sqlite_store(
    tmp_path: Path, opencode_sandbox: FakeSandbox, table: str
) -> None:
    sbox = opencode_sandbox
    sbox.sqlite_cwd = tmp_path
    data = tmp_path / "custom data"
    database = data / "opencode" / "current #1.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as conn:
        conn.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY)")
        conn.execute(f"INSERT INTO {table} VALUES (?)", ("ses_existing",))
        if table == "session_v2":
            conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO session VALUES (?)", ("ses_deleted",))

    env = {"HOME": "", "XDG_DATA_HOME": str(data), "OPENCODE_DB": database.name}
    messages = [ChatMessageUser(content=PROMPT)]
    run_opencode(sbox, messages, resume_session_id="ses_existing", env=env)
    assert sbox.exec_remote_calls[0]["options"].env["HOME"] == "/root"
    with pytest.raises(RuntimeError, match="session ses_deleted is missing"):
        run_opencode(sbox, messages, resume_session_id="ses_deleted", env=env)
    missing_db = database.with_name("absent.db")
    with pytest.raises(RuntimeError, match="session ses_existing is missing"):
        run_opencode(
            sbox,
            messages,
            resume_session_id="ses_existing",
            env=env | {"OPENCODE_DB": missing_db.name},
        )
    assert len(sbox.exec_remote_calls) == 1
    assert not missing_db.exists()

    database.rename(database.with_name(":memory:"))
    with pytest.raises(RuntimeError, match="session ses_existing is missing"):
        run_opencode(
            sbox,
            messages,
            resume_session_id="ses_existing",
            env=env | {"OPENCODE_DB": ":memory:"},
        )
    database.write_bytes(b"corrupt database")
    with pytest.raises(RuntimeError, match="unable to check session ses_existing"):
        run_opencode(sbox, messages, resume_session_id="ses_existing", env=env)
    assert len(sbox.exec_remote_calls) == 1


async def test_overlapping_launches_keep_their_own_bridge_configs(
    monkeypatch: pytest.MonkeyPatch, opencode_sandbox: FakeSandbox
) -> None:
    sbox = opencode_sandbox
    first_ready = anyio.Event()
    second_ready = anyio.Event()
    exec_remote = sbox.exec_remote

    async def overlap(
        cmd: list[str], options: ExecRemoteAwaitableOptions, stream: bool
    ) -> ExecResult[str]:
        if options.input == "A":
            first_ready.set()
            await second_ready.wait()
        else:
            await first_ready.wait()
            second_ready.set()
        return await exec_remote(cmd, options, stream)

    monkeypatch.setattr(sbox, "exec_remote", overlap)
    async with anyio.create_task_group() as group:
        for worker in ("A", "B"):
            group.start_soon(
                opencode_module.opencode(),
                AgentState(messages=[ChatMessageUser(content=worker)]),
            )

    assert sbox.config_path(0) != sbox.config_path(1)
    for index, call in enumerate(sbox.exec_remote_calls):
        options = call["options"]
        assert (
            sbox.config(index)["provider"]["anthropic"]["options"]["baseURL"]
            == (options.env["ANTHROPIC_BASE_URL"])
        )

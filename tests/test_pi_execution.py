import importlib
import json
import re
import shlex
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple
from unittest.mock import AsyncMock, Mock, create_autospec
from uuid import uuid4

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.model._model import init_active_model
from inspect_ai.scorer import Score
from inspect_ai.tool import Skill
from inspect_ai.util import ExecResult, SandboxEnvironment, Store, store
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_ai.util._store import init_subtask_store

pi_module = importlib.import_module("inspect_swe._pi.pi")
PROMPT = '@literal "quoted"\n\nDo not expand $HOME or `echo hi`.'


class Result:
    success = True
    returncode = 0
    stderr = ""

    def __init__(self, stdout: str = "") -> None:
        self.stdout = stdout


class RecordingSandbox(SandboxEnvironment):
    def __init__(self) -> None:
        self.user: str | None = None
        self.files: dict[str, str | bytes] = {}
        self.writes: list[tuple[str, str | bytes]] = []
        self.commands: list[tuple[list[str], dict[str, Any]]] = []
        self.remote: list[
            tuple[list[str], ExecRemoteAwaitableOptions, str | bytes]
        ] = []
        self.delete_session_on_prompt = False
        self.first_native_id: str | None = None

    def journal_path(self) -> str:
        return next(path for path in self.files if path.endswith("/session.jsonl"))

    async def exec(self, cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if self.user is not None:
            assert kwargs.get("user") == self.user
        self.commands.append((cmd, kwargs))
        if cmd == ["bash", "-c", "mktemp -d /tmp/inspect-pi-XXXXXXXX"]:
            return Result(f"/tmp/inspect-pi-{len(self.commands)}\n")
        if cmd[-1].startswith("head -n 1 -- "):
            file = shlex.split(cmd[-1])[-1]
            return Result(str(self.files[file]).splitlines()[0])
        if cmd[-1].startswith("find /tmp "):
            return Result(
                "".join(
                    f"{PurePosixPath(path).parent}\0"
                    for path in self.files
                    if path.startswith("/tmp/inspect-pi-")
                    and path.endswith("/session.jsonl")
                )
            )
        if "pwd" in cmd[-1]:
            return Result("/workspace/project\n")
        if cmd[:2] == ["test", "-f"] and cmd[2] not in self.files:
            return ExecResult(False, 1, "", "")
        if cmd[:2] == ["test", "-d"] and not any(
            path.startswith(f"{cmd[2]}/") for path in self.files
        ):
            return ExecResult(False, 1, "", "")
        return Result()

    async def write_file(self, file: str, contents: str | bytes, **kwargs: Any) -> None:
        if self.user is not None:
            assert kwargs.get("user") == self.user
        self.files[file] = contents
        self.writes.append((file, contents))
        if self.delete_session_on_prompt and file.endswith("/prompt.txt"):
            self.files.pop(f"{PurePosixPath(file).parent}/session.jsonl", None)

    async def read_file(self, file: str, *args: Any, **kwargs: Any) -> Any:
        if self.user is not None:
            assert kwargs.get("user") == self.user
        if file not in self.files:
            raise FileNotFoundError(file)
        return self.files[file]

    async def exec_remote(
        self, cmd: list[str], options: Any = None, **kwargs: Any
    ) -> Any:
        assert isinstance(options, ExecRemoteAwaitableOptions)
        if self.user is not None:
            assert options.user == self.user
        assert kwargs == {"stream": False}
        directory = str(PurePosixPath(cmd[cmd.index("--session") + 1]).parent)
        assert all(
            f"{directory}/{name}" in self.files
            for name in ("models.json", "settings.json", "system.txt")
        )
        # Pi creates a new session when the selected file is missing.
        journal = cmd[cmd.index("--session") + 1]
        self.files.setdefault(journal, "{}")
        if not self.remote and self.first_native_id is not None:
            header = json.loads(self.files[journal])
            assert header["id"] != self.first_native_id
            self.files[journal] = (
                json.dumps(header | {"id": self.first_native_id}) + "\n"
            )
        self.remote.append((cmd, options, self.files[cmd[4]]))
        return Result(
            '{"type":"message_end","message":{"role":"assistant","stopReason":"stop"}}\n{"type":"agent_end"}\n'
        )

    @classmethod
    async def sample_cleanup(cls, *args: Any, **kwargs: Any) -> None:
        pass


class PiExecution(NamedTuple):
    sbox: RecordingSandbox
    model: Model
    bridge_calls: list[dict[str, Any]]
    installs: list[dict[str, Any]]
    sandbox_names: list[str | None]


@pytest.fixture
def pi_execution(monkeypatch: pytest.MonkeyPatch) -> PiExecution:
    sbox = RecordingSandbox()
    bridge_calls: list[dict[str, Any]] = []
    installs: list[dict[str, Any]] = []
    sandbox_names: list[str | None] = []

    def sandbox_env(name: str | None = None) -> RecordingSandbox:
        sandbox_names.append(name)
        return sbox

    @asynccontextmanager
    async def bridge(state: AgentState, **kwargs: Any) -> AsyncIterator[Any]:
        bridge_calls.append(kwargs)
        yield type("Bridge", (), {"port": 4321, "state": state})()

    async def install(**kwargs: Any) -> str:
        installs.append(kwargs)
        return "/opt/pi"

    monkeypatch.setattr(pi_module, "sandbox_env", sandbox_env)
    monkeypatch.setattr(pi_module, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(pi_module, "ensure_agent_binary_installed", install)

    model = get_model(
        model="openai/gpt-5-mini",
        api_key="dummy",
        base_url="http://localhost:1/v1",
        config=GenerateConfig(max_tokens=1234),
    )
    init_active_model(model, GenerateConfig())
    init_subtask_store(Store())
    return PiExecution(sbox, model, bridge_calls, installs, sandbox_names)


@pytest.mark.anyio
@pytest.mark.parametrize("optional", [False, True])
async def test_pi_executes_and_resumes(
    pi_execution: PiExecution, optional: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_skills = Mock(wraps=pi_module.read_skills)
    monkeypatch.setattr(pi_module, "read_skills", read_skills)
    sbox, model, bridge_calls, installs, sandbox_names = pi_execution
    kwargs: dict[str, Any] = {}
    if optional:
        kwargs = {
            "model": "fast",
            "model_aliases": {"fast": model},
            "max_context_size": 8000,
            "thinking": "high",
            "cwd": "project",
            "user": "worker",
            "sandbox": "named",
            "version": "1.2.3",
            "retry_refusals": 2,
            "env": {
                "CUSTOM": "value",
                "PI_OFFLINE": "0",
                "PI_CODING_AGENT_DIR": "bad",
                "PI_TELEMETRY": "1",
                "BUN_CONFIG_HTTP_IDLE_TIMEOUT": "1",
            },
            "system_prompt": "Extra instruction.",
            "agents_md": "Project rules.",
            "skills": [
                Skill(
                    name="example",
                    description="Example skill",
                    instructions="Do the thing.",
                )
            ],
        }
    agent = pi_module.pi(**kwargs)
    state = AgentState(
        messages=[
            ChatMessageSystem(content="Original instruction."),
            ChatMessageUser(content=PROMPT),
        ]
    )
    assert await agent(state) is state
    directory = str(PurePosixPath(sbox.journal_path()).parent)
    if not optional:
        sbox.files[f"{directory}/skills/other/SKILL.md"] = "Unrequested skill"
    state.messages.extend(
        [
            ChatMessageAssistant(content="First answer"),
            ChatMessageSystem(content="Changed instruction."),
            ChatMessageUser(content="Next @literal\n'quoted'"),
        ]
    )
    assert await agent(state) is state

    assert sandbox_names == (["named", "named"] if optional else [None, None])
    assert len(installs) == 2
    assert all(
        item["sandbox"] is sbox
        and item["user"] == ("worker" if optional else None)
        and item["version"] == ("1.2.3" if optional else "auto")
        and item["source"].binary == item["source"].agent == "pi"
        for item in installs
    )
    assert [call["port"] for call in bridge_calls] == [3001, 3002]
    assert all(
        call["sandbox"] == ("named" if optional else None)
        and call["forward_generation_config"] is True
        and call["retry_refusals"] == (2 if optional else None)
        and callable(call["filter"])
        for call in bridge_calls
    )
    assert all(
        call["model"] == ("inspect/fast" if optional else "inspect")
        for call in bridge_calls
    )
    assert all(call["model_aliases"][model.name] is model for call in bridge_calls)
    if optional:
        assert all(call["model_aliases"]["fast"] is model for call in bridge_calls)

    provider = json.loads(sbox.files[f"{directory}/models.json"])["providers"][
        "inspect"
    ]
    assert provider["baseUrl"] == "http://localhost:4321/v1"
    assert provider["apiKey"] == "inspect-bridge"
    model_config = provider["models"][0]
    assert model_config["id"] == model_config["name"] == model.name
    assert model_config["maxTokens"] == 1234
    assert model_config["reasoning"] is optional
    if optional:
        assert model_config["contextWindow"] == 8000
    else:
        assert model_config["contextWindow"] > 8000
    assert json.loads(sbox.files[f"{directory}/settings.json"]) == {
        "retry": {"enabled": False},
        "httpIdleTimeoutMs": 0,
        "compaction": {"reserveTokens": min(16384, model_config["contextWindow"] // 4)},
    }
    assert (
        json.loads(sbox.files[f"{directory}/session.jsonl"])["cwd"]
        == "/workspace/project"
    )
    assert sum(path.endswith("/session.jsonl") for path, _ in sbox.writes) == 1
    instruction = (
        "Original instruction.\n\nExtra instruction."
        if optional
        else "Original instruction."
    )
    assert [
        contents for path, contents in sbox.writes if path == f"{directory}/system.txt"
    ] == [instruction, instruction]
    pwd_calls = [(cmd, opts) for cmd, opts in sbox.commands if "pwd" in cmd[-1]]
    assert len(pwd_calls) == 2
    assert all(
        opts["user"] == ("worker" if optional else None)
        and opts["cwd"] == ("project" if optional else None)
        for _, opts in pwd_calls
    )
    assert sum(cmd[-1].startswith("mktemp -d ") for cmd, _ in sbox.commands) == 1
    if optional:
        read_skills.assert_called_once_with(skills=kwargs["skills"])
        assert sbox.files[f"{directory}/AGENTS.md"] == "Project rules."
        skill = sbox.files[f"{directory}/skills/example/SKILL.md"]
        assert (
            isinstance(skill, str)
            and "Example skill" in skill
            and "Do the thing." in skill
        )
    else:
        assert f"{directory}/AGENTS.md" not in sbox.files

    assert len(sbox.remote) == 2
    for (cmd, options, prompt), expected in zip(
        sbox.remote, [PROMPT, "Next @literal\n'quoted'"], strict=True
    ):
        assert cmd[:5] == [
            "bash",
            "-c",
            'prompt=$1; shift; exec "$@" < "$prompt"',
            "bash",
            f"{directory}/prompt.txt",
        ]
        assert prompt == expected
        assert all(expected not in arg for arg in cmd)
        assert cmd[5:11] == [
            "/opt/pi",
            "--provider",
            "inspect",
            "--model",
            model.name,
            "--thinking",
        ]
        assert cmd[11] == ("high" if optional else "off")
        assert cmd[cmd.index("--session") + 1] == f"{directory}/session.jsonl"
        assert cmd[cmd.index("--append-system-prompt") + 1] == f"{directory}/system.txt"
        assert ("--skill" in cmd) is optional
        if optional:
            assert cmd[cmd.index("--skill") + 1] == f"{directory}/skills"
        assert cmd[-3:] == ["--print", "--mode", "json"]
        assert {
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-approve",
        }.issubset(cmd)
        assert options.cwd == "/workspace/project" and options.user == (
            "worker" if optional else None
        )
        assert options.concurrency is False
        assert options.env == {
            "PI_CODING_AGENT_DIR": directory,
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
            "BUN_CONFIG_HTTP_IDLE_TIMEOUT": "86400",
        } | ({"CUSTOM": "value"} if optional else {})


@pytest.mark.parametrize("mode", ["follow-up", "retry", "retry-staging"])
async def test_pi_refuses_missing_session(
    pi_execution: PiExecution, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    sbox = pi_execution.sbox
    sbox.user = "worker"
    session_file = ""
    state = AgentState(
        messages=[ChatMessageSystem(content="Rules"), ChatMessageUser(content=PROMPT)]
    )
    agent = pi_module.pi(user="worker", attempts=1 if mode == "follow-up" else 2)

    if mode != "follow-up":

        async def score_and_delete(conversation: AgentState) -> list[Score]:
            nonlocal session_file
            session_file = sbox.journal_path()
            if mode == "retry-staging":
                sbox.delete_session_on_prompt = True
            else:
                del sbox.files[session_file]
            return [Score(value=0)]

        monkeypatch.setattr(pi_module, "score", score_and_delete)
    else:
        await agent(state)
        session_file = sbox.journal_path()
        del sbox.files[session_file]
        state.messages.extend(
            [
                ChatMessageAssistant(content="First answer"),
                ChatMessageUser(content="Next"),
            ]
        )

    with pytest.raises(
        RuntimeError,
        match=r"Cannot resume Pi: session /tmp/inspect-pi-[^/]+/session\.jsonl is missing",
    ):
        await agent(state)

    assert len(sbox.remote) == len(pi_execution.bridge_calls) == 1
    assert session_file not in sbox.files
    assert (["test", "-f", session_file], {"user": "worker"}) in sbox.commands


def pi_state(instructions: str = "Original rules.") -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content=instructions),
            ChatMessageUser(content=PROMPT),
        ]
    )


@pytest.mark.parametrize("owned", [False, True])
async def test_pi_requires_an_owned_native_id_for_follow_up(
    pi_execution: PiExecution, owned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = pi_module.pi()
    state = pi_state()
    if owned:
        await agent(state)
        key = next(key for key in store().keys() if key.startswith("pi_session_"))
        session = store().get(key)
        del session["id"]
        store().set(key, session)
    state.messages.extend(
        [ChatMessageAssistant(content="First answer"), ChatMessageUser(content="Next")]
    )
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(pi_module, "ensure_agent_binary_installed", install)
    with pytest.raises(RuntimeError, match="no owned session ID"):
        await agent(state)
    install.assert_not_awaited()
    assert len(pi_execution.sbox.remote) == int(owned)


async def test_pi_rejects_invalid_native_header_on_first_turn(
    pi_execution: PiExecution,
) -> None:
    pi_execution.sbox.first_native_id = "invalid"
    with pytest.raises(RuntimeError, match="Cannot resume Pi:.*missing"):
        await pi_module.pi()(pi_state())
    assert len(pi_execution.sbox.remote) == 1


async def test_pi_finds_only_the_requested_native_journal(tmp_path: Path) -> None:
    session_id = str(uuid4())
    target = tmp_path / "inspect-pi-target with spaces"
    for directory, kind, native_id in [
        (target, "session", session_id.upper()),
        (tmp_path / "unrelated", "session", session_id),
        (target / "inspect-pi-nested", "session", session_id),
        (tmp_path / "inspect-pi-event", "message", session_id),
        (tmp_path / "inspect-pi-other", "session", str(uuid4())),
    ]:
        directory.mkdir()
        header = json.dumps({"type": kind, "id": native_id})
        (directory / "session.jsonl").write_text(header + "\n{}\n")
    for suffix, header_text in [
        ("array", "[]"),
        ("number", '{"type": "session", "id": 42}'),
    ]:
        directory = tmp_path / f"inspect-pi-{suffix}"
        directory.mkdir()
        (directory / "session.jsonl").write_text(header_text + "\n")
    (tmp_path / "inspect-pi-empty").mkdir()
    (tmp_path / "inspect-pi-file").touch()

    async def exec_local(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        assert kwargs["user"] == "worker"
        if cmd[-1].startswith("find "):
            assert cmd[-1].startswith("find /tmp -mindepth 1 ")
            assert '-uid "$(id -u)"' in cmd[-1]
            cmd[-1] = cmd[-1].replace(
                "find /tmp ", f"find {shlex.quote(str(tmp_path))} "
            )
        if cmd[:2] == ["test", "-f"]:
            assert Path(cmd[2]).parent.is_dir()
        result = subprocess.run(cmd, text=True, capture_output=True, check=False)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.side_effect = exec_local
    sandbox.read_file.return_value = "Saved instructions."
    attached = await pi_module._attach_session(sandbox, session_id, "worker")
    assert attached == {
        "directory": str(target),
        "system_prompt": "Saved instructions.",
    }
    sandbox.read_file.assert_awaited_once_with(f"{target}/system.txt", user="worker")


async def test_pi_retries_attachment_after_interrupted_setup(
    pi_execution: PiExecution, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbox = pi_execution.sbox
    await pi_module.pi()(pi_state())
    journal = sbox.journal_path()
    agent = pi_module.pi(resume_session_id=json.loads(sbox.files[journal])["id"])

    async def interrupt(**kwargs: Any) -> None:
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(sbox, "write_file", interrupt)
        with pytest.raises(TimeoutError):
            await agent(pi_state())
    await agent(pi_state())
    assert len(sbox.remote) == 2
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == journal


async def test_pi_isolates_one_agent_across_stores(pi_execution: PiExecution) -> None:
    agent = pi_module.pi()
    samples = [Store(), Store()]
    journals = []
    for sample in samples:
        init_subtask_store(sample)
        await agent(pi_state())
        cmd, _, _ = pi_execution.sbox.remote[-1]
        journals.append(cmd[cmd.index("--session") + 1])
    assert journals[0] != journals[1]
    sessions = list(zip(samples, journals, strict=True))
    for sample, journal in [*sessions, deepcopy(sessions[0])]:
        init_subtask_store(sample)
        followup = pi_state()
        followup.messages.extend(
            [ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
        )
        await agent(followup)
        cmd, _, _ = pi_execution.sbox.remote[-1]
        assert cmd[cmd.index("--session") + 1] == journal


async def test_pi_applies_explicit_resume_in_each_store(
    pi_execution: PiExecution,
) -> None:
    sbox = pi_execution.sbox
    await pi_module.pi()(pi_state())
    journal = sbox.journal_path()
    agent = pi_module.pi(resume_session_id=json.loads(sbox.files[journal])["id"])

    async def launch(follow_up: bool = False) -> str:
        state = pi_state()
        if follow_up:
            state.messages.extend(
                [ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
            )
        await agent(state)
        cmd, _, _ = sbox.remote[-1]
        return cmd[cmd.index("--session") + 1]

    assert await launch() == journal
    parent = store()
    init_subtask_store(deepcopy(parent))
    assert await launch() != journal
    init_subtask_store(parent)
    assert await launch(follow_up=True) == journal
    init_subtask_store(Store())
    assert await launch() == journal
    init_subtask_store(Store())
    assert await launch(follow_up=True) == journal


async def test_pi_centaur_continues_without_a_reported_id(
    pi_execution: PiExecution, monkeypatch: pytest.MonkeyPatch
) -> None:
    centaur = AsyncMock()
    monkeypatch.setattr(pi_module, "run_centaur", centaur)
    agent = pi_module.pi(centaur=True)
    state = pi_state()
    await agent(state)
    state.messages.extend(
        [ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    await agent(state)
    assert centaur.await_count == 2
    journal = pi_execution.sbox.journal_path()
    assert all(journal in call.kwargs["bashrc"] for call in centaur.await_args_list)


def test_pi_validates_resume_session_id() -> None:
    with pytest.raises(ValueError, match="valid native session ID"):
        pi_module.pi(resume_session_id="../other")
    with pytest.raises(ValueError, match="headless mode"):
        pi_module.pi(centaur=True, resume_session_id=str(uuid4()))


async def test_pi_attaches_by_native_uuid_and_preserves_carriers(
    pi_execution: PiExecution,
) -> None:
    sbox = pi_execution.sbox
    await pi_module.pi(agents_md="Original project rules.")(pi_state())
    journal = sbox.journal_path()
    native_id = json.loads(sbox.files[journal])["id"]
    directory = str(PurePosixPath(journal).parent)
    assert directory != f"/tmp/inspect-pi-{native_id}"
    original_header = sbox.files[journal]
    init_subtask_store(Store())
    agent = pi_module.pi(
        resume_session_id=native_id.upper(), agents_md="Replacement project rules."
    )
    await agent(pi_state("Replacement instructions."))
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == journal
    assert "--skill" not in cmd
    assert sbox.files[journal] == original_header
    assert sbox.files[f"{directory}/system.txt"] == "Original rules."
    assert sbox.files[f"{directory}/AGENTS.md"] == "Original project rules."

    fresh = pi_state("Independent instructions.")
    await agent(fresh)
    cmd, _, _ = sbox.remote[-1]
    fresh_journal = cmd[cmd.index("--session") + 1]
    assert fresh_journal != journal
    assert (
        sbox.files[f"{PurePosixPath(fresh_journal).parent}/system.txt"]
        == "Independent instructions."
    )
    assert (
        sbox.files[f"{PurePosixPath(fresh_journal).parent}/AGENTS.md"]
        == "Replacement project rules."
    )
    fresh.messages.extend(
        [ChatMessageAssistant(content="Done"), ChatMessageUser(content="Follow-up")]
    )
    await agent(fresh)
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == fresh_journal


@pytest.mark.parametrize("retry", [False, True], ids=["follow-up", "retry"])
@pytest.mark.parametrize("explicit", [False, True], ids=["owned", "attached"])
@pytest.mark.parametrize(
    "replacement_id",
    [None, "76582bcc-d3af-4d51-9b4b-9b4161856ef6"],
    ids=["missing", "mismatch"],
)
async def test_pi_refuses_replaced_journal(
    pi_execution: PiExecution,
    monkeypatch: pytest.MonkeyPatch,
    retry: bool,
    explicit: bool,
    replacement_id: str | None,
) -> None:
    sbox = pi_execution.sbox
    state = pi_state()
    native_id = "18e430c0-c8b0-4370-bc9b-dc088173df61"
    sbox.first_native_id = native_id
    if explicit:
        await pi_module.pi()(state)
    agent = pi_module.pi(
        resume_session_id=native_id if explicit else None, attempts=2 if retry else 1
    )

    def replace() -> None:
        path = sbox.journal_path()
        header = json.loads(sbox.files[path])
        assert header["id"] == native_id
        sbox.files[path] = json.dumps(header | {"id": replacement_id}) + "\n"

    if retry:

        async def score_and_replace(conversation: AgentState) -> list[Score]:
            replace()
            return [Score(value=0)]

        monkeypatch.setattr(pi_module, "score", score_and_replace)
    else:
        await agent(state)
        replace()
        state.messages.extend(
            [ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next task")]
        )

    detail = (
        f"session {native_id} is missing"
        if replacement_id is None
        else f"expected session {native_id}, reported {replacement_id}"
    )
    with pytest.raises(RuntimeError, match=f"Cannot resume Pi: {detail}"):
        await agent(state)
    assert len(sbox.remote) == 1 + int(explicit)


@pytest.mark.parametrize(
    "failure_point", ["final limit", "process creation", "failed exit"]
)
async def test_failed_fresh_pi_call_keeps_previous_owner(
    pi_execution: PiExecution, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    sbox = pi_execution.sbox
    agent = pi_module.pi()
    original = pi_state()
    await agent(original)
    journal = sbox.journal_path()

    launch_checks = 0

    def check_limit() -> None:
        nonlocal launch_checks
        launch_checks += 1
        if launch_checks == 2:
            raise RuntimeError("final limit")

    with monkeypatch.context() as patch:
        if failure_point == "final limit":
            patch.setattr(pi_module, "check_agent_launch_limits", check_limit)
        elif failure_point == "process creation":
            patch.setattr(
                sbox, "exec_remote", AsyncMock(side_effect=RuntimeError(failure_point))
            )
        else:
            failed = ExecResult(False, 1, "", failure_point)
            patch.setattr(sbox, "exec_remote", AsyncMock(return_value=failed))
        with pytest.raises(RuntimeError, match=failure_point):
            await agent(pi_state("Unrelated fresh instructions."))

    original.messages.extend(
        [
            ChatMessageAssistant(content="Original reply"),
            ChatMessageUser(content="Next"),
        ]
    )
    await agent(original)
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == journal
    assert sbox.files[cmd[cmd.index("--append-system-prompt") + 1]] == "Original rules."


@pytest.mark.parametrize("missing", [False, True], ids=["empty", "removed"])
async def test_pi_distinguishes_empty_and_missing_attachment_carrier(
    pi_execution: PiExecution, missing: bool
) -> None:
    sbox = pi_execution.sbox
    state = AgentState(messages=[ChatMessageUser(content="First")])
    await pi_module.pi()(state)
    journal = sbox.journal_path()
    native_id = json.loads(sbox.files[journal])["id"]
    carrier = f"{PurePosixPath(journal).parent}/system.txt"
    assert sbox.files[carrier] == ""
    agent = pi_module.pi(resume_session_id=native_id)
    if missing:
        del sbox.files[carrier]
        with pytest.raises(RuntimeError, match="saved system instructions.*missing"):
            await agent(state)
        assert len(sbox.remote) == 1
    else:
        await agent(state)
        assert "--append-system-prompt" not in sbox.remote[-1][0]


@pytest.mark.parametrize("retry", [False, True], ids=["follow-up", "retry"])
async def test_pi_attached_launch_requires_saved_instruction_file(
    pi_execution: PiExecution, monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    sbox = pi_execution.sbox
    state = pi_state()
    await pi_module.pi()(state)
    journal = sbox.journal_path()
    native_id = json.loads(sbox.files[journal])["id"]
    carrier = f"{PurePosixPath(journal).parent}/system.txt"
    agent = pi_module.pi(resume_session_id=native_id, attempts=2 if retry else 1)
    if retry:

        async def score_and_remove(conversation: AgentState) -> list[Score]:
            del sbox.files[carrier]
            return [Score(value=0)]

        monkeypatch.setattr(pi_module, "score", score_and_remove)
    else:
        await agent(state)
        del sbox.files[carrier]
        state.messages.extend(
            [
                ChatMessageAssistant(content="Second answer"),
                ChatMessageUser(content="Next"),
            ]
        )
    with pytest.raises(RuntimeError, match="saved system instructions.*missing"):
        await agent(state)
    assert len(sbox.remote) == 2


async def test_pi_legacy_directory_can_attach_and_resume_through_its_sample_store(
    pi_execution: PiExecution,
) -> None:
    sbox = pi_execution.sbox
    sbox.user = "worker"
    state = pi_state()
    agent = pi_module.pi(user="worker", agents_md="Rules")
    await agent(state)
    journal = sbox.journal_path()
    native_id = json.loads(sbox.files[journal])["id"]
    legacy = "/tmp/inspect-pi-legacy42"
    prefix = str(PurePosixPath(journal).parent)
    for path in list(sbox.files):
        if path.startswith(prefix + "/"):
            sbox.files[path.replace(prefix, legacy, 1)] = sbox.files.pop(path)
    session_key = next(key for key in store().keys() if key.startswith("pi_session_"))
    session = store().get(session_key)
    store().set(session_key, session | {"directory": legacy})

    await pi_module.pi(resume_session_id=native_id, user="worker")(pi_state())
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == f"{legacy}/session.jsonl"
    state.messages.extend(
        [ChatMessageAssistant(content="First answer"), ChatMessageUser(content="Next")]
    )
    await agent(state)
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--session") + 1] == f"{legacy}/session.jsonl"


@pytest.mark.parametrize("duplicate", [False, True], ids=["missing", "ambiguous"])
async def test_pi_explicit_attachment_requires_a_unique_native_id(
    pi_execution: PiExecution, duplicate: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbox = pi_execution.sbox
    await pi_module.pi()(pi_state())
    journal = sbox.journal_path()
    header = sbox.files[journal]
    native_id = json.loads(header)["id"]
    if duplicate:
        sbox.files["/tmp/inspect-pi-duplicate/session.jsonl"] = header
    else:
        del sbox.files[journal]
    error = "matches multiple journals" if duplicate else "is missing"
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(pi_module, "ensure_agent_binary_installed", install)
    with pytest.raises(RuntimeError, match=rf"session {native_id} {error}"):
        await pi_module.pi(resume_session_id=native_id)(pi_state())
    install.assert_not_awaited()
    assert len(sbox.remote) == 1


@pytest.mark.parametrize("replacement", [False, True], ids=["omitted", "replacement"])
async def test_pi_explicit_attachment_reuses_installed_skills(
    pi_execution: PiExecution, replacement: bool
) -> None:
    sbox = pi_execution.sbox
    sbox.user = "worker"
    await pi_module.pi(user="worker")(pi_state())
    journal = sbox.journal_path()
    native_id = json.loads(sbox.files[journal])["id"]
    skills_dir = f"{PurePosixPath(journal).parent}/skills"
    skill_file = f"{skills_dir}/saved/SKILL.md"
    sbox.files[skill_file] = "Saved skill"
    await pi_module.pi(
        resume_session_id=native_id,
        user="worker",
        skills=["unused-on-attachment"] if replacement else None,
    )(pi_state())
    cmd, _, _ = sbox.remote[-1]
    assert cmd[cmd.index("--skill") + 1] == skills_dir
    assert sbox.files[skill_file] == "Saved skill"
    assert [path for path in sbox.files if path.startswith(f"{skills_dir}/")] == [
        skill_file
    ]


@pytest.mark.parametrize("explicit", [False, True], ids=["owned", "explicit"])
async def test_pi_refuses_session_deleted_while_staging_prompt(
    pi_execution: PiExecution, explicit: bool
) -> None:
    sbox = pi_execution.sbox
    state = pi_state()
    agent = pi_module.pi()
    await agent(state)
    journal = sbox.journal_path()
    if explicit:
        agent = pi_module.pi(resume_session_id=json.loads(sbox.files[journal])["id"])
    else:
        state.messages.extend(
            [
                ChatMessageAssistant(content="First answer"),
                ChatMessageUser(content="Next"),
            ]
        )
    sbox.delete_session_on_prompt = True
    with pytest.raises(RuntimeError, match=re.escape(journal) + " is missing"):
        await agent(state)
    assert len(sbox.remote) == 1

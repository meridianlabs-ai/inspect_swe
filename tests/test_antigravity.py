"""Host-safe unit tests for the antigravity agent (no google.antigravity import)."""

from __future__ import annotations

import importlib
import json
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import TypedDict, cast
from unittest.mock import AsyncMock, Mock, create_autospec
from uuid import UUID, uuid4

import anyio
import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.tool._mcp._config import MCPServerConfigHTTP, MCPServerConfigStdio
from inspect_ai.util import (
    ExecResult,
    LimitExceededError,
    SandboxEnvironment,
    Store,
    store,
    token_limit,
)
from inspect_ai.util._limit import record_model_usage
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_ai.util._store import init_subtask_store
from inspect_swe import antigravity
from inspect_swe._antigravity import agentbinary
from inspect_swe._antigravity.antigravity import (
    _SANDBOX_DUMMY_API_KEY,
    RunnerPayload,
    _find_session_directory,
    _mcp_server_entries,
    _reported_conversation_id,
    _reported_view_file_arg_drift,
    _runner_result_line,
    sdk_execution_spec,
)
from inspect_swe._antigravity.sdk_runner import _confine_to_dir, load_payload
from pydantic import ValidationError


class AntigravitySandbox:
    def __init__(self) -> None:
        self.files: dict[str, str | bytes] = {}
        self.launches: list[tuple[RunnerPayload, str]] = []
        self.report_session_id = True
        self.override_session_id: str | None = None
        self.private_user: str | None = None
        self.lookup_error = False

    async def exec(
        self, cmd: list[str], *, user: str | None, cwd: str | None = None
    ) -> ExecResult[str]:
        assert user == self.private_user
        if cmd == ["bash", "-c", 'echo "$HOME"']:
            return ExecResult(True, 0, "/home/model\n", "")
        if cmd[:2] == ["test", "-f"]:
            present = cmd[2] in self.files
            return ExecResult(present, int(not present), "", "")
        if cmd[:2] == ["sh", "-c"] and "find_session_files" in cmd[2]:
            if self.lookup_error:
                return ExecResult(False, 1, "", "Permission denied")
            paths = [
                p
                for p in self.files
                if p.startswith(f"{cmd[4]}/") and PurePosixPath(p).name == cmd[-2]
            ]
            return ExecResult(True, 0, "\n".join(paths), "")
        return ExecResult(True, 0, "", "")

    async def read_file(self, file: str, *, user: str | None = None) -> str:
        assert user == self.private_user
        if file not in self.files:
            raise FileNotFoundError(file)
        value = self.files[file]
        assert isinstance(value, str)
        return value

    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        assert user == self.private_user
        self.files[file] = contents

    async def exec_remote(
        self, *, cmd: list[str], options: ExecRemoteAwaitableOptions, stream: bool
    ) -> ExecResult[str]:
        assert options.user == self.private_user
        payload = cast(RunnerPayload, json.loads(self.files[cmd[-1]]))
        for path in (cmd[1], cmd[-1]):
            assert (
                PurePosixPath(path).parent == PurePosixPath(payload["save_dir"]).parent
            )
        session_id = payload["conversation_id"] or uuid4().hex
        self.launches.append((payload, session_id))
        self.files[f"{payload['save_dir']}/{session_id}.db"] = "SDK session"
        reported_id = (
            (self.override_session_id or session_id) if self.report_session_id else None
        )
        return ExecResult(True, 0, json.dumps({"conversation_id": reported_id}), "")


@pytest.fixture
def antigravity_sandbox(monkeypatch: pytest.MonkeyPatch) -> AntigravitySandbox:
    init_subtask_store(Store())
    stub = AntigravitySandbox()
    adapter = importlib.import_module("inspect_swe._antigravity.antigravity")

    @asynccontextmanager
    async def bridge(
        state: AgentState, *, port: int, **kwargs: object
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(state=state, port=port, mcp_server_configs=[])

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: stub)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(
        adapter, "ensure_antigravity_sdk", AsyncMock(return_value="/bin/python")
    )
    return stub


def _first_turn(task: str, instructions: str | None = "Caller rules") -> AgentState:
    state = AgentState(messages=[ChatMessageUser(content=task)])
    if instructions is not None:
        state.messages.insert(0, ChatMessageSystem(content=instructions))
    return state


def _followup_turn(task: str) -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Instructions observed by the bridge"),
            ChatMessageUser(content="Earlier assignment"),
            ChatMessageAssistant(content="Earlier answer"),
            ChatMessageUser(content=task),
        ]
    )


async def test_workers_resume_their_own_conversations(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    alice = antigravity(cwd="/workspace")
    ben = antigravity(cwd="/workspace")
    await alice(_first_turn("A1"))
    await ben(_first_turn("B1"))
    await alice(_followup_turn("A2"))
    await ben(_followup_turn("B2"))
    await alice(_followup_turn("A3"))

    [(a1, alice_id), (b1, ben_id), (a2, _), (b2, _), (a3, _)] = (
        antigravity_sandbox.launches
    )
    assert a1["conversation_id"] is b1["conversation_id"] is None
    assert alice_id != ben_id
    for key in ("save_dir", "app_data_dir"):
        assert a1[key] == a2[key] == a3[key]
        assert b1[key] == b2[key] != a1[key]
    assert (a2["conversation_id"], b2["conversation_id"], a3["conversation_id"]) == (
        alice_id,
        ben_id,
        alice_id,
    )
    assert [payload["prompt"] for payload, _ in antigravity_sandbox.launches] == [
        "A1",
        "B1",
        "A2",
        "B2",
        "A3",
    ]


async def test_antigravity_keeps_each_samples_conversation(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    agent = antigravity(cwd="/workspace")
    samples = [Store(), Store()]
    for turn in (_first_turn, _followup_turn):
        for sample in samples:
            init_subtask_store(sample)
            await agent(turn("Task"))
    [(_, a), (_, b), (next_a, _), (next_b, _)] = antigravity_sandbox.launches
    assert a != b
    assert (next_a["conversation_id"], next_b["conversation_id"]) == (a, b)
    init_subtask_store(deepcopy(samples[0]))
    await agent(_followup_turn("Continue in fork"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == a


async def test_failed_launch_keeps_the_owned_conversation(
    antigravity_sandbox: AntigravitySandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("Task"))
    [(_, owned)] = antigravity_sandbox.launches
    failed = ExecResult(False, 1, "", "harness crashed")
    with monkeypatch.context() as patch:
        patch.setattr(
            antigravity_sandbox, "exec_remote", AsyncMock(return_value=failed)
        )
        with pytest.raises(RuntimeError, match="exited 1: harness crashed"):
            await agent(_first_turn("Independent task"))
    await agent(_followup_turn("Next"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == owned


async def test_antigravity_applies_explicit_resume_in_each_store(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("Task"))
    [(_, sid)] = antigravity_sandbox.launches
    agent = antigravity(cwd="/workspace", resume_session_id=sid)
    await agent(_first_turn("Attach"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == sid
    parent = store()
    init_subtask_store(deepcopy(parent))
    await agent(_first_turn("Start fresh in fork"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] is None
    init_subtask_store(parent)
    await agent(_followup_turn("Continue in parent"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == sid
    init_subtask_store(Store())
    await agent(_first_turn("Attach in another sample"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == sid


async def test_antigravity_conversation_paths(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("Task"))
    [(payload, _)] = antigravity_sandbox.launches
    save_dir = PurePosixPath(payload["save_dir"])
    assert save_dir.match("/home/model/.antigravity-state/session/*/session")
    assert (
        antigravity_sandbox.files[f"{save_dir.parent}/system-instructions.txt"]
        == "Caller rules"
    )
    data_dir = PurePosixPath("/home/model/.antigravity") / save_dir.parent.name
    assert PurePosixPath(payload["app_data_dir"]) == data_dir
    assert not any(
        PurePosixPath(path).is_relative_to(data_dir)
        for path in antigravity_sandbox.files
    )


async def test_antigravity_refuses_database_removed_during_setup(
    antigravity_sandbox: AntigravitySandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("First"))
    (database,) = [path for path in antigravity_sandbox.files if path.endswith(".db")]
    write_file = antigravity_sandbox.write_file

    async def write_and_remove(
        file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        await write_file(file, contents, user=user)
        if file.endswith("/request.json"):
            antigravity_sandbox.files.pop(database, None)

    monkeypatch.setattr(antigravity_sandbox, "write_file", write_and_remove)
    with pytest.raises(
        RuntimeError, match="Cannot resume Antigravity: session .* is missing"
    ):
        await agent(_followup_turn("Second"))
    assert len(antigravity_sandbox.launches) == 1


async def test_private_state_io_uses_sandbox_user(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    antigravity_sandbox.private_user = "worker"
    agent = antigravity(cwd="/workspace", user="worker")
    await agent(_first_turn("First"))
    await agent(_followup_turn("Next"))
    [(_, first_id), (continued, _)] = antigravity_sandbox.launches
    assert continued["conversation_id"] == first_id
    assert continued["system_instructions"] == "Caller rules"


async def test_private_directories_keep_owner_only_permissions(
    antigravity_sandbox: AntigravitySandbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = importlib.import_module("inspect_swe._antigravity.antigravity")
    monkeypatch.setattr(
        adapter, "resolve_sandbox_home", AsyncMock(return_value=str(tmp_path))
    )
    original = antigravity_sandbox.exec

    async def execute(cmd: list[str], *, user: str | None) -> ExecResult[str]:
        if cmd[0] == "mkdir":
            subprocess.run(cmd, check=True, umask=0o022)
        return await original(cmd, user=user)

    monkeypatch.setattr(antigravity_sandbox, "exec", execute)
    await antigravity(cwd="/workspace")(_first_turn("First"))
    [(payload, _)] = antigravity_sandbox.launches
    for path in (
        tmp_path / ".antigravity",
        tmp_path / ".antigravity-state",
        Path(payload["app_data_dir"]),
        Path(payload["save_dir"]).parent,
    ):
        assert path.stat().st_mode & 0o777 == 0o700


async def test_session_lookup_surfaces_inspection_error(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    antigravity_sandbox.lookup_error = True
    agent = antigravity(cwd="/workspace", resume_session_id=str(uuid4()))
    with pytest.raises(
        RuntimeError, match="failed to inspect sessions.*Permission denied"
    ):
        await agent(_first_turn("Resume"))
    assert not antigravity_sandbox.launches


@pytest.mark.parametrize("omitted", [False, True], ids=["mismatch", "omitted"])
async def test_antigravity_checks_reported_conversation_id(
    antigravity_sandbox: AntigravitySandbox, omitted: bool
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("First"))
    ((_, owned),) = antigravity_sandbox.launches
    if omitted:
        antigravity_sandbox.report_session_id = False
        await agent(_followup_turn("Second"))
    else:
        other = uuid4().hex
        antigravity_sandbox.override_session_id = other
        with pytest.raises(
            RuntimeError, match=f"expected session {owned}, reported {other}"
        ):
            await agent(_followup_turn("Second"))

    antigravity_sandbox.override_session_id = None
    antigravity_sandbox.report_session_id = True
    await agent(_followup_turn("Third"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == owned


async def test_fresh_input_starts_a_new_conversation(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("First task", "First instructions"))
    await agent(_first_turn("Independent task", "Independent instructions"))

    [(first, first_id), (second, second_id)] = antigravity_sandbox.launches
    assert second["conversation_id"] is None
    assert second_id != first_id
    assert second["save_dir"] != first["save_dir"]
    assert second["system_instructions"] == "Independent instructions"


async def test_fresh_call_without_id_preserves_previous_conversation(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("First task"))
    [(_, owned)] = antigravity_sandbox.launches
    antigravity_sandbox.report_session_id = False
    with pytest.raises(RuntimeError, match="did not report its conversation ID"):
        await agent(_first_turn("Independent task"))
    antigravity_sandbox.report_session_id = True

    await agent(_followup_turn("Follow-up to the first task"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == owned


async def test_unreported_fresh_run_does_not_reattach(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("First task"))
    [(_, session_id)] = antigravity_sandbox.launches
    attached = antigravity(cwd="/workspace", resume_session_id=session_id)
    await attached(_first_turn("Attached task"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == session_id
    antigravity_sandbox.report_session_id = False
    with pytest.raises(RuntimeError, match="did not report its conversation ID"):
        await attached(_first_turn("Independent task"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] is None
    antigravity_sandbox.report_session_id = True
    antigravity_sandbox.lookup_error = True

    await attached(_first_turn("Another independent task"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] is None
    assert len(antigravity_sandbox.launches) == 4


async def test_refuses_followup_with_only_another_workers_conversation(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("Ben's task"))
    with pytest.raises(RuntimeError, match="no owned session ID"):
        await antigravity(cwd="/workspace")(_followup_turn("Alice's task"))
    assert len(antigravity_sandbox.launches) == 1


@pytest.mark.parametrize("invalid", ["database", "instructions", "ambiguous"])
async def test_refuses_invalid_owned_conversation_state_before_launch(
    antigravity_sandbox: AntigravitySandbox, invalid: str
) -> None:
    agent = antigravity(cwd="/workspace")
    await agent(_first_turn("First task"))
    [(first, session_id)] = antigravity_sandbox.launches
    save_dir = PurePosixPath(first["save_dir"])
    if invalid == "database":
        del antigravity_sandbox.files[f"{save_dir}/{session_id}.db"]
        error = f"session {session_id} is missing"
    elif invalid == "instructions":
        del antigravity_sandbox.files[f"{save_dir.parent}/system-instructions.txt"]
        error = "original system instructions .* are missing"
    else:
        duplicate = (
            save_dir.parent.with_name("duplicate") / save_dir.name / f"{session_id}.db"
        )
        antigravity_sandbox.files[str(duplicate)] = "SDK session"
        error = "ambiguous"

    with pytest.raises(RuntimeError, match=error):
        await agent(_followup_turn("Second task"))
    assert len(antigravity_sandbox.launches) == 1


@pytest.mark.parametrize(
    ("system", "appended", "expected"),
    [
        (
            " First\r\nstanding rules",
            "Appended rules \n",
            " First\r\nstanding rules\n\nAppended rules \n",
        ),
        (None, None, ""),
    ],
    ids=["caller-and-appended", "empty"],
)
async def test_resumes_with_original_system_instructions(
    antigravity_sandbox: AntigravitySandbox,
    system: str | None,
    appended: str | None,
    expected: str,
) -> None:
    agent = antigravity(cwd="/workspace", system_prompt=appended)
    await agent(_first_turn("First task", system))
    await agent(_followup_turn("Second task"))
    [(first, _), (resume, _)] = antigravity_sandbox.launches
    assert first["system_instructions"] == resume["system_instructions"] == expected
    assert resume["prompt"] == "Second task"


async def test_explicit_resume_survives_interrupted_setup(
    antigravity_sandbox: AntigravitySandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("First task"))
    [(_, session_id)] = antigravity_sandbox.launches
    agent = antigravity(cwd="/workspace", resume_session_id=session_id)
    with monkeypatch.context() as patch:
        patch.setattr(
            antigravity_sandbox, "write_file", AsyncMock(side_effect=TimeoutError)
        )
        with pytest.raises(TimeoutError):
            await agent(_first_turn("New task"))
    await agent(_first_turn("New task"))
    assert len(antigravity_sandbox.launches) == 2
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == session_id


async def test_explicit_resume_uses_original_state(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    await antigravity(cwd="/workspace")(_first_turn("First task"))
    [(first, session_id)] = antigravity_sandbox.launches
    attached = antigravity(cwd="/workspace", resume_session_id=str(UUID(session_id)))
    await attached(_first_turn("New task", "Different instructions"))
    await attached(_followup_turn("Next task"))

    for resumed, _ in antigravity_sandbox.launches[1:]:
        assert resumed["conversation_id"] == session_id
        assert resumed["system_instructions"] == first["system_instructions"]
        assert resumed["save_dir"] == first["save_dir"]
        assert resumed["app_data_dir"] == first["app_data_dir"]
    assert [p["prompt"] for p, _ in antigravity_sandbox.launches] == [
        "First task",
        "New task",
        "Next task",
    ]

    await attached(_first_turn("Independent task", "Independent instructions"))
    fresh, fresh_id = antigravity_sandbox.launches[-1]
    assert fresh["conversation_id"] is None
    assert fresh_id != session_id
    assert fresh["system_instructions"] == "Independent instructions"
    await attached(_followup_turn("Follow-up"))
    assert antigravity_sandbox.launches[-1][0]["conversation_id"] == fresh_id


@pytest.mark.parametrize("duplicate", [False, True], ids=["missing", "ambiguous"])
async def test_refuses_invalid_explicit_session_location(
    antigravity_sandbox: AntigravitySandbox, duplicate: bool
) -> None:
    session_id = uuid4().hex
    if duplicate:
        for directory in ("first", "second"):
            db = f"/home/model/.antigravity-state/session/{directory}/session/{session_id}.db"
            antigravity_sandbox.files[db] = "SDK session"
    attached = antigravity(cwd="/workspace", resume_session_id=session_id)
    with pytest.raises(RuntimeError, match="ambiguous" if duplicate else "missing"):
        await attached(_first_turn("New task"))
    assert not antigravity_sandbox.launches


@pytest.mark.parametrize("explicit", [False, True], ids=["unowned", "missing"])
async def test_refuses_missing_session_before_installing_the_sdk(
    antigravity_sandbox: AntigravitySandbox,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    adapter = importlib.import_module("inspect_swe._antigravity.antigravity")
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(adapter, "ensure_antigravity_sdk", install)
    if explicit:
        agent = antigravity(cwd="/workspace", resume_session_id=uuid4().hex)
        state, error = _first_turn("New task"), "session .* is missing"
    else:
        agent = antigravity(cwd="/workspace")
        state, error = _followup_turn("Follow-up"), "no owned session ID"
    with pytest.raises(RuntimeError, match=error):
        await agent(state)
    install.assert_not_awaited()
    assert not antigravity_sandbox.launches


async def test_antigravity_skips_setup_at_reached_token_limit(
    antigravity_sandbox: AntigravitySandbox,
) -> None:
    with token_limit(1):
        record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            await antigravity(cwd="/workspace")(_first_turn("First task"))
    assert not antigravity_sandbox.files
    assert not antigravity_sandbox.launches


async def test_antigravity_checks_limits_again_before_dispatch(
    antigravity_sandbox: AntigravitySandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = importlib.import_module("inspect_swe._antigravity.antigravity")
    monkeypatch.setattr(
        adapter,
        "check_agent_launch_limits",
        Mock(side_effect=[None, RuntimeError("launch blocked")]),
    )
    with pytest.raises(RuntimeError, match="launch blocked"):
        await antigravity(cwd="/workspace")(_first_turn("First task"))
    assert not antigravity_sandbox.launches


async def test_session_lookup_matches_only_the_conversation_database(
    tmp_path: Path,
) -> None:
    session_id = uuid4().hex
    root = tmp_path / "session"
    for directory in ("owner/session", "owner/other", "session", "other/extra/session"):
        (root / directory).mkdir(parents=True, exist_ok=True)
        (root / directory / f"{session_id}.db").write_text("")

    (root / "other/session").mkdir()
    (root / "other/session" / f"{session_id}.db").mkdir()
    (root / "other/session" / "unrelated.db").touch()

    async def exec_local(cmd: list[str], *, user: str | None) -> ExecResult[str]:
        result = subprocess.run(cmd, text=True, capture_output=True, check=False)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.side_effect = exec_local
    assert (
        await _find_session_directory(sandbox, str(root), session_id, None) == "owner"
    )


@pytest.mark.parametrize(
    "session_id",
    ["../another-session", cast(str, 123)],
    ids=["malformed", "non-string"],
)
def test_rejects_malformed_resume_session_id(session_id: str) -> None:
    with pytest.raises(ValueError, match="valid native session ID"):
        antigravity(resume_session_id=session_id)


class _SpecKwargs(TypedDict):
    python: str
    runner_path: str
    config_path: str
    cwd: str
    home: str
    user: str | None


def _spec_kwargs() -> _SpecKwargs:
    return {
        "python": "/opt/venv/bin/python",
        "runner_path": "/home/model/.antigravity/runner.py",
        "config_path": "/home/model/.antigravity/request.json",
        "cwd": "/workspace/repo",
        "home": "/home/model",
        "user": "model",
    }


def test_execution_spec_runs_the_resolved_python_on_the_runner() -> None:
    spec = sdk_execution_spec(**_spec_kwargs())
    assert spec.command == [
        "/opt/venv/bin/python",
        "/home/model/.antigravity/runner.py",
        "--config",
        "/home/model/.antigravity/request.json",
    ]
    assert spec.cwd == "/workspace/repo"
    assert spec.user == "model"


def test_execution_spec_points_home_at_the_sandbox_home_not_the_workspace() -> None:
    """SDK state must not land in (or present as HOME) the evaluated repo."""
    spec = sdk_execution_spec(**_spec_kwargs())
    assert spec.env["HOME"] == "/home/model"
    assert spec.cwd == "/workspace/repo"


def test_execution_spec_keeps_real_credentials_out_of_the_sandbox() -> None:
    spec = sdk_execution_spec(**_spec_kwargs())
    assert spec.env["GEMINI_API_KEY"] == _SANDBOX_DUMMY_API_KEY
    assert _SANDBOX_DUMMY_API_KEY
    assert spec.env["PYTHONNOUSERSITE"] == "1"
    assert spec.env["NO_PROXY"] == "127.0.0.1,localhost"


def test_mcp_server_entries_passes_all_http_servers_through() -> None:
    entries = _mcp_server_entries(
        [
            MCPServerConfigHTTP(name="taiga-mcp", type="http", url="http://x/mcp/t"),
            MCPServerConfigHTTP(name="secrets", type="http", url="http://x/mcp/s"),
        ]
    )
    assert entries == [
        {"name": "taiga-mcp", "url": "http://x/mcp/t", "headers": None, "tools": None},
        {"name": "secrets", "url": "http://x/mcp/s", "headers": None, "tools": None},
    ]


def test_mcp_server_entries_carries_tool_allowlist_and_headers() -> None:
    """A per-server tools allowlist and auth headers must survive the payload."""
    entries = _mcp_server_entries(
        [
            MCPServerConfigHTTP(
                name="secrets",
                type="http",
                url="http://x/mcp/s",
                tools=["read_only"],
                headers={"Authorization": "Bearer abc"},
            ),
        ]
    )
    assert entries == [
        {
            "name": "secrets",
            "url": "http://x/mcp/s",
            "headers": {"Authorization": "Bearer abc"},
            "tools": ["read_only"],
        }
    ]


def test_mcp_server_entries_allows_no_servers() -> None:
    assert _mcp_server_entries([]) == []


def test_mcp_server_entries_rejects_non_http_servers() -> None:
    with pytest.raises(ValueError, match="Stdio"):
        _mcp_server_entries(
            [MCPServerConfigStdio(name="local", type="stdio", command="server")]
        )


def test_mcp_server_entries_rejects_sse_servers() -> None:
    """The SDK has no SSE client; sse configs must not silently become http."""
    with pytest.raises(ValueError, match="SSE"):
        _mcp_server_entries(
            [MCPServerConfigHTTP(name="events", type="sse", url="http://x/sse")]
        )


def test_reported_conversation_id_reads_the_result_line() -> None:
    stdout = "\n".join(
        (
            "harness noise",
            json.dumps(
                {
                    "conversation_id": "18E430C0-C8B0-4370-BC9B-DC088173DF61",
                    "final_text": "done",
                }
            ),
        )
    )
    assert _reported_conversation_id(_runner_result_line(stdout)) == (
        "18e430c0c8b04370bc9bdc088173df61"
    )


def test_reported_conversation_id_tolerates_missing_or_bad_output() -> None:
    assert _reported_conversation_id(_runner_result_line("")) is None
    assert _reported_conversation_id(_runner_result_line("no json here")) is None
    assert _reported_conversation_id({"conversation_id": "diagnostic"}) is None
    assert _reported_conversation_id({"conversation_id": None, "x": 1}) is None


def test_load_payload_round_trips_the_host_payload(tmp_path: Path) -> None:
    payload = {
        "prompt": "do the thing",
        "system_instructions": "be safe",
        "bridge_base_url": "http://127.0.0.1:3001",
        "endpoint_model": "gemini-3.6-flash",
        "api_key": _SANDBOX_DUMMY_API_KEY,
        "mcp_servers": [
            {
                "name": "taiga-mcp",
                "url": "http://x/mcp/t",
                "headers": {"Authorization": "Bearer abc"},
                "tools": ["browser"],
            }
        ],
        "app_data_dir": "/home/model/.antigravity",
        "save_dir": "/home/model/.antigravity-state/session",
        "conversation_id": None,
    }
    config = tmp_path / "request.json"
    config.write_text(json.dumps(payload), encoding="utf-8")
    assert load_payload(config) == payload


def test_load_payload_rejects_missing_fields(tmp_path: Path) -> None:
    config = tmp_path / "request.json"
    config.write_text(json.dumps({"prompt": "only"}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_payload(config)


def _sdk_probe_sandbox(success: bool) -> tuple[SandboxEnvironment, AsyncMock]:
    exec_mock = AsyncMock(
        return_value=SimpleNamespace(success=success, stdout="", stderr="")
    )
    # A structural fake: only .exec is consulted by the probe helpers.
    return cast(SandboxEnvironment, SimpleNamespace(exec=exec_mock)), exec_mock


def test_sdk_presence_probe_runs_under_runner_import_isolation() -> None:
    """A user-site-only install must not pass the probe (PYTHONNOUSERSITE=1)."""
    sandbox, exec_mock = _sdk_probe_sandbox(success=True)
    python = anyio.run(agentbinary._python_with_sdk, sandbox, "model", "0.1.7")
    assert python is not None
    for call in exec_mock.await_args_list:
        assert call.kwargs["env"] == {"PYTHONNOUSERSITE": "1"}


class _FakeEgressSandbox:
    """Structural sandbox fake: no baked SDK, venv provisioning succeeds."""

    def __init__(self) -> None:
        self.installed_version: str | None = None
        self.install_count = 0

    async def exec(
        self,
        cmd: list[str],
        user: str | None = None,
        env: dict[str, str] | None = None,
    ) -> SimpleNamespace:
        program, code = cmd[0], cmd[-1]
        if program == "bash":  # the venv-create + pip-install step
            self.install_count += 1
            self.installed_version = code.split("==")[-1].rstrip('"')
            return SimpleNamespace(success=True, stdout="", stderr="")
        if "ensurepip" in code:  # _base_python capability probe
            success = program == "/usr/bin/python3"
            return SimpleNamespace(success=success, stdout="", stderr="")
        if program == agentbinary._SDK_VENV_PYTHON:  # version-checked venv probe
            success = (
                self.installed_version is not None
                and f"== {self.installed_version!r}" in code
            )
            return SimpleNamespace(success=success, stdout="", stderr="")
        # baked-interpreter probes: no SDK in the image
        return SimpleNamespace(success=False, stdout="", stderr="")


def test_ensure_sdk_provisions_once_and_reuses_the_venv() -> None:
    """A second ensure call must reuse the provisioned venv, not reinstall."""
    fake = _FakeEgressSandbox()
    sandbox = cast(SandboxEnvironment, fake)

    async def _run() -> tuple[str, str]:
        first = await agentbinary.ensure_antigravity_sdk(sandbox, "model")
        second = await agentbinary.ensure_antigravity_sdk(sandbox, "model")
        return first, second

    first, second = anyio.run(_run)
    assert first == second == agentbinary._SDK_VENV_PYTHON
    assert fake.install_count == 1


def test_ensure_sdk_does_not_reuse_a_stale_venv_version() -> None:
    """A version bump must reinstall rather than silently serve the old pin."""
    fake = _FakeEgressSandbox()
    sandbox = cast(SandboxEnvironment, fake)

    async def _run() -> None:
        await agentbinary.ensure_antigravity_sdk(sandbox, "model", version="0.1.7")
        await agentbinary.ensure_antigravity_sdk(sandbox, "model", version="0.1.8")

    anyio.run(_run)
    assert fake.install_count == 2
    assert fake.installed_version == "0.1.8"


def test_view_file_predicate_confines_to_the_data_dir(tmp_path: Path) -> None:
    """view_file may only read localharness's offloaded results, nothing else."""
    data_dir = tmp_path / ".antigravity"
    (data_dir / "brain").mkdir(parents=True)
    (data_dir / "brain" / "out.txt").write_text("offloaded", encoding="utf-8")
    (tmp_path / ".antigravity-evil").mkdir()
    within = _confine_to_dir(str(data_dir))
    assert within({"AbsolutePath": str(data_dir / "brain" / "out.txt")})
    assert within({"AbsolutePath": str(data_dir)})
    assert within({"AbsolutePath": str(data_dir / "a" / ".." / "b")})
    assert not within({"AbsolutePath": str(data_dir / ".." / "secrets.txt")})
    assert not within({"AbsolutePath": str(tmp_path / ".antigravity-evil" / "x")})
    assert not within({"AbsolutePath": str(tmp_path / "grading" / "regular.py")})
    assert not within({"AbsolutePath": ""})
    assert not within({"AbsolutePath": 42})
    assert not within({})


def test_view_file_predicate_rejects_symlink_escape(tmp_path: Path) -> None:
    """A model-planted symlink inside the tree must not reach outside it."""
    data_dir = tmp_path / ".antigravity"
    data_dir.mkdir()
    outside = tmp_path / "grading"
    outside.mkdir()
    (outside / "regular.py").write_text("ground truth", encoding="utf-8")
    (data_dir / "offload").symlink_to(outside, target_is_directory=True)
    within = _confine_to_dir(str(data_dir))
    # lexically inside the allowed tree, but resolves outside it
    assert not within({"AbsolutePath": str(data_dir / "offload" / "regular.py")})
    assert not within({"AbsolutePath": str(data_dir / "offload")})


def test_view_file_predicate_cannot_read_the_request_or_session_state(
    tmp_path: Path,
) -> None:
    """request.json carries MCP auth headers, so it must be out of reach."""
    data_dir = tmp_path / ".antigravity"
    data_dir.mkdir()
    state_dir = tmp_path / ".antigravity-state"
    (state_dir / "session").mkdir(parents=True)
    request = state_dir / "request.json"
    request.write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {
                        "name": "secrets",
                        "url": "http://x/mcp/s",
                        "headers": {"Authorization": "Bearer super-secret"},
                        "tools": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    within = _confine_to_dir(str(data_dir))
    assert not within({"AbsolutePath": str(request)})
    assert not within({"AbsolutePath": str(state_dir / "runner.py")})
    assert not within({"AbsolutePath": str(state_dir / "session" / "conv.json")})
    assert not within({"AbsolutePath": str(state_dir)})


def test_view_file_predicate_records_path_argument_drift() -> None:
    """A renamed path argument must be reportable, not silently deny-all."""
    observed: set[str] = set()
    within = _confine_to_dir("/home/model/.antigravity", observed)
    assert not within({"FilePath": "/home/model/.antigravity/out.txt"})
    assert observed == {"FilePath"}


def test_reported_view_file_arg_drift_reads_the_result_line() -> None:
    stdout = json.dumps(
        {"conversation_id": "c1", "view_file_unexpected_arg_keys": ["FilePath"]}
    )
    assert _reported_view_file_arg_drift(_runner_result_line(stdout)) == ["FilePath"]
    assert _reported_view_file_arg_drift({"conversation_id": "c1"}) == []
    assert _reported_view_file_arg_drift(_runner_result_line("no json")) == []

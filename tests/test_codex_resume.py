from asyncio import CancelledError
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest
from inspect_ai.agent import AgentAttempts, AgentState, as_tool
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.scorer import Score
from inspect_ai.tool import MCPServerConfigHTTP
from inspect_ai.util import (
    Checkpointer,
    ExecCompleted,
    ExecOutput,
    ExecRemoteProcess,
    ExecRemoteStreamingOptions,
    ExecResult,
    ExecStdout,
    LimitExceededError,
    SandboxEnvironment,
    Store,
    store,
    token_limit,
)
from inspect_ai.util._limit import record_model_usage
from inspect_ai.util._store import init_subtask_store
from inspect_swe import codex_cli
from inspect_swe._codex_cli import codex_cli as adapter
from inspect_swe._codex_cli._events.consumer import CodexConsumer

WORKSPACE = "/workspace"
CALLER_HOME = "/workspace/codex data"
SESSION_ID = "18e430c0-c8b0-4370-bc9b-dc088173df61"


def rollout(home: str, session_id: str) -> str:
    return f"{home}/sessions/2026/12/12/rollout-2026-12-12T20-48-00-{session_id}.jsonl"


class CodexSandbox:
    def __init__(self) -> None:
        self.files = {f"{WORKSPACE}/AGENTS.md": "Workspace rules"}
        self.writes: list[str] = []
        self.launches: list[tuple[list[str], str]] = []
        self.checkpoint: dict[str, Any] = {}
        self.tracked: dict[str, Callable[[], Any]] = {}
        self.snapshots: list[dict[str, Any]] = []
        self.bridge_checkpointer: Checkpointer
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []
        self.install = AsyncMock(return_value="/bin/codex")
        self.sandbox = AsyncMock(spec=SandboxEnvironment)
        self.reported_id: str | None = None

    async def exec(self, cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[:2] == ["sh", "-c"] and "find_session_files" in cmd[2]:
            found = next(
                (
                    path
                    for path in self.files
                    if path.startswith(f"{cmd[4]}/")
                    and any(
                        PurePosixPath(path).match(cmd[i + 1])
                        for i, arg in enumerate(cmd)
                        if arg == "-name"
                    )
                ),
                "",
            )
            return ExecResult(True, 0, found, "")
        if cmd[-1].startswith("eval echo "):
            return ExecResult(True, 0, cmd[-1].split('"')[1], "")
        return ExecResult(True, 0, "", "")

    async def write_file(
        self, file: str, contents: str, *, user: str | None = None
    ) -> None:
        self.files[file] = contents
        self.writes.append(file)

    async def exec_remote(
        self,
        cmd: list[str],
        options: ExecRemoteStreamingOptions,
    ) -> AsyncIterator[ExecOutput]:
        assert options.env is not None
        home = options.env["CODEX_HOME"]
        self.launches.append((cmd, home))
        session_id = cmd[-2] if cmd[-3] == "resume" else str(uuid4())
        self.files.setdefault(rollout(home, session_id), "Native session")
        reported = session_id if self.reported_id is None else self.reported_id

        async def events() -> AsyncIterator[ExecOutput]:
            yield ExecStdout(data='{"type":"thread.started",')
            yield ExecStdout(data=f'"thread_id":"{reported}"}}\n')
            yield ExecCompleted(exit_code=0)

        return events()

    def track(self, key: str, getter: Callable[[], Any], initial: Any, **_: Any) -> Any:
        self.tracked[key] = getter
        return self.checkpoint.get(key, initial)

    async def tick(self) -> None:
        self.snapshots.append({key: get() for key, get in self.tracked.items()})


@pytest.fixture
def codex_sandbox(monkeypatch: pytest.MonkeyPatch) -> CodexSandbox:
    init_transcript(Transcript())
    init_subtask_store(Store())
    stub = CodexSandbox()
    sandbox = stub.sandbox
    sandbox.exec.side_effect = stub.exec
    sandbox.write_file.side_effect = stub.write_file
    sandbox.exec_remote.side_effect = stub.exec_remote

    @asynccontextmanager
    async def fake_checkpointer() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            attempt="resume" if stub.checkpoint else "initial",
            track=stub.track,
            tick=stub.tick,
        )

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        stub.bridge_checkpointer = kwargs["checkpointer"]
        yield SimpleNamespace(
            state=state, port=kwargs["port"], mcp_server_configs=stub.mcp_server_configs
        )

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: sandbox)
    monkeypatch.setattr(adapter, "checkpointer", fake_checkpointer)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(adapter, "ensure_agent_binary_installed", stub.install)
    monkeypatch.setattr(
        adapter, "codex_binary_version", AsyncMock(return_value="0.174.0")
    )
    monkeypatch.setattr(
        adapter, "_resolve_codex_model_checked", AsyncMock(return_value="gpt-6-luna")
    )
    return stub


def first_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Caller rules"),
            ChatMessageUser(content="First task"),
        ]
    )


async def test_codex_writes_private_home_as_the_agent_user(
    codex_sandbox: CodexSandbox,
) -> None:
    await codex_cli(cwd="/home/worker", user="worker", home_dir="/home/worker/codex")(
        first_turn()
    )
    assert {
        call.args[0]: call.kwargs.get("user")
        for call in codex_sandbox.sandbox.write_file.await_args_list
    } == {
        "/home/worker/codex/AGENTS.md": "worker",
        "/home/worker/codex/config.toml": "worker",
    }


def followup_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Instructions observed by the bridge"),
            ChatMessageUser(content="First task"),
            ChatMessageAssistant(content="First answer"),
            ChatMessageUser(content="Second task"),
        ]
    )


async def test_codex_homes_isolate_agents_and_preserve_workspace(
    codex_sandbox: CodexSandbox,
) -> None:
    for home in (None, None, CALLER_HOME):
        await codex_cli(cwd=WORKSPACE, home_dir=home)(first_turn())

    alice, ben, caller = [home for _, home in codex_sandbox.launches]
    assert alice != ben
    assert all(home.startswith(f"{WORKSPACE}/.codex/inspect-") for home in (alice, ben))
    assert caller == CALLER_HOME
    assert codex_sandbox.files[f"{WORKSPACE}/AGENTS.md"] == "Workspace rules"
    for home in (alice, ben, caller):
        assert codex_sandbox.files[f"{home}/AGENTS.md"] == "Caller rules"
        assert f"{home}/config.toml" in codex_sandbox.files


@pytest.mark.parametrize("used_parent", [False, True])
async def test_codex_isolates_one_agent_across_stores(
    codex_sandbox: CodexSandbox, used_parent: bool
) -> None:
    agent = codex_cli(cwd=WORKSPACE)
    if used_parent:
        await agent(first_turn())
    stores = [deepcopy(store()), deepcopy(store())]
    for branch in stores:
        init_subtask_store(branch)
        await agent(first_turn())

    homes = [home for _, home in codex_sandbox.launches]
    assert len(set(homes)) == len(homes)
    for branch, home in zip(stores, homes[-2:], strict=True):
        init_subtask_store(branch)
        await agent(followup_turn())
        cmd, resumed_home = codex_sandbox.launches[-1]
        assert resumed_home == home
        assert cmd[-3] == "resume"
        assert rollout(home, cmd[-2]) in codex_sandbox.files
        assert codex_sandbox.writes.count(f"{home}/AGENTS.md") == 1


async def test_codex_followup_resumes_owned_session(
    codex_sandbox: CodexSandbox,
) -> None:
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME)
    await agent(first_turn())
    owned = next(path for path in codex_sandbox.files if "/sessions/" in path)
    session_id = PurePosixPath(owned).stem[-36:]
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Another session"
    await agent(followup_turn())

    cmd, home = codex_sandbox.launches[-1]
    assert home == CALLER_HOME
    assert cmd[-3:] == ["resume", session_id, "Second task"]


async def test_codex_refuses_session_removed_during_setup(
    codex_sandbox: CodexSandbox,
) -> None:
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME)
    await agent(first_turn())
    (journal,) = [path for path in codex_sandbox.files if path.endswith(".jsonl")]

    async def write_and_remove(
        file: str, contents: str, *, user: str | None = None
    ) -> None:
        await codex_sandbox.write_file(file, contents, user=user)
        if file.endswith("/config.toml"):
            codex_sandbox.files.pop(journal, None)

    codex_sandbox.sandbox.write_file.side_effect = write_and_remove
    with pytest.raises(
        RuntimeError, match="Cannot resume Codex: session .* is missing"
    ):
        await agent(followup_turn())
    assert len(codex_sandbox.launches) == 1


async def test_codex_refuses_retry_if_rollout_disappears_during_mcp_readiness(
    codex_sandbox: CodexSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_sandbox.mcp_server_configs = [
        MCPServerConfigHTTP(name="tools", type="http", url="http://localhost:3000")
    ]

    async def wait(*args: Any, **kwargs: Any) -> None:
        if codex_sandbox.launches:
            (rollout_path,) = [
                path for path in codex_sandbox.files if path.endswith(".jsonl")
            ]
            del codex_sandbox.files[rollout_path]

    monkeypatch.setattr(adapter, "wait_for_mcp_endpoints", wait)
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value=0)]))
    agent = codex_cli(
        cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message="Retry")
    )
    with pytest.raises(
        RuntimeError, match="Cannot resume Codex: session .* is missing"
    ):
        await agent(first_turn())
    assert len(codex_sandbox.launches) == 1


@pytest.mark.parametrize(
    ("home_dir", "env", "expected_home"),
    [
        (None, None, f"{WORKSPACE}/.codex"),
        (CALLER_HOME, None, CALLER_HOME),
        (CALLER_HOME, {"CODEX_HOME": "/custom"}, "/custom"),
    ],
)
async def test_codex_centaur_stages_rules_with_existing_transcript(
    codex_sandbox: CodexSandbox,
    monkeypatch: pytest.MonkeyPatch,
    home_dir: str | None,
    env: dict[str, str] | None,
    expected_home: str,
) -> None:
    centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_codex_cli_centaur", centaur)
    await codex_cli(cwd=WORKSPACE, home_dir=home_dir, env=env, centaur=True)(
        followup_turn()
    )
    (call,) = centaur.await_args_list
    assert call.kwargs["agent_env"]["CODEX_HOME"] == expected_home
    assert codex_sandbox.files[f"{expected_home}/AGENTS.md"] == (
        "Instructions observed by the bridge"
    )


@pytest.mark.parametrize("reported", ["", "c1fc0750-7f66-48c2-839a-91b072197df0"])
async def test_codex_checks_reported_resume_id(
    codex_sandbox: CodexSandbox, reported: str
) -> None:
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Existing session"
    codex_sandbox.reported_id = reported
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)
    if reported:
        with pytest.raises(RuntimeError, match=f"expected session {SESSION_ID}"):
            await agent(first_turn())
    else:
        await agent(first_turn())


async def test_codex_lookup_preserves_inspection_error(
    codex_sandbox: CodexSandbox,
) -> None:
    async def exec(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[:2] == ["sh", "-c"] and "find_session_files" in cmd[2]:
            return ExecResult(False, 1, "", "Permission denied")
        return await codex_sandbox.exec(cmd, **kwargs)

    codex_sandbox.sandbox.exec.side_effect = exec
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)
    with pytest.raises(
        RuntimeError, match="failed to inspect sessions.*Permission denied"
    ):
        await agent(first_turn())
    assert not codex_sandbox.launches


async def test_codex_canonicalizes_reported_uuid(codex_sandbox: CodexSandbox) -> None:
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Existing session"
    codex_sandbox.reported_id = SESSION_ID.upper()
    await codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)(
        first_turn()
    )


async def test_codex_refuses_invalid_new_thread_id(codex_sandbox: CodexSandbox) -> None:
    codex_sandbox.reported_id = "invalid"
    with pytest.raises(RuntimeError, match="native session ID"):
        await codex_cli(cwd=WORKSPACE)(first_turn())
    assert not any(key.startswith("codex_cli_session_id_") for key in store().keys())


async def test_codex_poll_timeout_kills_process_and_keeps_reported_id(
    codex_sandbox: CodexSandbox,
) -> None:
    process = MagicMock(spec=ExecRemoteProcess)
    process.__aiter__.side_effect = lambda: process
    process.__anext__.side_effect = [
        ExecStdout(data=f'{{"type":"thread.started","thread_id":"{SESSION_ID}"}}\n'),
        TimeoutError("sandbox poll timed out"),
    ]
    remote = codex_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = process

    with pytest.raises(TimeoutError, match="sandbox poll timed out"):
        await codex_cli(cwd=WORKSPACE)(first_turn())

    process.kill.assert_awaited_once_with()
    (owned_key,) = [
        key for key in store().keys() if key.startswith("codex_cli_session_id_")
    ]
    assert store().get(owned_key) == SESSION_ID


async def test_failed_fresh_call_preserves_the_previous_codex_home(
    codex_sandbox: CodexSandbox,
) -> None:
    agent = codex_cli(cwd=WORKSPACE)
    await agent(first_turn())
    _, home = codex_sandbox.launches[-1]
    codex_sandbox.reported_id = "invalid"
    with pytest.raises(RuntimeError, match="native session ID"):
        await agent(first_turn())
    codex_sandbox.reported_id = None
    await agent(followup_turn())
    cmd, resumed_home = codex_sandbox.launches[-1]
    assert resumed_home == home
    assert cmd[-3] == "resume"


@pytest.mark.parametrize("home_dir", [CALLER_HOME, None])
async def test_codex_tool_starts_a_fresh_session_on_each_call(
    codex_sandbox: CodexSandbox, home_dir: str | None
) -> None:
    tool = as_tool(
        codex_cli(cwd=WORKSPACE, home_dir=home_dir, system_prompt="Caller rules")
    )
    await tool("First task")
    await tool("Second task")

    [(first, home), (second, second_home)] = codex_sandbox.launches
    assert (first[-1], second[-1]) == ("First task", "Second task")
    assert all("resume" not in cmd for cmd in (first, second))
    if home_dir is None:
        assert home != second_home
    else:
        assert home == second_home == home_dir
    for path in {home, second_home}:
        calls = 1 if home_dir is None else 2
        assert codex_sandbox.writes.count(f"{path}/AGENTS.md") == calls
        assert (
            sum(file.startswith(f"{path}/sessions/") for file in codex_sandbox.files)
            == calls
        )


async def test_empty_codex_home_preserves_workspace(
    codex_sandbox: CodexSandbox,
) -> None:
    await codex_cli(cwd=WORKSPACE, env={"CODEX_HOME": ""})(first_turn())

    [(_, home)] = codex_sandbox.launches
    assert home.startswith(f"{WORKSPACE}/.codex/inspect-")
    assert codex_sandbox.files[f"{WORKSPACE}/AGENTS.md"] == "Workspace rules"
    assert codex_sandbox.files[f"{home}/AGENTS.md"] == "Caller rules"
    assert codex_sandbox.writes == [f"{home}/AGENTS.md", f"{home}/config.toml"]


@pytest.mark.parametrize("exit_code", [None, 0], ids=["killed", "empty-id"])
async def test_codex_cleans_up_stream_without_a_session_id(
    codex_sandbox: CodexSandbox, monkeypatch: pytest.MonkeyPatch, exit_code: int | None
) -> None:
    async def events() -> AsyncIterator[ExecOutput]:
        yield ExecStdout(data='{"type":"thread.started","thread_id":""}\n')
        if exit_code is not None:
            yield ExecCompleted(exit_code=exit_code)

    reset = Mock()
    monkeypatch.setattr(CodexConsumer, "reset", reset)
    remote = codex_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()

    error = (
        "without reporting an exit status" if exit_code is None else "native session ID"
    )
    with pytest.raises(RuntimeError, match=error):
        await codex_cli(cwd=WORKSPACE)(first_turn())

    reset.assert_called_once_with()
    assert not any(key.startswith("codex_cli_session_id_") for key in store().keys())


async def test_codex_reuses_first_instruction_carrier(
    codex_sandbox: CodexSandbox,
) -> None:
    agent = codex_cli(
        cwd=WORKSPACE, home_dir=CALLER_HOME, system_prompt="Additional rules"
    )
    await agent(first_turn())
    await agent(followup_turn())

    carrier = f"{CALLER_HOME}/AGENTS.md"
    assert codex_sandbox.writes.count(carrier) == 1
    assert codex_sandbox.files[carrier] == "Caller rules\n\nAdditional rules"


@pytest.mark.parametrize("suffix", ["", ".zst"])
async def test_codex_attaches_to_existing_session(
    codex_sandbox: CodexSandbox, suffix: str
) -> None:
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID) + suffix] = "Existing session"
    carrier = f"{CALLER_HOME}/AGENTS.md"
    codex_sandbox.files[carrier] = "Original rules"
    await codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)(
        first_turn()
    )
    [(cmd, home)] = codex_sandbox.launches
    assert home == CALLER_HOME
    assert cmd[-3:] == ["resume", SESSION_ID, "First task"]
    assert carrier not in codex_sandbox.writes


@pytest.mark.parametrize("case", ["orphan", "deleted"])
async def test_codex_refuses_missing_session(
    codex_sandbox: CodexSandbox, case: str
) -> None:
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME)
    if case == "deleted":
        await agent(first_turn())
        owned = next(path for path in codex_sandbox.files if "/sessions/" in path)
        codex_sandbox.files[owned + ".bak"] = codex_sandbox.files.pop(owned)
    else:
        codex_sandbox.install.side_effect = RuntimeError("installer unavailable")
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Unrelated session"
    launches_before = len(codex_sandbox.launches)

    with pytest.raises(RuntimeError, match="Cannot resume Codex"):
        await agent(followup_turn())
    assert len(codex_sandbox.launches) == launches_before
    if case == "orphan":
        codex_sandbox.install.assert_not_awaited()


async def test_codex_tool_retries_attachment_after_interrupted_setup(
    codex_sandbox: CodexSandbox,
) -> None:
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Existing session"
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)
    tool = as_tool(agent)

    # config.toml is written after the first rollout check but before launch.
    codex_sandbox.sandbox.write_file.side_effect = CancelledError
    with pytest.raises(CancelledError):
        await tool("Attach")
    codex_sandbox.sandbox.write_file.side_effect = codex_sandbox.write_file
    await tool("Retry")

    [(cmd, home)] = codex_sandbox.launches
    assert home == CALLER_HOME
    assert cmd[-3:] == ["resume", SESSION_ID, "Retry"]


async def test_codex_tool_attaches_only_on_the_first_call(
    codex_sandbox: CodexSandbox,
) -> None:
    codex_sandbox.files[rollout(CALLER_HOME, SESSION_ID)] = "Existing session"
    agent = codex_cli(cwd=WORKSPACE, home_dir=CALLER_HOME, resume_session_id=SESSION_ID)
    tool = as_tool(agent)
    await tool("Attach")
    await tool("Start fresh")
    await agent(followup_turn())

    [(attached, _), (fresh, _), (continued, _)] = codex_sandbox.launches
    assert attached[-3:] == ["resume", SESSION_ID, "Attach"]
    assert "resume" not in fresh
    assert continued[-3] == "resume"
    assert continued[-2] != SESSION_ID
    assert rollout(CALLER_HOME, continued[-2]) in codex_sandbox.files


async def test_codex_checkpoints_only_after_the_session_id_is_known(
    codex_sandbox: CodexSandbox,
) -> None:
    async def delayed_stdout(
        cmd: list[str], options: ExecRemoteStreamingOptions
    ) -> AsyncIterator[ExecOutput]:
        stream = await codex_sandbox.exec_remote(cmd, options)
        cp = codex_sandbox.bridge_checkpointer
        # Two generations finish before the sandbox delivers thread.started.
        await cp.tick()
        await cp.tick()
        assert len(codex_sandbox.snapshots) == (2 if codex_sandbox.checkpoint else 0)

        async def events() -> AsyncIterator[ExecOutput]:
            async for event in stream:
                if isinstance(event, ExecCompleted):
                    await cp.tick()
                    await cp.tick()
                yield event

        return events()

    codex_sandbox.sandbox.exec_remote.side_effect = delayed_stdout
    await codex_cli(cwd=WORKSPACE)(first_turn())
    _, home = codex_sandbox.launches[-1]
    owned = next(path for path in codex_sandbox.files if "/sessions/" in path)
    session_id = PurePosixPath(owned).stem[-36:]
    codex_sandbox.checkpoint = codex_sandbox.snapshots[0]
    codex_sandbox.snapshots.clear()
    init_subtask_store(Store())
    await codex_cli(cwd=WORKSPACE)(followup_turn())

    cmd, restored_home = codex_sandbox.launches[-1]
    assert restored_home == home
    assert cmd[-3:] == ["resume", session_id, "Second task"]
    assert codex_sandbox.writes.count(f"{home}/AGENTS.md") == 1


async def test_codex_skips_launch_at_reached_token_limit(
    codex_sandbox: CodexSandbox,
) -> None:
    with token_limit(1):
        record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            await codex_cli(cwd=WORKSPACE)(first_turn())

    codex_sandbox.install.assert_not_awaited()
    assert not codex_sandbox.launches

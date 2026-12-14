import asyncio
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai.agent import Agent, AgentAttempts, AgentState
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import Score
from inspect_ai.tool import MCPServerConfigHTTP
from inspect_ai.util import (
    ExecCompleted,
    ExecOutput,
    ExecRemoteStreamingOptions,
    ExecResult,
    SandboxEnvironment,
    Store,
    store,
)
from inspect_ai.util._store import init_subtask_store
from inspect_swe import claude_code
from inspect_swe._claude_code import claude_code as adapter

SAVED_ID = "18e430c0-c8b0-4370-bc9b-dc088173df61"


class ClaudeSandbox:
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.project = cwd / "claude data" / "projects" / "-workspace"
        self.project.mkdir(parents=True)
        self.sandbox = AsyncMock(spec=SandboxEnvironment)
        self.sandbox.exec.side_effect = self.exec
        self.sandbox.exec_remote.side_effect = self.exec_remote
        self.launches: list[list[str]] = []
        self.on_launch = AsyncMock(return_value=0)
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []

    def journal(self, session_id: str) -> Path:
        return self.project / f"{session_id}.jsonl"

    async def exec(
        self, cmd: list[str], *, cwd: str, user: str | None, env: dict[str, str]
    ) -> ExecResult[str]:
        result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    async def exec_remote(
        self,
        cmd: list[str],
        options: ExecRemoteStreamingOptions,
        stream: bool,
    ) -> AsyncIterator[ExecOutput]:
        self.launches.append(cmd[5:])
        flag, session_id = cmd[5:7]
        if flag == "--session-id":
            self.journal(session_id).touch()
        exit_code = await self.on_launch(flag, session_id)

        async def events() -> AsyncIterator[ExecOutput]:
            yield ExecCompleted(exit_code=exit_code)

        return events()

    def agent(self, **kwargs: Any) -> Agent:
        return claude_code(
            model="mockllm/model",
            cwd=str(self.cwd),
            env={"CLAUDE_CONFIG_DIR": "claude data"},
            **kwargs,
        )


@pytest.fixture
def claude_sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ClaudeSandbox:
    init_transcript(Transcript())
    init_subtask_store(Store())
    stub = ClaudeSandbox(tmp_path)

    @asynccontextmanager
    async def fake_checkpointer() -> AsyncIterator[SimpleNamespace]:
        saved = store().get("checkpoint_session_id")

        def track(key: str, getter: Callable[[], Any], initial: Any) -> Any:
            if key == "claude_code_session_id" and saved is not None:
                return saved
            return initial

        yield SimpleNamespace(attempt="resume" if saved else "initial", track=track)

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            state=state, port=kwargs["port"], mcp_server_configs=stub.mcp_server_configs
        )

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: stub.sandbox)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(adapter, "checkpointer", fake_checkpointer)
    monkeypatch.setattr(
        adapter, "ensure_agent_binary_installed", AsyncMock(return_value="claude")
    )
    monkeypatch.setattr(adapter, "_seed_claude_config", AsyncMock())
    return stub


def first_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Caller rules"),
            ChatMessageUser(content="First task"),
        ]
    )


def followup_turn() -> AgentState:
    state = first_turn()
    state.messages.extend(
        [
            ChatMessageAssistant(content="First answer"),
            ChatMessageUser(content="Second task"),
        ]
    )
    return state


async def test_claude_code_resumes_each_samples_own_session(
    claude_sandbox: ClaudeSandbox,
) -> None:
    first = claude_sandbox.agent()
    second = claude_sandbox.agent()
    sample_a, sample_b = Store(), Store()
    for turn in (first_turn, followup_turn):
        for run, sample in [(first, sample_a), (first, sample_b), (second, sample_a)]:
            init_subtask_store(sample)
            await run(turn())

    starts = claude_sandbox.launches[:3]
    assert len({launch[1] for launch in starts}) == 3
    assert [launch[:2] for launch in claude_sandbox.launches[3:]] == [
        ["--resume", launch[1]] for launch in starts
    ]


async def test_claude_code_fresh_call_starts_a_new_session(
    claude_sandbox: ClaudeSandbox,
) -> None:
    run = claude_sandbox.agent()
    await run(first_turn())
    await run(first_turn())

    first, second = claude_sandbox.launches
    assert first[0] == second[0] == "--session-id"
    assert first[1] != second[1]


@pytest.mark.parametrize("blocked", [True, False], ids=["limit", "exec"])
async def test_claude_code_failed_fresh_launch_preserves_owner(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch, blocked: bool
) -> None:
    run = claude_sandbox.agent()
    await run(first_turn())
    owned = claude_sandbox.launches[0][1]

    with monkeypatch.context() as launch:
        if blocked:
            launch.setattr(
                adapter,
                "check_agent_launch_limits",
                Mock(side_effect=[None, RuntimeError("launch blocked")]),
            )
        else:
            launch.setattr(
                claude_sandbox.sandbox.exec_remote,
                "side_effect",
                RuntimeError("launch blocked"),
            )
        with pytest.raises(RuntimeError, match="launch blocked"):
            await run(first_turn())

    await run(followup_turn())
    assert claude_sandbox.launches[-1][:2] == ["--resume", owned]


async def test_claude_code_refuses_session_removed_while_waiting_for_mcp(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_sandbox.mcp_server_configs = [
        MCPServerConfigHTTP(name="tool", type="http", url="http://localhost:3000")
    ]
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value=0)]))

    async def wait(*args: Any, **kwargs: Any) -> None:
        if claude_sandbox.launches:
            claude_sandbox.journal(claude_sandbox.launches[0][1]).unlink()

    monkeypatch.setattr(adapter, "wait_for_mcp_endpoints", wait)
    run = claude_sandbox.agent(attempts=AgentAttempts(2, incorrect_message="Retry"))
    with pytest.raises(
        RuntimeError, match="Cannot resume Claude Code: session .* is missing"
    ):
        await run(first_turn())
    assert len(claude_sandbox.launches) == 1


async def test_claude_code_checkpoint_restore_preserves_another_samples_retry(
    claude_sandbox: ClaudeSandbox,
) -> None:
    run = claude_sandbox.agent()
    claude_sandbox.journal(SAVED_ID).touch()
    b_started = asyncio.Event()
    a_restored = asyncio.Event()

    async def on_launch(flag: str, session_id: str) -> int:
        if flag == "--session-id":
            b_started.set()
            await a_restored.wait()
            return 1
        return 0

    claude_sandbox.on_launch.side_effect = on_launch

    async def retry_b() -> None:
        init_subtask_store(Store())
        await run(first_turn())

    b_task = asyncio.create_task(retry_b())
    await asyncio.wait_for(b_started.wait(), timeout=5)
    store().set("checkpoint_session_id", SAVED_ID)
    try:
        await run(followup_turn())
    finally:
        a_restored.set()
        await asyncio.wait_for(b_task, timeout=5)
    store().delete("checkpoint_session_id")
    await run(followup_turn())

    first_b, restored_a, retry_b_launch, next_a = claude_sandbox.launches
    assert restored_a[:2] == next_a[:2] == ["--resume", SAVED_ID]
    assert retry_b_launch[:2] == ["--resume", first_b[1]]


@pytest.mark.parametrize("symlink", [False, True], ids=["directory", "symlink"])
async def test_claude_code_attaches_to_the_selected_session(
    claude_sandbox: ClaudeSandbox, symlink: bool
) -> None:
    claude_sandbox.journal(SAVED_ID).touch()
    if symlink:
        projects = claude_sandbox.project.parent
        target = projects.with_name("external projects")
        projects.rename(target)
        projects.symlink_to(target, target_is_directory=True)
    await claude_sandbox.agent(resume_session_id=SAVED_ID)(first_turn())

    [launch] = claude_sandbox.launches
    assert launch[:2] == ["--resume", SAVED_ID]
    assert launch[-2:] == ["--", "First task"]
    assert "--append-system-prompt" not in launch


@pytest.mark.parametrize("absent_root", [False, True], ids=["empty", "absent"])
async def test_claude_code_refuses_missing_explicit_session(
    claude_sandbox: ClaudeSandbox, absent_root: bool
) -> None:
    if absent_root:
        claude_sandbox.project.rmdir()
        claude_sandbox.project.parent.rmdir()
    run = claude_sandbox.agent(resume_session_id=SAVED_ID)
    with pytest.raises(
        RuntimeError, match=f"Cannot resume Claude Code: session {SAVED_ID} is missing"
    ):
        await run(first_turn())
    assert not claude_sandbox.launches


async def test_claude_code_refuses_missing_owner_before_installing(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(adapter, "ensure_agent_binary_installed", install)
    with pytest.raises(
        RuntimeError, match="Cannot resume Claude Code: no owned session ID"
    ):
        await claude_sandbox.agent()(followup_turn())
    install.assert_not_awaited()
    assert not claude_sandbox.launches


async def test_claude_code_reports_session_lookup_failure(
    claude_sandbox: ClaudeSandbox,
) -> None:
    claude_sandbox.sandbox.exec.side_effect = None
    claude_sandbox.sandbox.exec.return_value = ExecResult(
        False, 1, "", "Permission denied"
    )
    with pytest.raises(
        RuntimeError, match="failed to inspect sessions.*Permission denied"
    ):
        await claude_sandbox.agent(resume_session_id=SAVED_ID)(first_turn())
    assert not claude_sandbox.launches


@pytest.mark.parametrize(
    ("session_id", "centaur", "message"),
    [
        ("not-a-uuid", False, "valid native session ID"),
        (SAVED_ID, True, "headless mode"),
    ],
)
def test_claude_code_validates_resume_session_id(
    session_id: str, centaur: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        claude_code(resume_session_id=session_id, centaur=centaur)


@pytest.mark.parametrize("missing", ["selector", "journal"])
async def test_claude_code_refuses_missing_owned_session(
    claude_sandbox: ClaudeSandbox, missing: str
) -> None:
    run = claude_sandbox.agent()
    claude_sandbox.journal(SAVED_ID).touch()
    if missing == "journal":
        await run(first_turn())
        claude_sandbox.journal(claude_sandbox.launches[0][1]).unlink()
    launches = len(claude_sandbox.launches)

    with pytest.raises(RuntimeError, match="Cannot resume Claude Code"):
        await run(followup_turn())
    assert len(claude_sandbox.launches) == launches

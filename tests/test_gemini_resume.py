import importlib
import json
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import anyio
import pytest
from inspect_ai.agent import AgentAttempts, AgentState
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.scorer import Score
from inspect_ai.tool import MCPServerConfigHTTP, MCPServerConfigStdio
from inspect_ai.util import (
    ExecCompleted,
    ExecOutput,
    ExecRemoteProcess,
    ExecRemoteStreamingOptions,
    ExecResult,
    ExecStderr,
    ExecStdout,
    LimitExceededError,
    SandboxEnvironment,
    Store,
    store,
    token_limit,
)
from inspect_ai.util._limit import record_model_usage
from inspect_ai.util._store import init_subtask_store
from inspect_swe import gemini_cli

adapter = importlib.import_module("inspect_swe._gemini_cli.gemini_cli")

WORKSPACE = "/workspace"
CALLER_HOME = "/home/user/gemini config"


class GeminiSandbox:
    def __init__(self) -> None:
        self.sandbox = AsyncMock(spec=SandboxEnvironment)
        self.files = {f"{WORKSPACE}/GEMINI.md": "Workspace rules"}
        self.writes: list[str] = []
        self.session_roots: dict[str, str] = {}
        self.launches: list[tuple[list[str], str, str]] = []
        self.sessions: set[tuple[str, str, str]] = set()
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []

    async def exec(self, cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[:2] == ["test", "-f"]:
            exists = cmd[2] in self.files
            return ExecResult(exists, int(not exists), "", "")
        if cmd[0] == "readlink":
            target = self.session_roots.get(cmd[1])
            return ExecResult(target is not None, int(target is None), target or "", "")
        if cmd[0] == "cp":
            self.files[f"{cmd[2]}/GEMINI.md"] = self.files[cmd[1]]
            return ExecResult(True, 0, "", "")
        if cmd[0] == "ln":
            self.session_roots[cmd[-1]] = cmd[-2]
            return ExecResult(True, 0, "", "")
        if cmd[0] == "/bin/node":
            root, sid, discover = cmd[-3:]
            if target := self.session_roots.get(f"{root}/.gemini/tmp"):
                root = str(PurePosixPath(target).parents[1])
            homes = {
                home
                for home, session, project in self.sessions
                if session == sid
                and project == kwargs["cwd"]
                and (str(PurePosixPath(home).parent) if discover == "1" else home)
                == root
            }
            return ExecResult(True, 0, json.dumps(sorted(homes)), "")
        return ExecResult(True, 0, "/home/user", "")

    async def write_file(self, file: str, contents: str, **kwargs: Any) -> None:
        self.files[file] = contents
        self.writes.append(file)

    async def exec_remote(
        self,
        cmd: list[str],
        options: ExecRemoteStreamingOptions,
    ) -> AsyncIterator[ExecOutput]:
        assert options.env is not None and options.cwd is not None
        home = options.env["GEMINI_CLI_HOME"]
        sid = cmd[cmd.index("--resume") + 1] if "--resume" in cmd else str(uuid4())
        self.launches.append((cmd, home, sid))
        root = self.session_roots.get(f"{home}/.gemini/tmp", f"{home}/.gemini/tmp")
        self.sessions.add((str(PurePosixPath(root).parents[1]), sid, options.cwd))

        async def events() -> AsyncIterator[ExecOutput]:
            yield ExecStdout(data='{"type":"init",')
            yield ExecStdout(data=f'"session_id":"{sid}"}}\n')
            yield ExecCompleted(exit_code=0)

        return events()


@pytest.fixture
def gemini_sandbox(monkeypatch: pytest.MonkeyPatch) -> GeminiSandbox:
    init_transcript(Transcript())
    init_subtask_store(Store())
    stub = GeminiSandbox()
    sandbox = stub.sandbox
    sandbox.exec.side_effect = stub.exec
    sandbox.write_file.side_effect = stub.write_file
    sandbox.exec_remote.side_effect = stub.exec_remote

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            state=state, port=kwargs["port"], mcp_server_configs=stub.mcp_server_configs
        )

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: sandbox)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(
        adapter,
        "ensure_gemini_cli_setup",
        AsyncMock(return_value=("/bin/gemini", "/bin/node")),
    )
    return stub


def first_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Caller rules"),
            ChatMessageUser(content="First task"),
        ]
    )


def followup_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Instructions observed by the bridge"),
            ChatMessageUser(content="First task"),
            ChatMessageAssistant(content="First answer"),
            ChatMessageUser(content="Second task"),
        ]
    )


async def test_gemini_settings_are_private_to_each_agent(
    gemini_sandbox: GeminiSandbox,
) -> None:
    for name in ("alice", "ben"):
        agent = gemini_cli(
            cwd=WORKSPACE,
            mcp_servers=[MCPServerConfigStdio(name=name, command="serve")],
        )
        await agent(first_turn())

    [(_, alice, _), (_, ben, _)] = gemini_sandbox.launches
    assert alice != ben
    for name, home in (("alice", alice), ("ben", ben)):
        settings = json.loads(gemini_sandbox.files[f"{home}/.gemini/settings.json"])
        assert set(settings["mcpServers"]) == {name}
    assert "/home/user/.gemini/settings.json" not in gemini_sandbox.writes


@pytest.mark.parametrize("centaur", [False, True])
async def test_gemini_preserves_existing_profile(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch, centaur: bool
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    home = f"{WORKSPACE}/existing profile"
    settings = f"{home}/.gemini/settings.json"
    original = '{"hooks":{},"ui":{"theme":"Default"}}'
    gemini_sandbox.files[settings] = original
    agent = gemini_cli(
        cwd=WORKSPACE, env={"GEMINI_CLI_HOME": "existing profile"}, centaur=centaur
    )
    await agent(first_turn())
    assert gemini_sandbox.files[settings] == original
    if centaur:
        launch = run_centaur.call_args.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    else:
        await agent(followup_turn())
        assert gemini_sandbox.files[settings] == original
        (first, second) = gemini_sandbox.launches
        assert first[2] == second[2]
        launch = second[1]
    assert (
        gemini_sandbox.session_roots[f"{launch}/.gemini/tmp"] == f"{home}/.gemini/tmp"
    )
    generated = json.loads(gemini_sandbox.files[f"{launch}/.gemini/settings.json"])
    assert generated["privacy"]["usageStatisticsEnabled"] is False


async def test_gemini_relative_home_is_anchored_to_the_workspace(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE, env={"HOME": "relative"})(first_turn())
    [launch] = gemini_sandbox.sandbox.exec_remote.await_args_list
    env = launch.kwargs["options"].env
    assert env["HOME"] == f"{WORKSPACE}/relative"
    assert env["GEMINI_CLI_HOME"].startswith(f"{WORKSPACE}/relative/.inspect-gemini/")


async def test_gemini_empty_home_preserves_the_detected_home(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE, env={"HOME": ""})(first_turn())

    [launch] = gemini_sandbox.sandbox.exec_remote.await_args_list
    env = launch.kwargs["options"].env
    assert env["HOME"] == "/home/user"
    assert env["GEMINI_CLI_HOME"].startswith("/home/user/.inspect-gemini/")


async def test_gemini_resumes_the_owned_session_after_another_agent_runs(
    gemini_sandbox: GeminiSandbox,
) -> None:
    alice = gemini_cli(cwd=WORKSPACE)
    await alice(first_turn())
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    await alice(followup_turn())

    _, alice_home, alice_id = gemini_sandbox.launches[0]
    assert gemini_sandbox.launches[1][2] != alice_id
    cmd, home, sid = gemini_sandbox.launches[-1]
    assert home == alice_home
    assert sid == alice_id
    assert cmd[-3:] == ["--resume", alice_id, "Second task"]


async def test_gemini_refuses_session_removed_during_setup(
    gemini_sandbox: GeminiSandbox,
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    await agent(first_turn())

    async def write_and_remove(file: str, contents: str, **kwargs: Any) -> None:
        await gemini_sandbox.write_file(file, contents, **kwargs)
        if file.endswith("/settings.json"):
            gemini_sandbox.sessions.clear()

    gemini_sandbox.sandbox.write_file.side_effect = write_and_remove
    with pytest.raises(
        RuntimeError, match="Cannot resume Gemini: session .* is missing"
    ):
        await agent(followup_turn())
    assert len(gemini_sandbox.launches) == 1


async def test_gemini_refuses_retry_if_journal_disappears_during_mcp_readiness(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_sandbox.mcp_server_configs = [
        MCPServerConfigHTTP(name="tools", type="http", url="http://localhost:3000")
    ]

    async def wait(*args: Any, **kwargs: Any) -> None:
        if gemini_sandbox.launches:
            gemini_sandbox.sessions.clear()

    monkeypatch.setattr(adapter, "wait_for_mcp_endpoints", wait)
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value=0)]))
    agent = gemini_cli(
        cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message="Retry")
    )
    with pytest.raises(
        RuntimeError, match="Cannot resume Gemini: session .* is missing"
    ):
        await agent(first_turn())
    assert len(gemini_sandbox.launches) == 1


async def test_gemini_retries_the_owned_session(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value="I")]))
    await gemini_cli(
        cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message="Retry")
    )(first_turn())

    [(_, home, sid), (retry, retry_home, retry_id)] = gemini_sandbox.launches
    assert (retry_home, retry_id) == (home, sid)
    assert retry[-3:] == ["--resume", sid, "Retry"]


async def test_gemini_delivers_caller_rules_in_the_home_instruction_file(
    gemini_sandbox: GeminiSandbox,
) -> None:
    agent = gemini_cli(cwd=WORKSPACE, system_prompt="Additional rules")
    await agent(first_turn())
    await agent(followup_turn())

    [(first, home, _), (second, _, _)] = gemini_sandbox.launches
    assert (first[-1], second[-1]) == ("First task", "Second task")
    carrier = f"{home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Caller rules\n\nAdditional rules"
    assert gemini_sandbox.files[f"{WORKSPACE}/GEMINI.md"] == "Workspace rules"


async def test_gemini_poll_timeout_kills_process_and_keeps_reported_id(
    gemini_sandbox: GeminiSandbox,
) -> None:
    session_id = str(uuid4())
    process = MagicMock(spec=ExecRemoteProcess)
    process.__aiter__.side_effect = lambda: process
    process.__anext__.side_effect = [
        ExecStdout(data=f'{{"type":"init","session_id":"{session_id}"}}\n'),
        TimeoutError("sandbox poll timed out"),
    ]
    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = process

    with pytest.raises(TimeoutError, match="sandbox poll timed out"):
        await gemini_cli(cwd=WORKSPACE)(first_turn())

    process.kill.assert_awaited_once_with()
    (owned_key,) = [
        key for key in store().keys() if key.startswith("gemini_cli_session_id_")
    ]
    assert store().get(owned_key) == session_id


async def test_gemini_centaur_reuses_its_home_on_followup(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    agent = gemini_cli(cwd=WORKSPACE, centaur=True)
    await agent(first_turn())
    await agent(followup_turn())

    first, followup = run_centaur.await_args_list
    home = first.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    launch = followup.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    assert (
        gemini_sandbox.session_roots[f"{launch}/.gemini/tmp"] == f"{home}/.gemini/tmp"
    )
    assert gemini_sandbox.files[f"{launch}/.gemini/GEMINI.md"] == "Caller rules"
    carrier = f"{home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Caller rules"


@pytest.mark.parametrize("home", [None, CALLER_HOME], ids=["default", "caller"])
async def test_gemini_centaur_stages_rules_with_existing_transcript(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch, home: str | None
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    agent = gemini_cli(
        cwd=WORKSPACE, centaur=True, env={"GEMINI_CLI_HOME": home} if home else None
    )
    await agent(followup_turn())
    await agent(followup_turn())
    first, second = run_centaur.await_args_list
    first_home = first.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    second_home = second.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    assert (
        gemini_sandbox.session_roots[f"{second_home}/.gemini/tmp"]
        == f"{first_home}/.gemini/tmp"
    )
    assert (
        gemini_sandbox.files[f"{second_home}/.gemini/GEMINI.md"]
        == "Instructions observed by the bridge"
    )
    assert first_home == (home or "/home/user")
    carrier = f"{first_home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Instructions observed by the bridge"


@pytest.mark.parametrize("reported", [None, "c1fc0750-7f66-48c2-839a-91b072197df0"])
async def test_gemini_requires_matching_init_on_resume(
    gemini_sandbox: GeminiSandbox, reported: str | None
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    await agent(first_turn())

    async def events() -> AsyncIterator[ExecOutput]:
        if reported:
            yield ExecStdout(
                data=json.dumps({"type": "init", "session_id": reported}) + "\n"
            )
        yield ExecCompleted(exit_code=0)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()
    error = "expected session" if reported else "did not report its native session ID"
    with pytest.raises(RuntimeError, match=error):
        await agent(followup_turn())


async def test_gemini_stream_failure_preserves_stderr(
    gemini_sandbox: GeminiSandbox,
) -> None:
    async def events() -> AsyncIterator[ExecOutput]:
        yield ExecStdout(
            data=json.dumps({"type": "message", "content": "x" * 3000}) + "\n"
        )
        yield ExecStderr(data="Native failure")
        yield ExecCompleted(exit_code=1)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()
    with pytest.raises(RuntimeError, match="Native failure"):
        await gemini_cli(cwd=WORKSPACE)(first_turn())


@pytest.mark.parametrize(
    ("native_id", "exit_code", "error"),
    [
        ("", 7, "(?s)Error executing gemini cli agent 7:.*CLI fixture failed"),
        ("invalid", 0, "Gemini did not report its native session ID"),
    ],
    ids=["cli-error", "missing-valid-uuid"],
)
async def test_gemini_drains_stream_after_an_invalid_session_id(
    gemini_sandbox: GeminiSandbox, native_id: str, exit_code: int, error: str
) -> None:
    async def events() -> AsyncIterator[ExecOutput]:
        yield ExecStdout(
            data=json.dumps({"type": "init", "session_id": native_id}) + "\n"
        )
        yield ExecStderr(data="CLI fixture failed")
        yield ExecCompleted(exit_code=exit_code)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()

    with pytest.raises(RuntimeError, match=error):
        await gemini_cli(cwd=WORKSPACE)(first_turn())
    assert not any(key.startswith("gemini_cli_session_id_") for key in store().keys())


async def test_gemini_retries_attachment_after_interrupted_setup(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    [(_, home, sid)] = gemini_sandbox.launches
    agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
    gemini_sandbox.sandbox.write_file.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        await agent(first_turn())
    gemini_sandbox.sandbox.write_file.side_effect = gemini_sandbox.write_file
    await agent(first_turn())
    assert len(gemini_sandbox.launches) == 2
    cmd, retry_home, retry_id = gemini_sandbox.launches[-1]
    assert cmd[-3:] == ["--resume", sid, "First task"]
    assert (retry_home, retry_id) == (home, sid)


@pytest.mark.parametrize("managed_home", [False, True], ids=["caller-home", "managed"])
async def test_gemini_attaches_to_an_existing_native_session(
    gemini_sandbox: GeminiSandbox, managed_home: bool
) -> None:
    env = None if managed_home else {"GEMINI_CLI_HOME": CALLER_HOME}
    await gemini_cli(cwd=WORKSPACE, env=env)(first_turn())
    _, home, sid = gemini_sandbox.launches[-1]

    agent = gemini_cli(cwd=WORKSPACE, env=env, resume_session_id=sid)
    await agent(first_turn())

    cmd, attached_home, attached_sid = gemini_sandbox.launches[-1]
    assert attached_sid == sid
    assert (
        gemini_sandbox.session_roots.get(
            f"{attached_home}/.gemini/tmp", f"{attached_home}/.gemini/tmp"
        )
        == f"{home}/.gemini/tmp"
    )
    assert gemini_sandbox.files[f"{attached_home}/.gemini/GEMINI.md"] == "Caller rules"
    assert cmd[-3:] == ["--resume", sid, "First task"]
    assert gemini_sandbox.writes.count(f"{home}/.gemini/GEMINI.md") == 1

    fresh = first_turn()
    fresh.messages[0] = ChatMessageSystem(content="Independent rules")
    await agent(fresh)
    fresh_cmd, fresh_home, fresh_id = gemini_sandbox.launches[-1]
    assert "--resume" not in fresh_cmd
    assert fresh_id != sid
    assert (fresh_home != attached_home) == managed_home
    assert (
        gemini_sandbox.files[f"{fresh_home}/.gemini/GEMINI.md"] == "Independent rules"
    )

    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (fresh_home, fresh_id)


@pytest.mark.parametrize("case", ["orphan", "deleted", "foreign-project", "ambiguous"])
async def test_gemini_refuses_a_session_it_cannot_locate(
    gemini_sandbox: GeminiSandbox, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    state = followup_turn()
    if case == "deleted":
        await agent(first_turn())
        gemini_sandbox.sessions.clear()
    elif case in ("foreign-project", "ambiguous"):
        sid = str(uuid4())
        managed = "/home/user/.inspect-gemini"
        if case == "foreign-project":
            gemini_sandbox.sessions.add((f"{managed}/other", sid, "/other-project"))
        else:
            gemini_sandbox.sessions.update(
                (f"{managed}/{name}", sid, WORKSPACE) for name in ("one", "two")
            )
        agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
        state = first_turn()
    if case == "orphan":
        install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
        monkeypatch.setattr(adapter, "ensure_gemini_cli_setup", install)
    launches = len(gemini_sandbox.launches)

    with pytest.raises(RuntimeError, match="Cannot resume Gemini"):
        await agent(state)
    assert len(gemini_sandbox.launches) == launches
    if case == "orphan":
        install.assert_not_awaited()


@pytest.mark.parametrize("metadata", [{"kind": "main"}, {}], ids=["main", "untyped"])
async def test_gemini_refuses_subagent_journals_before_launch(
    gemini_sandbox: GeminiSandbox, tmp_path: Path, metadata: dict[str, str]
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise Gemini's journal lookup")

    workspace = tmp_path.resolve() / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    project = home / ".gemini" / "tmp" / "workspace"
    chats = project / "chats"
    chats.mkdir(parents=True)
    (project / ".project_root").write_text(str(workspace))
    sid = str(uuid4())
    journal = chats / f"session-2026-01-01T00-00-{sid[:8]}.jsonl"
    journal.write_text(json.dumps({"sessionId": sid, "kind": "subagent"}) + "\n")

    async def inspect_journal(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[0] != "/bin/node":
            return await gemini_sandbox.exec(cmd, **kwargs)
        result = await anyio.run_process(
            [node, *cmd[1:]], cwd=kwargs["cwd"], check=False
        )
        return ExecResult(
            result.returncode == 0,
            result.returncode,
            result.stdout.decode(),
            result.stderr.decode(),
        )

    gemini_sandbox.sandbox.exec.side_effect = inspect_journal
    agent = gemini_cli(
        cwd=str(workspace),
        env={"GEMINI_CLI_HOME": str(home)},
        resume_session_id=sid,
    )
    with pytest.raises(RuntimeError, match=f"session {sid} is missing"):
        await agent(first_turn())
    assert not gemini_sandbox.launches

    journal.write_text(json.dumps({"sessionId": sid} | metadata) + "\n")
    await agent(first_turn())
    assert gemini_sandbox.launches[-1][0][-3:] == ["--resume", sid, "First task"]


@pytest.mark.parametrize(
    ("stderr", "detail"),
    [("EACCES: permission denied", "EACCES: permission denied"), ("", "exit status 1")],
    ids=["stderr", "exit-code"],
)
async def test_gemini_reports_session_inspection_errors(
    gemini_sandbox: GeminiSandbox, stderr: str, detail: str
) -> None:
    async def failed_lookup(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[0] == "/bin/node":
            return ExecResult(False, 1, "", stderr)
        return await gemini_sandbox.exec(cmd, **kwargs)

    gemini_sandbox.sandbox.exec.side_effect = failed_lookup

    with pytest.raises(RuntimeError, match=rf"failed to inspect sessions \({detail}\)"):
        await gemini_cli(cwd=WORKSPACE, resume_session_id=str(uuid4()))(first_turn())
    assert not gemini_sandbox.launches


async def test_gemini_does_not_launch_at_the_token_limit(
    gemini_sandbox: GeminiSandbox,
) -> None:
    with token_limit(1):
        record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            await gemini_cli(cwd=WORKSPACE)(first_turn())
    adapter.ensure_gemini_cli_setup.assert_not_awaited()
    assert not gemini_sandbox.writes
    assert not gemini_sandbox.launches

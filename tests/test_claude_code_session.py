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
from inspect_ai.agent._bridge.context import bridged_request_scope
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    GenerateInput,
    get_model,
)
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
from inspect_swe._util.agentcontext import ModelFilter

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
        self.launch_inputs: list[str | bytes | None] = []
        self.launch_envs: list[dict[str, str]] = []
        self.bridge_filter: ModelFilter
        self.claude_help = ""
        self.on_launch = AsyncMock(return_value=0)
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []

    def journal(self, session_id: str) -> Path:
        return self.project / f"{session_id}.jsonl"

    async def exec(
        self,
        cmd: list[str],
        *,
        user: str | None,
        input: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult[str]:
        if cmd[-1].endswith(" --help"):
            return ExecResult(True, 0, self.claude_help, "")
        if cmd[-1] == "--version":
            return ExecResult(True, 0, "2.1.351 (Claude Code)\n", "")
        sandbox_env = {"HOME": str(self.cwd / "default home")} | (env or {})
        result = subprocess.run(
            cmd,
            cwd=cwd,
            env=sandbox_env,
            input=input,
            capture_output=True,
            text=True,
        )
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    async def exec_remote(
        self,
        cmd: list[str],
        options: ExecRemoteStreamingOptions,
        stream: bool,
    ) -> AsyncIterator[ExecOutput]:
        # record the text of each system prompt file in place of its path, as
        # the adapter deletes the files after the launch
        self.launches.append(
            [
                Path(arg).read_text() if flag.endswith("-prompt-file") else arg
                for flag, arg in zip(cmd, cmd[1:], strict=False)
            ]
        )
        self.launch_inputs.append(options.input)
        self.launch_envs.append(options.env or {})
        flag, session_id = cmd[1:3]
        if flag == "--session-id":
            env = self.launch_envs[-1]
            config_dir = env.get("CLAUDE_CONFIG_DIR") or str(
                Path(env["HOME"]) / ".claude"
            )
            projects = self.cwd / config_dir / "projects" / "-workspace"
            projects.mkdir(parents=True, exist_ok=True)
            (projects / f"{session_id}.jsonl").touch()
        exit_code = await self.on_launch(flag, session_id)

        async def events() -> AsyncIterator[ExecOutput]:
            yield ExecCompleted(exit_code=exit_code)

        return events()

    def agent(self, env: dict[str, str] | None = None, **kwargs: Any) -> Agent:
        return claude_code(
            model="mockllm/model",
            cwd=str(self.cwd),
            env=env if env is not None else {"CLAUDE_CONFIG_DIR": "claude data"},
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

        def track(
            key: str, getter: Callable[[], Any], initial: Any, **kwargs: Any
        ) -> Any:
            if key == "claude_code_session_id" and saved is not None:
                return saved
            if key == "claude_code_appended_system_prompt" and saved is not None:
                return store().get("checkpoint_appended_prompt", initial)
            return initial

        yield SimpleNamespace(attempt="resume" if saved else "initial", track=track)

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        stub.bridge_filter = kwargs["filter"]
        yield SimpleNamespace(
            state=state, port=kwargs["port"], mcp_server_configs=stub.mcp_server_configs
        )

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: stub.sandbox)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(adapter, "checkpointer", fake_checkpointer)
    monkeypatch.setattr(
        adapter, "ensure_agent_binary_installed", AsyncMock(return_value="claude")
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


async def test_claude_code_resends_original_system_prompt_after_compaction(
    claude_sandbox: ClaudeSandbox,
) -> None:
    claude_sandbox.on_launch.side_effect = [1, 0, 0]
    run = claude_sandbox.agent(system_prompt="Agent rules")
    await run(first_turn())
    resumed = followup_turn()
    resumed.messages[0] = ChatMessageSystem(content="Claude Code's own prompt")
    resumed.messages[1] = ChatMessageUser(content="Compacted history")
    await run(resumed)

    assert [command[0] for command in claude_sandbox.launches] == [
        "--session-id",
        "--resume",
        "--resume",
    ]
    for command in claude_sandbox.launches:
        assert command.count("--append-system-prompt-file") == 1
        index = command.index("--append-system-prompt-file")
        assert command[index + 1] == "Caller rules\n\nAgent rules"


async def test_claude_code_restores_original_system_prompt_from_checkpoint(
    claude_sandbox: ClaudeSandbox,
) -> None:
    claude_sandbox.journal(SAVED_ID).touch()
    store().set("checkpoint_session_id", SAVED_ID)
    store().set("checkpoint_appended_prompt", ["Original rules"])
    state = followup_turn()
    state.messages[0] = ChatMessageSystem(content="Claude Code's own prompt")
    await claude_sandbox.agent()(state)

    [command] = claude_sandbox.launches
    assert command[:2] == ["--resume", SAVED_ID]
    assert command.count("--append-system-prompt-file") == 1
    index = command.index("--append-system-prompt-file")
    assert command[index + 1] == "Original rules"


@pytest.mark.parametrize(
    ("config", "isolate"), [("explicit", True), ("home", False), ("isolated", True)]
)
async def test_claude_code_preserves_settings_on_launch_and_resume(
    claude_sandbox: ClaudeSandbox,
    config: str,
    isolate: bool,
) -> None:
    home = claude_sandbox.cwd / "sandbox home"
    env = {"HOME": str(home)}
    profile = home / ".claude"
    if config == "explicit":
        env["CLAUDE_CONFIG_DIR"] = "config override"
        profile = claude_sandbox.cwd / "config override"
    profile.mkdir(parents=True)
    settings = profile / "settings.json"
    original = '{"permissions":{"deny":["Read(.env)"]},"hooks":{}}\n'
    settings.write_text(original)
    run = claude_sandbox.agent(env=env, isolate_config_dir=isolate)
    await run(first_turn())
    await run(followup_turn())

    first, resumed = claude_sandbox.launches
    assert resumed[:2] == ["--resume", first[1]]
    assert settings.read_text() == original
    for command in claude_sandbox.launches:
        assert "apiKeyHelper" in command[command.index("--settings") + 1]
    if config == "isolated":
        profile = home / ".claude-inspect" / first[1]
        assert not (profile / "settings.json").exists()
    for launch in claude_sandbox.launch_envs:
        assert launch["HOME"] == str(home)
        if config == "home":
            assert "CLAUDE_CONFIG_DIR" not in launch
        else:
            assert claude_sandbox.cwd / launch["CLAUDE_CONFIG_DIR"] == profile


async def test_claude_code_centaur_resolves_relative_config_dir(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    centaur = AsyncMock()
    monkeypatch.setattr(adapter, "run_claude_code_centaur", centaur)
    await claude_sandbox.agent(centaur=True)(first_turn())

    [call] = centaur.await_args_list
    assert call.kwargs["agent_env"]["CLAUDE_CONFIG_DIR"] == str(
        claude_sandbox.cwd / "claude data"
    )
    command = call.kwargs["claude_cmd"]
    assert "apiKeyHelper" in command[command.index("--settings") + 1]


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
    assert "--append-system-prompt-file" not in restored_a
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
    agent = claude_sandbox.agent(
        resume_session_id=SAVED_ID, system_prompt="Agent rules"
    )
    await agent(first_turn())
    await agent(first_turn())
    await agent(followup_turn())

    launch, fresh, followup = claude_sandbox.launches
    assert launch[:2] == ["--resume", SAVED_ID]
    assert claude_sandbox.launch_inputs[0] == "First task"
    assert fresh[0] == "--session-id"
    assert fresh[1] != SAVED_ID
    assert followup[:2] == ["--resume", fresh[1]]
    for command in claude_sandbox.launches:
        assert command.count("--append-system-prompt-file") == 1
        index = command.index("--append-system-prompt-file")
        assert command[index + 1] == "Caller rules\n\nAgent rules"


@pytest.mark.parametrize("snapshot", [False, True])
async def test_claude_code_attachment_uses_the_new_callers_instructions(
    claude_sandbox: ClaudeSandbox, snapshot: bool
) -> None:
    if snapshot:
        claude_sandbox.claude_help = "--system-prompt-snapshot <on|off>"
    original = claude_sandbox.agent(system_prompt="Original rules")
    await original(first_turn())
    session_id = claude_sandbox.launches[0][1]
    attached = claude_sandbox.agent(resume_session_id=session_id)
    await attached(first_turn())
    await original(followup_turn())
    await attached(followup_turn())

    _, attach, original_turn, attached_turn = claude_sandbox.launches
    for command in (attach, attached_turn):
        assert (
            command[command.index("--append-system-prompt-file") + 1] == "Caller rules"
        )
        if snapshot:
            assert command[command.index("--system-prompt-snapshot") + 1] == "off"
        else:
            assert "--system-prompt-snapshot" not in command
    assert "--system-prompt-snapshot" not in original_turn
    index = original_turn.index("--append-system-prompt-file")
    assert original_turn[index + 1] == "Caller rules\n\nOriginal rules"


async def test_claude_code_probes_snapshot_support_once_per_binary(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_sandbox.journal(SAVED_ID).touch()
    for binary, supported in [("claude", False), ("/opt/claude", True)]:
        monkeypatch.setattr(
            adapter, "ensure_agent_binary_installed", AsyncMock(return_value=binary)
        )
        claude_sandbox.claude_help = "--system-prompt-snapshot" if supported else ""
        for _ in range(2):
            agent = claude_sandbox.agent(resume_session_id=SAVED_ID)
            await agent(first_turn())
            await agent(followup_turn())
            for command in claude_sandbox.launches[-2:]:
                assert ("--system-prompt-snapshot" in command) == supported

    probes = [
        call.args[0][-1]
        for call in claude_sandbox.sandbox.exec.await_args_list
        if call.args[0][-1].endswith(" --help")
    ]
    assert probes == ["claude --help", "/opt/claude --help"]


async def test_claude_code_refuses_session_removed_during_probe(
    claude_sandbox: ClaudeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = claude_sandbox.journal(SAVED_ID)
    journal.touch()

    async def probe(*args: Any, **kwargs: Any) -> str:
        journal.unlink()
        return ""

    monkeypatch.setattr(adapter, "sandbox_exec", probe)
    with pytest.raises(RuntimeError, match=f"session {SAVED_ID} is missing"):
        await claude_sandbox.agent(resume_session_id=SAVED_ID)(first_turn())
    assert not claude_sandbox.launches


async def test_claude_code_attachment_pins_its_own_system_prompt(
    claude_sandbox: ClaudeSandbox,
) -> None:
    async def filtered_prompt(prompt: str) -> str:
        # The journal replays the same first user message for both agents.
        messages = first_turn().messages
        messages[0] = ChatMessageSystem(content=prompt)
        with bridged_request_scope("model"):
            result = await claude_sandbox.bridge_filter(
                get_model("mockllm/model"), messages, [], None, GenerateConfig()
            )
        if isinstance(result, GenerateInput):
            messages = result.input
        return messages[0].text

    await claude_sandbox.agent()(first_turn())
    assert await filtered_prompt("Original rules") == "Original rules"
    session_id = claude_sandbox.launches[0][1]
    await claude_sandbox.agent(resume_session_id=session_id)(first_turn())
    assert await filtered_prompt("Attached rules") == "Attached rules"
    assert await filtered_prompt("Changed environment") == "Attached rules"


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

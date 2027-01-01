"""Starting an ACP agent: the `ready` event, the default `cwd`, paths with spaces (#211).

The agents run against a fake ACP connection and a sandbox that executes
commands as local subprocesses in a temporary directory. No Docker, no API keys.
"""

import asyncio
import os
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import ChatMessageSystem
from inspect_ai.tool import Skill
from inspect_ai.util import ExecResult
from inspect_swe.acp import ACPAgent
from inspect_swe.acp import agent as acp_agent
from inspect_swe.acp._agents.claude_code import claude_code as acp_claude_code
from inspect_swe.acp._agents.claude_code.claude_code import ClaudeCode
from inspect_swe.acp._agents.codex_cli import codex_cli as acp_codex_cli
from inspect_swe.acp._agents.codex_cli.codex_cli import CodexCli
from inspect_swe.acp._agents.gemini_cli import gemini_cli as acp_gemini_cli
from inspect_swe.acp._agents.gemini_cli.gemini_cli import GeminiCli
from inspect_swe.acp.client import ACPError
from inspect_swe.acp.transport import ErrorInfo


class _LocalSandbox:
    """Runs sandbox commands locally, with its own working directory and HOME."""

    def __init__(self, working_dir: Path, home: Path) -> None:
        self.working_dir = working_dir
        self.home = home
        self.remote_cwd: str | None = None

    async def exec(
        self, cmd: list[str], cwd: str | None = None, **kwargs: Any
    ) -> ExecResult[str]:
        result = subprocess.run(
            cmd,
            cwd=self.working_dir / (cwd or ""),
            env={"PATH": os.environ["PATH"], "HOME": str(self.home)},
            capture_output=True,
            text=True,
        )
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    async def write_file(self, file: str, contents: str, **kwargs: Any) -> None:
        path = self.working_dir / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    async def exec_remote(self, cmd: list[str], options: Any) -> object:
        self.remote_cwd = options.cwd
        return object()


class _Adapter:
    """Fake ACP adapter; `exits` holds one future per session, oldest first."""

    def __init__(self) -> None:
        self.session_cwds: list[str] = []
        self.exits: list[asyncio.Future[None]] = []
        self.error_info = ErrorInfo()
        self.error_info.exit_code = 0
        self.exit_at_once = False

    async def initialize(self, **kwargs: Any) -> None:
        await anyio.lowlevel.checkpoint()

    async def new_session(self, cwd: str, **kwargs: Any) -> Any:
        await anyio.lowlevel.checkpoint()
        self.session_cwds.append(cwd)
        if self.exit_at_once:
            self.exits[-1].set_result(None)
        return SimpleNamespace(session_id=f"session-{len(self.session_cwds)}")

    @asynccontextmanager
    async def connection(self, proc: Any) -> AsyncIterator[Any]:
        self.exits.append(asyncio.get_running_loop().create_future())
        yield self, self.exits[-1], self.error_info


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> _Adapter:
    fake = _Adapter()
    monkeypatch.setattr(acp_agent, "sample_active", lambda: object())
    monkeypatch.setattr(acp_agent, "acp_connection", fake.connection)
    return fake


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _LocalSandbox:
    working_dir = tmp_path.resolve() / "workdir"
    home = tmp_path.resolve() / "home"
    working_dir.mkdir()
    home.mkdir()
    fake = _LocalSandbox(working_dir, home)
    # raising=False so that the tests fail on behavior if a module stops (or
    # hasn't started) looking up the sandbox itself
    for module in (acp_agent, acp_claude_code, acp_codex_cli, acp_gemini_cli):
        monkeypatch.setattr(module, "sandbox_env", lambda _=None: fake, raising=False)
    return fake


def _bridge(state: AgentState) -> Any:
    return SimpleNamespace(state=state, mcp_server_configs=[], port=3001)


# ----------------------------------------------------------------------
# ready
# ----------------------------------------------------------------------


class _FakeAgent(ACPAgent):
    """Agent whose startup runs `on_start` (to block or fail it)."""

    on_start: Callable[[], Any] | None = None

    @asynccontextmanager
    async def _start_agent(self, state: AgentState) -> AsyncIterator[Any]:
        if self.on_start is not None:
            await self.on_start()
        yield object(), _bridge(state)


def _fake_agent() -> _FakeAgent:
    return _FakeAgent(model="mockllm/model", cwd="/work")


def _state() -> AgentState:
    return AgentState(messages=[])


async def test_ready_wakes_a_caller_that_waits_before_the_agent_runs(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        with anyio.fail_after(5):
            await agent.ready.wait()  # __call__ has not run yet
        assert agent.conn is not None
        assert agent.session_id == "session-1"
        tg.cancel_scope.cancel()


async def test_ready_from_the_first_run_does_not_wake_the_second_runs_caller(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        with anyio.fail_after(5):
            await agent.ready.wait()
        tg.cancel_scope.cancel()

    started = anyio.Event()
    release = anyio.Event()

    async def block() -> None:
        started.set()
        await release.wait()

    agent.on_start = block
    seen: list[str | None] = []

    async def wait_for_session() -> None:
        await agent.ready.wait()
        seen.append(agent.session_id)

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(wait_for_session)  # waits before the second call
            await anyio.wait_all_tasks_blocked()
            assert seen == []
            tg.start_soon(agent, _state())
            await started.wait()
            await anyio.wait_all_tasks_blocked()
            assert seen == []
            release.set()
            await anyio.wait_all_tasks_blocked()
            assert seen == ["session-2"]
            tg.cancel_scope.cancel()


async def test_ready_when_a_run_starts_before_the_previous_one_is_torn_down(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()
    release = anyio.Event()
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(agent, _state())
            await agent.ready.wait()

            agent.on_start = release.wait
            tg.start_soon(agent, _state())
            await anyio.wait_all_tasks_blocked()
            ready = agent.ready
            assert not ready.is_set()

            # the first run's teardown keeps the event the second run will set
            adapter.exits[0].set_result(None)
            await anyio.wait_all_tasks_blocked()
            assert agent.ready is ready

            release.set()
            await ready.wait()
            assert agent.session_id == "session-2"
            tg.cancel_scope.cancel()


async def test_failed_start_does_not_strand_waiters(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()

    async def fail() -> None:
        raise RuntimeError("no such image")

    agent.on_start = fail
    ready = agent.ready

    # in the agent's task group, the error cancels the waiting caller
    with anyio.fail_after(5):
        with pytest.raises(ExceptionGroup) as ex:
            async with anyio.create_task_group() as tg:
                tg.start_soon(agent, _state())
                await ready.wait()
    assert ex.group_contains(RuntimeError, match="no such image")
    assert not ready.is_set()

    # a caller outside it is woken by a retry that succeeds
    agent.on_start = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        with anyio.fail_after(5):
            await ready.wait()
        tg.cancel_scope.cancel()


async def test_cancelled_start_leaves_ready_usable(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()
    agent.on_start = anyio.sleep_forever
    ready = agent.ready
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        await anyio.wait_all_tasks_blocked()
        tg.cancel_scope.cancel()
    assert not ready.is_set()

    agent.on_start = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        with anyio.fail_after(5):
            await ready.wait()
        tg.cancel_scope.cancel()


async def test_ready_caller_sees_the_session_when_the_adapter_exits_at_once(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    adapter.exit_at_once = True
    agent = _fake_agent()
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        with anyio.fail_after(5):
            await agent.ready.wait()
        assert agent.conn is not None
        assert agent.session_id == "session-1"
    assert agent.conn is None
    assert not agent.ready.is_set()


async def test_ready_is_renewed_after_the_adapter_fails(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _fake_agent()
    with pytest.raises(ExceptionGroup) as ex:
        async with anyio.create_task_group() as tg:
            tg.start_soon(agent, _state())
            with anyio.fail_after(5):
                await agent.ready.wait()
            adapter.error_info.exit_code = 1
            adapter.exits[0].set_result(None)
    assert ex.group_contains(ACPError)
    assert not agent.ready.is_set()


# ----------------------------------------------------------------------
# cwd
# ----------------------------------------------------------------------

_AGENTS: list[tuple[Callable[..., ACPAgent], ModuleType, str, str]] = [
    (ClaudeCode, acp_claude_code, "ensure_claude_code_acp_setup", ".claude/skills"),
    (CodexCli, acp_codex_cli, "ensure_codex_acp_setup", ".codex/skills"),
    (GeminiCli, acp_gemini_cli, "ensure_gemini_cli_setup", ".gemini/skills"),
]


async def _run_agent(
    monkeypatch: pytest.MonkeyPatch,
    agent_type: Callable[..., ACPAgent],
    module: ModuleType,
    setup: str,
    **kwargs: Any,
) -> tuple[ACPAgent, list[str]]:
    """Run a real agent until its session is ready; return it and its skills dirs."""
    skills_dirs: list[str] = []

    @asynccontextmanager
    async def bridge(state: AgentState, **kwargs: Any) -> AsyncIterator[Any]:
        yield _bridge(state)

    async def installed(*args: Any) -> tuple[str, str]:
        return "/opt/agent", "/opt/node/bin/node"

    async def install_skills(
        skills: Any, sandbox: Any, user: str | None, skills_dir: str
    ) -> None:
        skills_dirs.append(skills_dir)

    monkeypatch.setattr(module, "sandbox_agent_bridge", bridge)
    monkeypatch.setattr(module, "next_bridge_port", lambda sandbox: 3001)
    monkeypatch.setattr(module, "install_skills", install_skills)
    monkeypatch.setattr(module, setup, installed)

    agent = agent_type(
        model="mockllm/model",
        skills=[Skill(name="a-skill", description="A skill.", instructions="Do it.")],
        **kwargs,
    )
    state = AgentState(messages=[ChatMessageSystem(content="Be brief.")])
    with anyio.fail_after(120):  # only guards against a hang
        async with anyio.create_task_group() as tg:
            tg.start_soon(agent, state)
            while agent.session_id is None:
                await anyio.sleep(0.01)
            tg.cancel_scope.cancel()
    return agent, skills_dirs


@pytest.mark.parametrize("agent_type,module,setup,skills", _AGENTS)
async def test_cwd_defaults_to_the_sandbox_working_directory(
    adapter: _Adapter,
    sandbox: _LocalSandbox,
    monkeypatch: pytest.MonkeyPatch,
    agent_type: Callable[..., ACPAgent],
    module: ModuleType,
    setup: str,
    skills: str,
) -> None:
    agent, skills_dirs = await _run_agent(monkeypatch, agent_type, module, setup)

    working_dir = str(sandbox.working_dir)
    assert agent.cwd == working_dir
    assert adapter.session_cwds == [working_dir]
    assert sandbox.remote_cwd == working_dir
    assert skills_dirs == [f"{working_dir}/{skills}"]
    if agent_type is CodexCli:
        assert (sandbox.working_dir / "AGENTS.md").read_text() == "Be brief."
        assert (sandbox.working_dir / ".codex" / "config.toml").is_file()


async def test_explicit_cwd_is_kept(adapter: _Adapter, sandbox: _LocalSandbox) -> None:
    agent = _fake_agent()
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        while agent.session_id is None:
            await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    assert agent.cwd == "/work"
    assert adapter.session_cwds == ["/work"]


async def test_cwd_assigned_after_construction_is_kept(
    adapter: _Adapter, sandbox: _LocalSandbox
) -> None:
    agent = _FakeAgent(model="mockllm/model")
    agent.cwd = "/assigned"
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent, _state())
        while agent.session_id is None:
            await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    assert adapter.session_cwds == ["/assigned"]


@pytest.mark.parametrize("home_dir", [None, "codex home"])
async def test_codex_creates_its_directories_under_a_path_with_spaces(
    adapter: _Adapter,
    sandbox: _LocalSandbox,
    monkeypatch: pytest.MonkeyPatch,
    home_dir: str | None,
) -> None:
    cwd = sandbox.working_dir / "agent workspace"
    cwd.mkdir()
    codex_home = cwd / (home_dir or ".codex")

    await _run_agent(
        monkeypatch,
        CodexCli,
        acp_codex_cli,
        "ensure_codex_acp_setup",
        cwd=str(cwd),
        home_dir=str(codex_home) if home_dir else None,
    )

    assert (codex_home / "config.toml").is_file()
    # nothing was created from the pieces of a split path
    assert [path.name for path in sandbox.working_dir.iterdir()] == ["agent workspace"]

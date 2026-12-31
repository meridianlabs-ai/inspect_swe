"""Regression tests for shared bridge port allocation across agent types (#315)."""

import contextvars
import importlib
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, Literal, overload

import anyio
import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, AgentState, run
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelInfo
from inspect_ai.solver import Generate, Solver, TaskState, fork, solver
from inspect_ai.util import ExecResult, SandboxEnvironment, Store
from inspect_ai.util._sandbox.context import (
    sandbox_default_context_var,
    sandbox_environments_context_var,
)
from inspect_ai.util._sandbox.environment import SandboxEnvironmentConfigType
from inspect_ai.util._store import init_subtask_store
from inspect_swe import (
    antigravity,
    claude_code,
    codex_cli,
    deepseek_harness,
    gemini_cli,
    grok_build,
    interactive_claude_code,
    interactive_codex_cli,
    interactive_gemini_cli,
    kimi_code,
    mini_swe_agent,
    opencode,
    pi,
)

_BRIDGED_AGENTS: list[tuple[str, Callable[[], Agent], str]] = [
    ("antigravity", antigravity, "inspect_swe._antigravity.antigravity"),
    ("claude_code", claude_code, "inspect_swe._claude_code.claude_code"),
    ("codex_cli", codex_cli, "inspect_swe._codex_cli.codex_cli"),
    (
        "deepseek_harness",
        deepseek_harness,
        "inspect_swe._deepseek_harness.deepseek_harness",
    ),
    ("gemini_cli", gemini_cli, "inspect_swe._gemini_cli.gemini_cli"),
    ("grok_build", grok_build, "inspect_swe._grok_build.grok_build"),
    ("kimi_code", kimi_code, "inspect_swe._kimi_code.kimi_code"),
    ("mini_swe_agent", mini_swe_agent, "inspect_swe._mini_swe_agent.mini_swe_agent"),
    ("opencode", opencode, "inspect_swe._opencode.opencode"),
    ("pi", pi, "inspect_swe._pi.pi"),
    (
        "interactive_claude_code",
        interactive_claude_code,
        "inspect_swe.acp._agents.claude_code.claude_code",
    ),
    (
        "interactive_codex_cli",
        interactive_codex_cli,
        "inspect_swe.acp._agents.codex_cli.codex_cli",
    ),
    (
        "interactive_gemini_cli",
        interactive_gemini_cli,
        "inspect_swe.acp._agents.gemini_cli.gemini_cli",
    ),
]


class _BridgeStarted(Exception):
    """Sentinel raised after recording the bridge port."""


class _StubSandbox(SandboxEnvironment):
    """Minimal sandbox stub answering pre-bridge probes without Docker."""

    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
        concurrency: bool = True,
    ) -> ExecResult[str]:
        if cmd and cmd[0] == "mktemp":
            return ExecResult(True, 0, "/tmp/pi-test\n", "")
        if cmd[:2] == ["sh", "-c"] and "mktemp" in cmd[2]:
            return ExecResult(True, 0, "/tmp/grok-build-test\n", "")
        if cmd == ["bash", "-c", "pwd"]:
            return ExecResult(True, 0, "/workspace\n", "")
        if cmd == ["bash", "-c", 'echo "$HOME"']:
            return ExecResult(True, 0, "/home/agent\n", "")
        raise AssertionError(f"Unexpected pre-bridge sandbox exec: {cmd!r}")

    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        if file == "/tmp/pi-test/session.jsonl":
            return
        raise AssertionError(f"Unexpected pre-bridge write_file: {file!r}")

    @overload
    async def read_file(
        self, file: str, text: Literal[True] = True, *, user: str | None = None
    ) -> str: ...

    @overload
    async def read_file(
        self, file: str, text: Literal[False], *, user: str | None = None
    ) -> bytes: ...

    async def read_file(
        self, file: str, text: bool = True, *, user: str | None = None
    ) -> str | bytes:
        raise FileNotFoundError(file)

    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        environments: dict[str, SandboxEnvironment],
        interrupted: bool,
    ) -> None:
        pass


def test_next_bridge_port_is_shared_per_sandbox() -> None:
    from inspect_swe._util.sandbox import next_bridge_port

    def run_in_isolated_context() -> None:
        sandbox = _StubSandbox()
        init_subtask_store(Store())
        assert next_bridge_port(sandbox) == 3001
        assert next_bridge_port(sandbox) == 3002

        # a fresh store (as in a fork() branch) on the same sandbox continues
        init_subtask_store(Store())
        assert next_bridge_port(sandbox) == 3003

        # another sandbox has its own sequence
        init_subtask_store(Store())
        assert next_bridge_port(_StubSandbox()) == 3001

        # a store restored from a checkpoint continues on a new sandbox object
        store = Store()
        store.set("inspect_swe_bridge_port", 3005)
        init_subtask_store(store)
        assert next_bridge_port(_StubSandbox()) == 3006

    contextvars.copy_context().run(run_in_isolated_context)


def _overlapping_bridge() -> tuple[
    Callable[..., AbstractAsyncContextManager[Any]], list[int]
]:
    """A bridge that fails like a real bind when two open bridges share a port.

    Each call holds its port until two bridges are open at once, matching two
    agents running concurrently in one sandbox, then raises `_BridgeStarted`.
    """
    active_ports: set[int] = set()
    recorded_ports: list[int] = []
    both_entered = anyio.Event()

    @asynccontextmanager
    async def recording_bridge(state: AgentState, **kwargs: Any) -> AsyncIterator[Any]:
        port = int(kwargs["port"])
        if port in active_ports:
            raise OSError(
                98,
                f"error while attempting to bind on address ('127.0.0.1', {port}): address already in use",
            )
        active_ports.add(port)
        recorded_ports.append(port)
        if len(recorded_ports) == 2:
            both_entered.set()
        try:
            with anyio.fail_after(5):
                await both_entered.wait()
            raise _BridgeStarted(port)
        finally:
            active_ports.discard(port)
        yield  # pragma: no cover

    return recording_bridge, recorded_ports


def test_concurrent_claude_code_and_codex_cli_do_not_collide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reproduces #315: concurrent claude_code() and codex_cli() bind distinct ports."""
    claude_mod = importlib.import_module("inspect_swe._claude_code.claude_code")
    codex_mod = importlib.import_module("inspect_swe._codex_cli.codex_cli")

    recording_bridge, recorded_ports = _overlapping_bridge()

    for mod in (claude_mod, codex_mod):
        monkeypatch.setattr(mod, "sandbox_agent_bridge", recording_bridge)

    @solver
    def two_agents() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            envs = sandbox_environments_context_var.set({"default": _StubSandbox()})
            default = sandbox_default_context_var.set("default")
            try:

                async def launch(agent_fn: Agent) -> None:
                    with pytest.raises(_BridgeStarted):
                        await run(agent_fn, "Say hello.")

                async with anyio.create_task_group() as tg:
                    tg.start_soon(launch, claude_code())
                    tg.start_soon(launch, codex_cli())
            finally:
                sandbox_default_context_var.reset(default)
                sandbox_environments_context_var.reset(envs)
            return state

        return solve

    [log] = eval(
        Task(dataset=[Sample(input="x")], solver=two_agents()),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error or (
        log.samples[0].error if log.samples else None
    )
    assert len(recorded_ports) == 2
    assert len(set(recorded_ports)) == 2
    assert set(recorded_ports) == {3001, 3002}


def test_all_bridged_agents_allocate_distinct_ports_in_one_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every bridged agent type in one sample gets a unique port."""
    ports: list[tuple[str, int]] = []

    def make_bridge(
        label: str,
    ) -> Callable[..., AbstractAsyncContextManager[Any]]:
        @asynccontextmanager
        async def recording_bridge(
            state: AgentState, **kwargs: Any
        ) -> AsyncIterator[Any]:
            ports.append((label, int(kwargs["port"])))
            raise _BridgeStarted()
            yield  # pragma: no cover

        return recording_bridge

    for label, _factory, mod_name in _BRIDGED_AGENTS:
        mod = importlib.import_module(mod_name)
        monkeypatch.setattr(mod, "sandbox_agent_bridge", make_bridge(label))

    for mod_name in (
        "inspect_swe._grok_build.grok_build",
        "inspect_swe._kimi_code.kimi_code",
        "inspect_swe._deepseek_harness.deepseek_harness",
        "inspect_swe._pi.pi",
    ):
        mod = importlib.import_module(mod_name)
        monkeypatch.setattr(
            mod,
            "get_model_info",
            lambda model=None: ModelInfo(context_length=128_000, max_output=16_384),
        )

    @solver
    def all_agents() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            envs = sandbox_environments_context_var.set({"default": _StubSandbox()})
            default = sandbox_default_context_var.set("default")
            try:
                # Both non-ACP and interactive ACP agents enter sandbox_agent_bridge
                # in _start_agent() before spawning any remote process, so
                # _BridgeStarted fires headlessly before binary setup.
                for label, factory, _mod_name in _BRIDGED_AGENTS:
                    with pytest.raises(_BridgeStarted):
                        await run(factory(), f"Say hello from {label}.")
            finally:
                sandbox_default_context_var.reset(default)
                sandbox_environments_context_var.reset(envs)
            return state

        return solve

    [log] = eval(
        Task(dataset=[Sample(input="x")], solver=all_agents()),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error or (
        log.samples[0].error if log.samples else None
    )
    expected = [
        (label, port)
        for (label, _, _), port in zip(
            _BRIDGED_AGENTS, range(3001, 3001 + len(_BRIDGED_AGENTS)), strict=True
        )
    ]
    assert ports == expected


@solver
def _launch_agent(name: str) -> Solver:
    factories: dict[str, Callable[[], Agent]] = {
        "claude_code": claude_code,
        "mini_swe_agent": mini_swe_agent,
    }

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        with pytest.raises(_BridgeStarted):
            await run(factories[name](), f"Say hello from {name}.")
        return state

    return solve


@pytest.mark.parametrize(
    "agents",
    [
        pytest.param(
            ("claude_code", "mini_swe_agent"), id="claude_code+mini_swe_agent"
        ),
        pytest.param(("claude_code", "claude_code"), id="claude_code+claude_code"),
    ],
)
def test_forked_agents_on_one_sandbox_do_not_collide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agents: tuple[str, str]
) -> None:
    """fork() copies the store, so the counter must be shared per sandbox."""
    recording_bridge, recorded_ports = _overlapping_bridge()

    for mod_name in (
        "inspect_swe._claude_code.claude_code",
        "inspect_swe._mini_swe_agent.mini_swe_agent",
    ):
        mod = importlib.import_module(mod_name)
        monkeypatch.setattr(mod, "sandbox_agent_bridge", recording_bridge)

    @solver
    def forked_agents() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            envs = sandbox_environments_context_var.set({"default": _StubSandbox()})
            default = sandbox_default_context_var.set("default")
            try:
                await fork(state, [_launch_agent(name) for name in agents])
            finally:
                sandbox_default_context_var.reset(default)
                sandbox_environments_context_var.reset(envs)
            return state

        return solve

    [log] = eval(
        Task(dataset=[Sample(input="x")], solver=forked_agents()),
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert log.status == "success", log.error or (
        log.samples[0].error if log.samples else None
    )
    assert len(recorded_ports) == 2
    assert len(set(recorded_ports)) == 2

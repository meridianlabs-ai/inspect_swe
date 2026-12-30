"""`deepseek_harness()` driven end to end against a faked sandbox and bridge.

The sandbox plumbing is faked at the module level so the tests drive
`execute()` itself and see exactly what it writes into the sandbox, what it
runs there, and what it hands the bridge.
"""

import importlib
import json
import shlex
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Any
from unittest.mock import AsyncMock, Mock, create_autospec

import anyio
import pytest
from inspect_ai.agent import Agent, AgentBridgeContext, AgentState, BridgedToolsSpec
from inspect_ai.agent._bridge.context import (
    bridged_request_scope,
    current_agent_bridge_context,
)
from inspect_ai.event import SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log._transcript import Transcript, init_transcript, transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import Score
from inspect_ai.tool import (
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Skill,
    Tool,
    ToolDef,
    tool,
)
from inspect_ai.util import ExecResult, SandboxEnvironment, Store, store
from inspect_ai.util._store import init_subtask_store
from inspect_swe import deepseek_harness
from inspect_swe._deepseek_harness._events.consumer import DshConsumer

from tests.dsh_shapes import (
    assistant,
    child_task,
    conversation,
    delegation_call,
    root_task,
)

# the package re-exports the agent function under the module's name
dsh_module = importlib.import_module("inspect_swe._deepseek_harness.deepseek_harness")
mcp_module = importlib.import_module("inspect_swe._deepseek_harness.mcp")

# embedded double quotes, blank lines, a leading dash, no trailing newline
PROMPT = '--help me write the opposite of the word "left".\n\nAnswer with one word'

SESSION_ID = "session-049a83f9-7c9d-4986-b704-44754b663ee4"
OTHER_SESSION_ID = "session-f90ff9a9-722f-435b-97dd-fb95196f1b07"


class FakeResult:
    def __init__(
        self, success: bool = True, stdout: str = "", stderr: str = ""
    ) -> None:
        self.success = success
        self.returncode = 0 if success else 1
        self.stdout = stdout
        self.stderr = stderr


class FakeBridge:
    port = 3201

    def __init__(self, state: AgentState, kwargs: dict[str, Any]) -> None:
        self.state = state
        self.kwargs = kwargs
        self.mcp_server_configs = [
            MCPServerConfigHTTP(
                name=spec.name,
                type="http",
                url=f"http://localhost:{self.port}/mcp/{spec.name}",
            )
            for spec in kwargs.get("bridged_tools") or []
        ]

    @property
    def consumer(self) -> DshConsumer:
        consumer = self.kwargs["model_event_sink"]
        assert isinstance(consumer, DshConsumer)
        return consumer


class FakeSandbox:
    """Records what the agent writes and runs; `on_run` plays dsh's part."""

    def __init__(self) -> None:
        self.exec_remote_calls: list[dict[str, Any]] = []
        self.execs: list[list[str]] = []
        self.written: dict[str, str] = {}
        self.user: str | None = None
        self.journals: set[str] = set()
        self.next_session = SESSION_ID
        self.reported_session: str | int | None = None
        self.omit_session_event = False
        self.lookup_error = False
        self.bridge: FakeBridge | None = None
        self.on_run: Callable[[FakeBridge], FakeResult | None] | None = None

    async def exec(self, cmd: list[str], **kwargs: Any) -> FakeResult:
        assert kwargs.get("user") == self.user
        self.execs.append(cmd)
        if cmd == ["bash", "-c", 'echo "$HOME"']:
            return FakeResult(stdout="/root\n")
        if cmd[:2] == ["sh", "-c"] and "head -n 1" in cmd[2]:
            return FakeResult(stdout=self.written[cmd[-1]])
        if cmd[:2] == ["sh", "-c"] and "find_session_files" in cmd[2]:
            if self.lookup_error:
                return FakeResult(success=False, stderr="Permission denied")
            pattern = cmd[cmd.index("-path") + 1]
            return FakeResult(
                stdout="\n".join(
                    path
                    for path in self.journals
                    if path.startswith(cmd[4] + "/") and fnmatchcase(path, pattern)
                )
            )
        return FakeResult()

    async def write_file(
        self, path: str, contents: str, *, user: str | None = None
    ) -> None:
        assert user == self.user
        self.written[path] = contents

    async def exec_remote(
        self, cmd: list[str], options: Any, stream: bool
    ) -> FakeResult:
        assert options.user == self.user
        self.exec_remote_calls.append({"cmd": cmd, "options": options})
        events_path = shlex.split(cmd[2])[-1]
        session_id = (
            cmd[cmd.index("--session-id") + 1]
            if "--session-id" in cmd
            else self.next_session
        )
        home = PurePosixPath(options.cwd, options.env["DSH_HOME"])
        self.journals.add(
            f"{home}/sessions/workspace/{session_id}/session.v4.jsonl.zstd"
        )
        self.written[events_path] = (
            ""
            if self.omit_session_event
            else json.dumps(
                {"type": "session", "sessionId": self.reported_session or session_id}
            )
        )
        assert self.bridge is not None
        result = self.on_run(self.bridge) if self.on_run is not None else None
        return result or FakeResult()


class Run:
    """One or more invocations of the agent against the same sandbox."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sbox = FakeSandbox()
        init_subtask_store(Store())
        self.bridges: list[FakeBridge] = []
        sbox = self.sbox

        @asynccontextmanager
        async def fake_bridge(
            state: AgentState, **kwargs: Any
        ) -> AsyncIterator[FakeBridge]:
            bridge = FakeBridge(state, kwargs)
            self.bridges.append(bridge)
            sbox.bridge = bridge
            yield bridge

        async def fake_cwd(*_: Any) -> str:
            return "/root"

        async def fake_install(*_: Any, **__: Any) -> str:
            return "/opt/dsh/dsh"

        async def fake_wait(*_: Any, **__: Any) -> None:
            return None

        monkeypatch.setattr(dsh_module, "sandbox_env", lambda *_: sbox)
        monkeypatch.setattr(dsh_module, "sandbox_agent_bridge", fake_bridge)
        monkeypatch.setattr(dsh_module, "resolve_agent_cwd", fake_cwd)
        monkeypatch.setattr(dsh_module, "ensure_agent_binary_installed", fake_install)
        monkeypatch.setattr(dsh_module, "wait_for_mcp_endpoints", fake_wait)

    def agent(self, **kwargs: Any) -> Agent:
        return deepseek_harness(model="mockllm/model", context_window=100_000, **kwargs)

    def __call__(self, messages: list[ChatMessage], **kwargs: Any) -> AgentState:
        agent = self.agent(**kwargs)
        state: AgentState = anyio.run(agent, AgentState(messages=messages))
        return state

    @property
    def dsh_argv(self) -> list[str]:
        """Dsh's own argv on the last launch (after the `bash -c ... bash` wrapper)."""
        cmd = self.sbox.exec_remote_calls[-1]["cmd"]
        assert cmd[:2] == ["bash", "-c"] and cmd[3] == "bash"
        return list(cmd[4:])

    @property
    def patch(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = json.loads(
            self.sbox.written[self.dsh_argv[self.dsh_argv.index("--patch") + 1]]
        )
        return rows

    @property
    def prompt_path(self) -> str:
        return shlex.split(self.sbox.exec_remote_calls[-1]["cmd"][2])[3]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Run:
    init_transcript(Transcript())
    return Run(monkeypatch)


def test_deepseek_uses_the_agent_user_for_setup_and_resume(run: Run) -> None:
    run.sbox.user = "worker"
    agent = run.agent(user="worker", env={"DSH_HOME": "/home/worker/private"})
    first = ChatMessageUser(content=PROMPT)
    anyio.run(agent, AgentState(messages=[first]))
    anyio.run(
        agent, AgentState(messages=[first, ChatMessageAssistant(content="Done"), first])
    )
    assert len(run.sbox.exec_remote_calls) == 2


@pytest.mark.parametrize("after_setup", [False, True])
def test_deepseek_checks_launch_limits(
    run: Run, monkeypatch: pytest.MonkeyPatch, after_setup: bool
) -> None:
    stop = RuntimeError("launch blocked")
    check = Mock(side_effect=[None, stop] if after_setup else [stop])
    monkeypatch.setattr(dsh_module, "check_agent_launch_limits", check)
    with pytest.raises(RuntimeError, match="launch blocked"):
        run([ChatMessageUser(content=PROMPT)])
    assert bool(run.sbox.written) == after_setup
    assert not run.sbox.exec_remote_calls


async def test_deepseek_requires_the_requested_native_journal(tmp_path: Path) -> None:
    async def exec_local(cmd: list[str], *, user: str | None) -> ExecResult[str]:
        result = subprocess.run(cmd, text=True, capture_output=True, check=False)
        return ExecResult(
            result.returncode == 0, result.returncode, result.stdout, result.stderr
        )

    sandbox = create_autospec(SandboxEnvironment, instance=True)
    sandbox.exec.side_effect = exec_local
    root = tmp_path / "sessions" / "workspace"
    journal = root / SESSION_ID / "session.v4.jsonl.zstd"
    journal.mkdir(parents=True)
    for path in (
        journal.with_name("notes.txt"),
        root / "session-other" / journal.name,
        tmp_path / SESSION_ID / journal.name,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(RuntimeError, match="is missing"):
        await dsh_module._require_session(sandbox, str(tmp_path), SESSION_ID, None)
    journal.rmdir()
    journal.touch()
    await dsh_module._require_session(sandbox, str(tmp_path), SESSION_ID, None)


def _generation(
    consumer: DshConsumer,
    input: list[ChatMessage],
    reply: ChatMessageAssistant,
    stop_reason: str = "stop",
) -> ModelOutput:
    """A generation the bridge would have run for dsh while it executed."""
    output = ModelOutput.from_message(reply)
    output.choices[0].stop_reason = stop_reason  # type: ignore[assignment]
    event = ModelEvent(
        model="mockllm/model",
        input=input,
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=output,
    )
    consumer.classify(get_model("mockllm/model"), input, [])
    event.span_id = consumer.on_start(input)
    consumer.on_pending(event)
    consumer.on_complete(event)
    return output


# ---------------------------------------------------------------------------
# launch: prompt, argv, resume
# ---------------------------------------------------------------------------


def test_task_reaches_dsh_byte_for_byte(run: Run) -> None:
    """The bridge anchors the main thread on the task input, so nothing may alter it."""
    run([ChatMessageUser(content=PROMPT)])

    assert run.sbox.written[run.prompt_path] == PROMPT
    argv = run.dsh_argv
    assert argv[:4] == ["/opt/dsh/dsh", "--profile", "headless", "--patch"]
    assert PurePosixPath(argv[4]).name == "inspect.patch.yml"
    assert argv[5:] == ["--json"]
    wrapper = run.sbox.exec_remote_calls[-1]["cmd"][2]
    assert shlex.split(wrapper)[2:4] == ["<", run.prompt_path]
    assert not any(PROMPT in arg for arg in run.sbox.exec_remote_calls[-1]["cmd"])


def test_system_messages_are_sent_once_and_the_session_is_resumed(run: Run) -> None:
    system = ChatMessageSystem(content="Be terse.")
    agent = run.agent(system_prompt="Use tabs.")
    anyio.run(agent, AgentState(messages=[system, ChatMessageUser(content=PROMPT)]))
    assert run.sbox.written[run.prompt_path] == f"Be terse.\n\nUse tabs.\n\n{PROMPT}"
    assert "--session-id" not in run.dsh_argv

    # a later turn on the same sample continues dsh's session, which already
    # holds the system text: sending it again would double it
    anyio.run(
        agent,
        AgentState(
            messages=[
                system,
                ChatMessageUser(content=PROMPT),
                ChatMessageAssistant(content="right"),
                ChatMessageUser(content="And of up?"),
            ]
        ),
    )
    assert run.sbox.written[run.prompt_path] == "And of up?"
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]


def test_agents_resume_their_own_sessions(run: Run) -> None:
    alice, bob = run.agent(), run.agent()
    initial = AgentState(messages=[ChatMessageUser(content=PROMPT)])
    anyio.run(alice, initial)
    run.sbox.next_session = OTHER_SESSION_ID
    anyio.run(bob, initial)

    for agent, session_id in ((alice, SESSION_ID), (bob, OTHER_SESSION_ID)):
        anyio.run(
            agent,
            AgentState(
                messages=[
                    ChatMessageAssistant(content="right"),
                    ChatMessageUser(content="Next"),
                ]
            ),
        )
        assert run.dsh_argv[-2:] == ["--session-id", session_id]


def test_deepseek_isolates_one_agent_across_stores(run: Run) -> None:
    agent = run.agent()
    samples = [(Store(), SESSION_ID), (Store(), OTHER_SESSION_ID)]
    for sample, sid in samples:
        init_subtask_store(sample)
        run.sbox.next_session = sid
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
        assert run.dsh_argv[-2:] == ["--session-id", sid]


def test_deepseek_applies_explicit_resume_in_each_store(run: Run) -> None:
    fresh = AgentState(messages=[ChatMessageUser(content=PROMPT)])
    followup = AgentState(
        messages=[ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    anyio.run(run.agent(), fresh)
    agent = run.agent(resume_session_id=SESSION_ID)
    anyio.run(agent, fresh)
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]
    parent = store()
    init_subtask_store(deepcopy(parent))
    run.sbox.next_session = OTHER_SESSION_ID
    anyio.run(agent, fresh)
    assert "--session-id" not in run.dsh_argv
    init_subtask_store(parent)
    anyio.run(agent, followup)
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]
    init_subtask_store(Store())
    anyio.run(agent, fresh)
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]


@pytest.mark.parametrize("omit_id", [False, True])
def test_failed_fresh_launch_preserves_owner(run: Run, omit_id: bool) -> None:
    agent = run.agent()
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
    run.sbox.next_session = OTHER_SESSION_ID
    run.sbox.omit_session_event = omit_id
    run.sbox.on_run = lambda _: FakeResult(success=False, stderr="Launch failed")
    with pytest.raises(RuntimeError, match="Launch failed"):
        anyio.run(agent, AgentState(messages=[ChatMessageUser(content="New task")]))
    run.sbox.on_run = None
    run.sbox.omit_session_event = False
    followup = AgentState(
        messages=[ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    anyio.run(agent, followup)
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]


def test_agents_use_separate_launch_files(run: Run) -> None:
    run([ChatMessageUser(content="Alice's task")])
    run([ChatMessageUser(content="Bob's task")])

    paths: list[str] = []
    for launch, task in zip(
        run.sbox.exec_remote_calls, ("Alice's task", "Bob's task"), strict=True
    ):
        cmd = launch["cmd"]
        _, _, _, prompt, _, events = shlex.split(cmd[2])
        patch = cmd[cmd.index("--patch") + 1]
        assert run.sbox.written[prompt] == task
        assert [PurePosixPath(path).name for path in (prompt, patch, events)] == [
            "prompt.txt",
            "inspect.patch.yml",
            "events.jsonl",
        ]
        assert launch["options"].env["DSH_HOME"] == "/root/.dsh-inspect"
        paths.extend((prompt, patch, events))
    assert len(set(paths)) == 6


def test_same_agent_concurrent_launches_keep_separate_files(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check() -> None:
        agent = run.agent()
        first_waiting, both_staged = anyio.Event(), anyio.Event()
        launch = run.sbox.exec_remote
        observed: list[tuple[str, str, str, str]] = []

        async def delayed_launch(
            cmd: list[str], options: Any, stream: bool
        ) -> FakeResult:
            _, _, _, prompt, _, events = shlex.split(cmd[2])
            patch = cmd[cmd.index("--patch") + 1]
            if first_waiting.is_set():
                both_staged.set()
            else:
                first_waiting.set()
                await both_staged.wait()
            observed.append((run.sbox.written[prompt], prompt, events, patch))
            return await launch(cmd, options, stream)

        monkeypatch.setattr(run.sbox, "exec_remote", delayed_launch)
        async with anyio.create_task_group() as group:
            group.start_soon(
                agent, AgentState(messages=[ChatMessageUser(content="First")])
            )
            await first_waiting.wait()
            group.start_soon(
                agent, AgentState(messages=[ChatMessageUser(content="Second")])
            )

        assert sorted(row[0] for row in observed) == ["First", "Second"]
        assert all(
            left != right
            for left, right in zip(observed[0][1:], observed[1][1:], strict=True)
        )
        assert len({bridge.kwargs["port"] for bridge in run.bridges}) == 2

    anyio.run(check)


@pytest.mark.parametrize(
    ("home", "expected"), [("/custom", "/custom"), ("custom", "/root/custom")]
)
def test_home_override_controls_fresh_and_resumed_storage(
    run: Run, home: str, expected: str
) -> None:
    agent = run.agent(env={"HOME": home, "XDG_CACHE_HOME": "/custom-cache"})
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
    anyio.run(
        agent,
        AgentState(
            messages=[
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Next"),
            ]
        ),
    )
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]
    assert [row["options"].env["HOME"] for row in run.sbox.exec_remote_calls] == [
        expected,
        expected,
    ]
    assert [row["options"].env["DSH_HOME"] for row in run.sbox.exec_remote_calls] == [
        f"{expected}/.dsh-inspect"
    ] * 2
    for launch in run.sbox.exec_remote_calls:
        assert launch["options"].env["XDG_CACHE_HOME"] == "/custom-cache"


@pytest.mark.parametrize("omitted", [False, True], ids=["mismatch", "omitted"])
def test_deepseek_checks_reported_resume_id(run: Run, omitted: bool) -> None:
    run([ChatMessageUser(content="First")])
    run.sbox.reported_session = OTHER_SESSION_ID
    run.sbox.omit_session_event = omitted
    if omitted:
        run([ChatMessageUser(content="Resume")], resume_session_id=SESSION_ID)
    else:
        with pytest.raises(
            RuntimeError,
            match=f"expected session {SESSION_ID}, reported {OTHER_SESSION_ID}",
        ):
            run([ChatMessageUser(content="Resume")], resume_session_id=SESSION_ID)


def test_deepseek_lookup_preserves_inspection_error(run: Run) -> None:
    run.sbox.lookup_error = True
    with pytest.raises(
        RuntimeError, match="failed to inspect sessions.*Permission denied"
    ):
        run([ChatMessageUser(content="Resume")], resume_session_id=SESSION_ID)
    assert not run.sbox.exec_remote_calls


@pytest.mark.parametrize(
    "reported", [None, "session-*", 1], ids=["omitted", "pattern", "non-string"]
)
def test_deepseek_successful_fresh_launch_requires_a_native_session_id(
    run: Run, reported: str | int | None
) -> None:
    run.sbox.omit_session_event = reported is None
    run.sbox.reported_session = reported
    error = (
        "DeepSeek did not report its native session ID"
        if reported is None
        else "DeepSeek reported an invalid native session ID"
    )
    with pytest.raises(RuntimeError, match=error):
        run([ChatMessageUser(content=PROMPT)])


def test_deepseek_canonicalizes_reported_session_ids(run: Run) -> None:
    run.sbox.reported_session = f"session-{SESSION_ID.removeprefix('session-').upper()}"
    agent = run.agent()
    first = ChatMessageUser(content=PROMPT)
    anyio.run(agent, AgentState(messages=[first]))
    anyio.run(
        agent,
        AgentState(
            messages=[
                first,
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Next"),
            ]
        ),
    )
    assert run.dsh_argv[run.dsh_argv.index("--session-id") + 1] == SESSION_ID


def test_explicit_session_survives_interrupted_setup(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run([ChatMessageUser(content=PROMPT)])
    agent = run.agent(resume_session_id=SESSION_ID)

    async def interrupt(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(run.sbox, "write_file", interrupt)
        with pytest.raises(TimeoutError):
            anyio.run(agent, AgentState(messages=[ChatMessageUser(content="Next")]))
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content="Next")]))
    assert len(run.sbox.exec_remote_calls) == 2
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]


def test_explicit_session_id_reattaches_in_configured_home(run: Run) -> None:
    env = {"DSH_HOME": "private-dsh"}
    run([ChatMessageUser(content=PROMPT)], env=env)
    resumed = run.agent(
        env=env, system_prompt="Use tabs.", resume_session_id=SESSION_ID
    )
    anyio.run(
        resumed,
        AgentState(
            messages=[
                ChatMessageSystem(content="Be terse."),
                ChatMessageUser(content="Next"),
            ]
        ),
    )
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]
    assert run.sbox.written[run.prompt_path] == "Next"

    run.sbox.next_session = OTHER_SESSION_ID
    fresh = ChatMessageUser(content="Independent task")
    anyio.run(resumed, AgentState(messages=[fresh]))
    assert "--session-id" not in run.dsh_argv
    assert run.sbox.written[run.prompt_path] == "Use tabs.\n\nIndependent task"
    anyio.run(
        resumed,
        AgentState(
            messages=[
                fresh,
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Follow-up"),
            ]
        ),
    )
    assert run.dsh_argv[-2:] == ["--session-id", OTHER_SESSION_ID]


@pytest.mark.parametrize(
    ("configured_home", "expected_home"),
    [
        pytest.param("", "/root/.dsh-inspect", id="empty"),
        pytest.param("private-dsh", "/root/private-dsh", id="relative"),
        pytest.param("/tmp/dsh/", "/tmp/dsh/", id="trailing-slash"),
    ],
)
def test_resumes_with_configured_home(
    run: Run, configured_home: str, expected_home: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = AsyncMock()
    monkeypatch.setattr(dsh_module, "install_skills", install)
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    agent = run.agent(env={"HOME": "", "DSH_HOME": configured_home}, skills=[skill])
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
    anyio.run(
        agent,
        AgentState(
            messages=[
                ChatMessageAssistant(content="right"),
                ChatMessageUser(content="Next"),
            ]
        ),
    )
    assert run.dsh_argv[-2:] == ["--session-id", SESSION_ID]
    for launch, call in zip(
        run.sbox.exec_remote_calls, install.await_args_list, strict=True
    ):
        cmd = launch["cmd"]
        patch = cmd[cmd.index("--patch") + 1]
        skills = str(PurePosixPath(patch).parent / "skills")
        assert call.args[-1] == skills
        rows = json.loads(run.sbox.written[patch])
        [provider] = next(row["insert"] for row in rows if "insert" in row)
        assert provider["id"] == "inspect-skills"
        assert provider["name"] == "@deepseek-ai/dsh-skill-filesystem"
        assert provider["config"] == {
            "providerName": "inspect",
            "includeDefaultRoots": False,
            "customSkillDirs": [skills],
        }
        assert launch["options"].env["HOME"] == "/root"
        assert launch["options"].env["DSH_HOME"] == expected_home
        assert shlex.split(launch["cmd"][2])[3].startswith(
            f"{expected_home.rstrip('/')}/inspect-"
        )


@pytest.mark.parametrize(
    "session_id", ["missing-prefix", "session-*", b"session-invalid"]
)
def test_rejects_invalid_session_id(session_id: str | bytes) -> None:
    with pytest.raises(
        ValueError, match="resume_session_id must be a valid native session ID"
    ):
        dsh_module.deepseek_harness(resume_session_id=session_id)


@pytest.mark.parametrize("case", ["no-pointer", "deleted-journal", "explicit-id"])
def test_refuses_to_resume_missing_session(
    run: Run, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.sbox.lookup_error = case == "no-pointer"
    agent = run.agent(resume_session_id=SESSION_ID if case == "explicit-id" else None)
    if case == "deleted-journal":
        anyio.run(agent, AgentState(messages=[ChatMessageUser(content=PROMPT)]))
        run.sbox.journals.clear()
    count = len(run.sbox.exec_remote_calls)

    messages: list[ChatMessage] = (
        [ChatMessageUser(content="Next")]
        if case == "explicit-id"
        else [ChatMessageAssistant(content="right"), ChatMessageUser(content="Next")]
    )
    reason = (
        "no owned session ID"
        if case == "no-pointer"
        else f"session {SESSION_ID} is missing"
    )
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(dsh_module, "ensure_agent_binary_installed", install)
    with pytest.raises(RuntimeError, match=reason):
        anyio.run(agent, AgentState(messages=messages))
    install.assert_not_awaited()
    assert len(run.sbox.exec_remote_calls) == count


def test_retry_refuses_to_resume_deleted_journal(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def incorrect_score(state: AgentState) -> list[Score]:
        run.sbox.journals.clear()
        return [Score(value=0)]

    monkeypatch.setattr(dsh_module, "score", incorrect_score)
    with pytest.raises(RuntimeError, match=f"session {SESSION_ID} is missing"):
        run([ChatMessageUser(content=PROMPT)], attempts=2)
    assert len(run.sbox.exec_remote_calls) == 1


def test_retry_after_refusal_without_session_id_raises_before_launch(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scored retry needs a native session to continue, even after a refusal."""

    def dsh(bridge: FakeBridge) -> FakeResult:
        _generation(
            bridge.consumer,
            conversation(root_task(PROMPT)),
            assistant("I can't help with that."),
            stop_reason="content_filter",
        )
        return FakeResult(success=False, stderr="dsh: turn ended: refusal")

    async def incorrect_score(state: AgentState) -> list[Score]:
        return [Score(value=0)]

    run.sbox.on_run = dsh
    run.sbox.omit_session_event = True
    monkeypatch.setattr(dsh_module, "score", incorrect_score)
    with pytest.raises(RuntimeError, match="no owned session ID"):
        run([ChatMessageUser(content=PROMPT)], attempts=2)
    assert len(run.sbox.exec_remote_calls) == 1


@pytest.mark.parametrize("retry", [False, True])
def test_resume_rechecks_journal_after_staging_prompt(
    run: Run, monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    write_file = run.sbox.write_file

    async def write_and_delete(
        path: str, contents: str, *, user: str | None = None
    ) -> None:
        await write_file(path, contents, user=user)
        if path.endswith("/prompt.txt") and run.sbox.exec_remote_calls:
            run.sbox.journals.clear()

    async def incorrect_score(state: AgentState) -> list[Score]:
        return [Score(value=0)]

    if not retry:
        run([ChatMessageUser(content=PROMPT)])
    monkeypatch.setattr(run.sbox, "write_file", write_and_delete)
    monkeypatch.setattr(dsh_module, "score", incorrect_score)
    with pytest.raises(RuntimeError, match=f"session {SESSION_ID} is missing"):
        run(
            [ChatMessageUser(content="Next")],
            attempts=2 if retry else 1,
            resume_session_id=None if retry else SESSION_ID,
        )
    assert len(run.sbox.exec_remote_calls) == 1


# ---------------------------------------------------------------------------
# credential boundary
# ---------------------------------------------------------------------------


@tool
def lookup() -> Tool:
    async def execute(query: str) -> str:
        """Look something up.

        Args:
            query: What to look up.
        """
        return query

    return execute


@tool
def purge() -> Tool:
    async def execute() -> str:
        """Delete everything."""
        return "gone"

    return execute


class FakeHostServer:
    """Stands in for inspect_ai's host-side MCP client (the `mcp` package)."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.created_with: dict[str, Any] = {}
        self.entered = 0
        self.exited = 0

    async def __aenter__(self) -> "FakeHostServer":
        self.entered += 1
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.exited += 1

    async def tools(self) -> list[Tool]:
        return [lookup(), purge()]


def _host_servers(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None = None
) -> dict[str, FakeHostServer]:
    """Replace the host-side client factories; servers created, by transport."""
    created: dict[str, FakeHostServer] = {}

    def factory(transport: str) -> Callable[..., FakeHostServer]:
        def create(**kwargs: Any) -> FakeHostServer:
            server = FakeHostServer(error)
            server.created_with = kwargs
            created[transport] = server
            return server

        return create

    monkeypatch.setattr(mcp_module, "mcp_server_http", factory("http"))
    monkeypatch.setattr(mcp_module, "mcp_server_sse", factory("sse"))
    return created


SECRET = "sk-live-secret-0123456789"

# every way a credential rides in an HTTP MCP server's configuration
CREDENTIALED_SERVERS = {
    "headers": MCPServerConfigHTTP(
        name="vault",
        type="http",
        url="https://mcp.example.com/mcp",
        headers={"Authorization": f"Bearer {SECRET}"},
    ),
    "url-user-and-password": MCPServerConfigHTTP(
        name="vault", type="http", url=f"https://user:{SECRET}@mcp.example.com/mcp"
    ),
    "url-query-token": MCPServerConfigHTTP(
        name="vault", type="http", url=f"https://mcp.example.com/mcp?api_key={SECRET}"
    ),
    "url-query-any-name": MCPServerConfigHTTP(
        name="vault", type="http", url=f"https://mcp.example.com/mcp?x={SECRET}"
    ),
}


def _placed_in_sandbox(run: Run) -> str:
    """Everything the agent wrote into, or ran in, the sandbox."""
    call = run.sbox.exec_remote_calls[-1]
    return json.dumps(
        {
            "env": call["options"].env,
            "argv": call["cmd"],
            "files": run.sbox.written,
            "execs": run.sbox.execs,
        }
    )


@pytest.mark.parametrize("form", sorted(CREDENTIALED_SERVERS))
def test_credentialed_http_server_is_connected_from_the_host(
    run: Run, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """Dsh's bash tool can read anything dsh can, including /proc/<pid>/fd.

    A credential handed to dsh is one the model can print, however it is
    delivered. So a server whose configuration carries one is never given to
    dsh: the host connects to it and dsh gets its tools through the bridge.
    """
    created = _host_servers(monkeypatch)
    server = CREDENTIALED_SERVERS[form]
    run([ChatMessageUser(content=PROMPT)], mcp_servers=[server])

    # the host-side client got the configuration as given
    host = created["http"]
    assert host.created_with == {
        "name": "vault",
        "url": server.url,
        "headers": server.headers,
    }
    # one connection for the run, closed after it
    assert (host.entered, host.exited) == (1, 1)

    # dsh sees a bridge endpoint with the server's name and tools
    [spec] = run.bridges[-1].kwargs["bridged_tools"]
    assert spec.name == "vault"
    assert [ToolDef(t).name for t in spec.tools] == ["lookup", "purge"]
    [row] = next(row["insert"] for row in run.patch if "insert" in row)
    assert row["config"] == {
        "serverName": "vault",
        "transport": "streamable-http",
        "url": "http://localhost:3201/mcp/vault",
        "failOnStartupError": True,
    }

    # and nothing of the server's own configuration is in the sandbox
    placed = _placed_in_sandbox(run)
    assert SECRET not in placed
    assert "mcp.example.com" not in placed
    assert "authorization" not in placed.lower()


def test_host_side_server_keeps_its_allowlist_and_transport(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inspect's client filters tools and speaks SSE, which dsh's own can't."""
    created = _host_servers(monkeypatch)
    run(
        [ChatMessageUser(content=PROMPT)],
        mcp_servers=[
            MCPServerConfigHTTP(
                name="vault",
                type="sse",
                url="https://mcp.example.com/sse",
                headers={"X-Api-Key": SECRET},
                tools=["look*"],
            )
        ],
    )
    assert list(created) == ["sse"]
    [spec] = run.bridges[-1].kwargs["bridged_tools"]
    assert [ToolDef(t).name for t in spec.tools] == ["lookup"]


def test_host_side_connection_failure_says_where_it_was_tried(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server only the sandbox can reach can't be connected from the host."""
    created = _host_servers(monkeypatch, error=ConnectionError("no route to host"))
    with pytest.raises(RuntimeError, match="from the Inspect host") as error:
        run(
            [ChatMessageUser(content=PROMPT)],
            mcp_servers=[CREDENTIALED_SERVERS["headers"]],
        )
    assert "no route to host" in str(error.value)
    assert "headers" in str(error.value)
    assert SECRET not in str(error.value)
    assert created["http"].entered == 1
    # nothing was launched
    assert run.sbox.exec_remote_calls == []


@pytest.mark.parametrize("form", ["url-user-and-password", "url-query-token"])
@pytest.mark.parametrize("grouped", [False, True], ids=["plain", "in-a-group"])
def test_host_side_connection_failure_keeps_url_credentials_out(
    run: Run, monkeypatch: pytest.MonkeyPatch, form: str, grouped: bool
) -> None:
    """An HTTP client's error names the URL it requested, credentials and all."""
    server = CREDENTIALED_SERVERS[form]
    cause: Exception = RuntimeError(
        f"Client error '401 Unauthorized' for url '{server.url}'"
    )
    if grouped:
        cause = ExceptionGroup("unhandled errors in a TaskGroup", [cause])
    _host_servers(monkeypatch, error=cause)
    with pytest.raises(RuntimeError, match="401 Unauthorized") as error:
        run([ChatMessageUser(content=PROMPT)], mcp_servers=[server])
    assert SECRET not in str(error.value)
    assert "mcp.example.com" in str(error.value)
    # and not in the traceback the eval log keeps, through the error's cause
    assert error.value.__cause__ is None and error.value.__suppress_context__


@pytest.mark.parametrize(
    "server",
    [
        MCPServerConfigStdio(
            name="github", command="gh-mcp", env={"GITHUB_TOKEN": SECRET}
        ),
        MCPServerConfigStdio(name="github", command="gh-mcp", env={"FOO": SECRET}),
        MCPServerConfigStdio(
            name="github", command="gh-mcp", args=["--api-key", SECRET]
        ),
        MCPServerConfigStdio(
            name="github", command="gh-mcp", args=[f"--token={SECRET}"]
        ),
        MCPServerConfigStdio(
            name="github", command="env", args=[f"GITHUB_TOKEN={SECRET}", "gh-mcp"]
        ),
        MCPServerConfigStdio(
            name="github",
            command="mcp-remote",
            args=["https://x/mcp", "--header", f"Authorization: Bearer {SECRET}"],
        ),
        MCPServerConfigStdio(name="github", command="gh-mcp", args=[SECRET]),
    ],
    ids=[
        "env-named-token",
        "env-key-shaped-value",
        "flag-then-value",
        "flag-with-value",
        "assignment-argument",
        "header-argument",
        "key-shaped-argument",
    ],
)
def test_stdio_server_credentials_are_refused(server: MCPServerConfigStdio) -> None:
    """A stdio server runs in the sandbox: its env and command line are readable there.

    There is nowhere in the sandbox to hide a credential for it, so a server
    configured with one is refused before anything is written.
    """
    with pytest.raises(ValueError, match="does not pass credentials") as error:
        dsh_module.deepseek_harness(mcp_servers=[server])
    assert SECRET not in str(error.value)


PLAIN_SECRET = "hunter2hunter2"


@pytest.mark.parametrize(
    ("server", "named"),
    [
        (
            MCPServerConfigStdio(
                name="db", command="pg-mcp", env={"PGPASSWORD": PLAIN_SECRET}
            ),
            "env PGPASSWORD",
        ),
        (
            MCPServerConfigStdio(
                name="db", command="mysql-mcp", env={"MYSQL_PWD": PLAIN_SECRET}
            ),
            "env MYSQL_PWD",
        ),
        (
            MCPServerConfigStdio(
                name="db", command="ngrok-mcp", env={"AUTHTOKEN": PLAIN_SECRET}
            ),
            "env AUTHTOKEN",
        ),
        (
            MCPServerConfigStdio(
                name="gh",
                command="docker",
                args=["run", f"--env=GITHUB_TOKEN={PLAIN_SECRET}", "gh-mcp"],
            ),
            "argument --env",
        ),
        (
            MCPServerConfigStdio(
                name="remote",
                command="mcp-remote",
                args=[f"https://mcp.example.com/mcp?api_key={PLAIN_SECRET}"],
            ),
            "an argument that looks like a credential",
        ),
        (
            MCPServerConfigStdio(
                name="remote",
                command="curl-mcp",
                args=[f"-HAuthorization: Bearer {PLAIN_SECRET}"],
            ),
            "argument -H",
        ),
        (
            MCPServerConfigStdio(
                name="remote", command="srv", args=[f"--token:{PLAIN_SECRET}"]
            ),
            "argument --token",
        ),
    ],
    ids=[
        "run-together-password",
        "pwd-suffix",
        "run-together-token",
        "assignment-in-a-flag",
        "url-query-argument",
        "short-flag-with-header",
        "flag-with-colon",
    ],
)
def test_stdio_credentials_under_other_names_and_forms(
    server: MCPServerConfigStdio, named: str
) -> None:
    """Values that aren't key-shaped, so found by name or form, never echoed."""
    with pytest.raises(ValueError, match="does not pass credentials") as error:
        dsh_module.deepseek_harness(mcp_servers=[server])
    assert f"({named})" in str(error.value)
    assert PLAIN_SECRET not in str(error.value)


def test_stdio_settings_that_only_look_like_credentials_pass() -> None:
    dsh_module.deepseek_harness(
        mcp_servers=[
            MCPServerConfigStdio(
                name="files",
                command="files-mcp",
                args=["--root", "/srv", "https://docs.example.com/mcp?project=acme"],
                env={
                    "PWD": "/srv",
                    "MAX_TOKENS": "1000",
                    "AUTHOR": "me",
                    "DOCS_URL": "https://docs.example.com/search?q=mcp&page=2",
                },
            )
        ]
    )


@pytest.mark.parametrize(
    "value",
    [
        f"https://mcp.example.com/mcp?api_key={PLAIN_SECRET}",
        f"https://mcp.example.com/mcp?project=acme&access_token={PLAIN_SECRET}",
        f"https://mcp.example.com/mcp?api%5Fkey={PLAIN_SECRET}",
        f"https://app.example.com/callback#access_token={PLAIN_SECRET}",
        f'{{"url": "https://mcp.example.com/mcp?api_key={PLAIN_SECRET}"}}',
        f"https://a.example.com/mcp?region=eu,https://b.example.com/mcp?token={PLAIN_SECRET}",
    ],
    ids=[
        "query",
        "later-parameter",
        "percent-encoded-name",
        "fragment",
        "url-in-json",
        "second-url-of-a-list",
    ],
)
def test_credentialed_url_in_stdio_env_never_reaches_the_sandbox(
    run: Run, value: str
) -> None:
    """A URL with a token in its query is refused in `env`, as it is in `args`.

    And refused at launch: no bridge is started, and nothing is written or
    run in the sandbox.
    """
    server = MCPServerConfigStdio(
        name="remote", command="mcp-remote", env={"MCP_SERVER_URL": value}
    )
    with pytest.raises(ValueError, match="does not pass credentials") as error:
        run([ChatMessageUser(content=PROMPT)], mcp_servers=[server])
    assert "(env MCP_SERVER_URL)" in str(error.value)
    assert PLAIN_SECRET not in str(error.value)
    assert run.bridges == []
    assert run.sbox.written == {}
    assert run.sbox.execs == [] and run.sbox.exec_remote_calls == []


def test_mcp_server_names_must_be_unique_wherever_they_are_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_servers(monkeypatch)
    with pytest.raises(ValueError, match="must be unique.*: vault"):
        dsh_module.deepseek_harness(
            mcp_servers=[
                CREDENTIALED_SERVERS["headers"],
                MCPServerConfigStdio(name="vault", command="vault-mcp"),
            ]
        )
    with pytest.raises(ValueError, match="must be unique.*: tools"):
        dsh_module.deepseek_harness(
            mcp_servers=[MCPServerConfigStdio(name="tools", command="srv")],
            bridged_tools=[lookup()],
        )


def test_nothing_placed_in_the_sandbox_carries_a_credential(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the host's real provider keys must not follow dsh into the sandbox
    for name in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "sk-live-host-secret")

    run(
        [ChatMessageUser(content=PROMPT)],
        mcp_servers=[
            MCPServerConfigHTTP(name="docs", type="http", url="http://docs:8080/mcp"),
            MCPServerConfigStdio(
                name="memory",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-memory"],
                env={"MEMORY_FILE_PATH": "/tmp/memory.json", "MAX_TOKENS": "1000"},
            ),
        ],
        bridged_tools=[lookup()],
    )

    call = run.sbox.exec_remote_calls[-1]
    env = call["options"].env
    # only the bridge's dummy key
    assert {k: v for k, v in env.items() if k.endswith("_API_KEY")} == {
        "DEEPSEEK_API_KEY": "sk-inspect-bridge"
    }
    assert env["DEEPSEEK_BASE_URL"] == "http://localhost:3201"

    placed = json.dumps(
        {
            "env": env,
            "argv": call["cmd"],
            "files": run.sbox.written,
            "execs": run.sbox.execs,
        }
    )
    assert "sk-live" not in placed
    # nor is the profile patch smuggled in through a descriptor: one dsh
    # inherits stays readable at /proc/<pid>/fd for as long as dsh runs
    assert "/dev/fd" not in placed

    # the profile patch is an ordinary file: it has nothing to hide
    servers = {
        row["config"]["serverName"]: row["config"]
        for row in next(row["insert"] for row in run.patch if "insert" in row)
    }
    assert set(servers) == {"docs", "memory", "tools"}
    assert all("headers" not in config for config in servers.values())
    assert servers["tools"]["url"] == "http://localhost:3201/mcp/tools"


# ---------------------------------------------------------------------------
# bridge wiring
# ---------------------------------------------------------------------------


def test_plain_tools_become_one_bridged_server(run: Run) -> None:
    @tool
    def lookup() -> Tool:
        async def execute(query: str) -> str:
            """Look something up.

            Args:
                query: What to look up.
            """
            return query

        return execute

    spec = BridgedToolsSpec(name="extra", tools=[lookup()])
    run([ChatMessageUser(content=PROMPT)], bridged_tools=[lookup(), spec])

    specs = run.bridges[-1].kwargs["bridged_tools"]
    assert [s.name for s in specs] == ["extra", "tools"]
    assert [ToolDef(t).name for t in specs[1].tools] == ["lookup"]

    with pytest.raises(TypeError, match="Tool or BridgedToolsSpec"):
        dsh_module.deepseek_harness(bridged_tools=["lookup"])
    with pytest.raises(ValueError, match="server names"):
        dsh_module.deepseek_harness(
            bridged_tools=[BridgedToolsSpec(name="my.tools", tools=[lookup()])]
        )


def test_bridge_is_given_the_classifying_filter_and_the_sink(run: Run) -> None:
    """The filter classifies even when the caller passed none."""
    run([ChatMessageUser(content=PROMPT)])
    kwargs = run.bridges[-1].kwargs
    assert isinstance(kwargs["model_event_sink"], DshConsumer)
    assert kwargs["retry_refusals"] is None
    # every model name dsh sends reaches the agent's model: its own, and the
    # one the request behind dsh's web_search tool names
    aliases = kwargs["model_aliases"]
    assert len(aliases) == 2
    served = aliases["deepseek-v4-flash"]
    assert all(model is served for model in aliases.values())

    async def stamp(messages: list[ChatMessage]) -> AgentBridgeContext | None:
        with bridged_request_scope("mockllm/model"):
            await kwargs["filter"](
                get_model("mockllm/model"), messages, [], None, GenerateConfig()
            )
            return current_agent_bridge_context()

    assert anyio.run(stamp, conversation(root_task(PROMPT))) == AgentBridgeContext(
        "root"
    )
    assert anyio.run(
        stamp, conversation(child_task("do it", "agent-1"))
    ) == AgentBridgeContext("subagent", subagent_id="agent-1")


# ---------------------------------------------------------------------------
# exits
# ---------------------------------------------------------------------------


def test_refusal_exit_is_scored_not_raised(run: Run) -> None:
    """Dsh exits 1 after a refused turn the bridge has already recorded."""
    refusal: list[ModelOutput] = []

    def dsh(bridge: FakeBridge) -> FakeResult:
        refusal.append(
            _generation(
                bridge.consumer,
                conversation(root_task(PROMPT)),
                assistant("I can't help with that."),
                stop_reason="content_filter",
            )
        )
        return FakeResult(success=False, stderr="dsh: turn ended: refusal")

    run.sbox.on_run = dsh
    run.sbox.omit_session_event = True
    state = run([ChatMessageUser(content=PROMPT)])
    assert state.output is refusal[0]
    assert state.output.stop_reason == "content_filter"


def test_failed_exit_raises_and_closes_open_spans(run: Run) -> None:
    def dsh(bridge: FakeBridge) -> FakeResult:
        _generation(
            bridge.consumer,
            conversation(root_task(PROMPT)),
            assistant("", [delegation_call("c1", "do it", "alpha")]),
        )
        return FakeResult(success=False, stderr="dsh: TRANSPORT: connection reset")

    run.sbox.on_run = dsh
    with pytest.raises(RuntimeError, match="connection reset"):
        run([ChatMessageUser(content=PROMPT)])

    events = transcript().events
    assert [e.id for e in events if isinstance(e, SpanBeginEvent)] == ["agent-c1"]
    assert [e.id for e in events if isinstance(e, SpanEndEvent)] == ["agent-c1"]


def test_a_childs_refusal_does_not_excuse_a_failed_exit(run: Run) -> None:
    def dsh(bridge: FakeBridge) -> FakeResult:
        consumer = bridge.consumer
        _generation(
            consumer,
            conversation(root_task(PROMPT)),
            assistant("", [delegation_call("c1", "do it", "alpha")]),
        )
        _generation(
            consumer,
            conversation(child_task("do it", "alpha")),
            assistant("No."),
            stop_reason="content_filter",
        )
        return FakeResult(success=False, stderr="dsh: crashed")

    run.sbox.on_run = dsh
    with pytest.raises(RuntimeError, match="crashed"):
        run([ChatMessageUser(content=PROMPT)])


# ---------------------------------------------------------------------------
# the sample's answer is the root agent's
# ---------------------------------------------------------------------------


def test_root_answer_replaces_a_tracked_child_thread(run: Run) -> None:
    """The bridge can be left tracking a sub-agent's thread (see test_..._trajectory)."""
    answers: dict[str, ModelOutput] = {}

    def dsh(bridge: FakeBridge) -> None:
        consumer = bridge.consumer
        root = conversation(root_task(PROMPT))
        start = assistant("", [delegation_call("c1", "do it", "alpha")])
        _generation(consumer, root, start)
        child = conversation(child_task("do it", "alpha"))
        answers["child"] = _generation(consumer, child, assistant("child answer"))
        answers["root"] = _generation(
            consumer, [*root, start], assistant("root answer")
        )
        # what the bridge's own tracking would have reported
        bridge.state.messages = [*child, answers["child"].message]
        bridge.state.output = answers["child"]

    run.sbox.on_run = dsh
    state = run([ChatMessageUser(content=PROMPT)])
    assert state.output is answers["root"]
    assert state.messages[-1].text == "root answer"
    assert state.messages[1].text.startswith(PROMPT)

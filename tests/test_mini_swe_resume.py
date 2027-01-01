import importlib
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import Score
from inspect_ai.util import ExecResult, Store, store
from inspect_ai.util._store import init_subtask_store
from inspect_swe._mini_swe_agent.resumable_agent import ResumableAgent

mini_module = importlib.import_module("inspect_swe._mini_swe_agent.mini_swe_agent")


def output_trajectory(cmd: list[str]) -> str:
    return cmd[cmd.index("--output") + 1]


class FakeSandbox:
    def __init__(self) -> None:
        self.exec_remote_calls: list[dict[str, Any]] = []
        self.user: str | None = None
        self.trajectories: set[str] = set()
        self.launch_result = ExecResult(True, 0, "", "")

    async def exec(self, cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        assert kwargs.get("user") == self.user
        exists = cmd[:2] != ["test", "-f"] or cmd[2] in self.trajectories
        return ExecResult(exists, 0 if exists else 1, "", "")

    async def write_file(self, path: str, contents: str) -> None:
        pass

    async def exec_remote(
        self, cmd: list[str], options: Any, stream: bool
    ) -> ExecResult[str]:
        assert options.user == self.user
        self.exec_remote_calls.append({"cmd": cmd, "env": options.env})
        if self.launch_result.success:
            self.trajectories.add(output_trajectory(cmd))
        return self.launch_result


@pytest.fixture
def mini_sandbox(monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    sbox = FakeSandbox()
    init_subtask_store(Store())

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **_: Any
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(state=state, port=3001)

    monkeypatch.setattr(mini_module, "sandbox_env", lambda *_: sbox)
    monkeypatch.setattr(mini_module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(
        mini_module, "resolve_agent_cwd", AsyncMock(return_value="/root")
    )
    monkeypatch.setattr(
        mini_module, "ensure_agent_wheel_installed", AsyncMock(return_value="mini")
    )
    return sbox


@pytest.mark.parametrize(
    ("session_id", "centaur", "message"),
    [
        ("not-a-uuid", False, "valid native session ID"),
        ("49a151e7-d736-414e-a9bf-618b3cb2fc84", True, "headless mode"),
    ],
    ids=["invalid-id", "centaur"],
)
def test_mini_validates_resume_session_id(
    session_id: str, centaur: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        mini_module.mini_swe_agent(resume_session_id=session_id, centaur=centaur)


@pytest.mark.parametrize("after_setup", [False, True])
async def test_mini_checks_limits_before_setup_and_dispatch(
    mini_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch, after_setup: bool
) -> None:
    stop = RuntimeError("launch blocked")
    check = Mock(side_effect=[None, stop] if after_setup else [stop])
    install = AsyncMock(return_value="mini")
    monkeypatch.setattr(mini_module, "check_agent_launch_limits", check)
    monkeypatch.setattr(mini_module, "ensure_agent_wheel_installed", install)
    agent = mini_module.mini_swe_agent(model="mockllm/model")

    with pytest.raises(RuntimeError, match="launch blocked"):
        await agent(AgentState(messages=[ChatMessageUser(content="First task")]))
    assert install.await_count == int(after_setup)
    assert not mini_sandbox.exec_remote_calls


async def test_mini_refuses_trajectory_removed_between_attempts(
    mini_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def score_and_delete(state: AgentState) -> list[Score]:
        mini_sandbox.trajectories.clear()
        return [Score(value=0)]

    monkeypatch.setattr(mini_module, "score", score_and_delete)
    agent = mini_module.mini_swe_agent(model="mockllm/model", attempts=2)
    with pytest.raises(RuntimeError, match="Cannot resume mini-swe-agent:.*missing"):
        await agent(AgentState(messages=[ChatMessageUser(content="First task")]))
    assert len(mini_sandbox.exec_remote_calls) == 1


async def test_mini_isolates_one_agent_across_stores(mini_sandbox: FakeSandbox) -> None:
    agent = mini_module.mini_swe_agent(model="mockllm/model")
    samples = [Store(), Store()]
    paths = []
    for sample in samples:
        init_subtask_store(sample)
        await agent(AgentState(messages=[ChatMessageUser(content="Task")]))
        paths.append(output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]))
    assert paths[0] != paths[1]
    sessions = list(zip(samples, paths, strict=True))
    for sample, path in [*sessions, deepcopy(sessions[0])]:
        init_subtask_store(sample)
        await agent(
            AgentState(
                messages=[
                    ChatMessageAssistant(content="Done"),
                    ChatMessageUser(content="Next"),
                ]
            )
        )
        call = mini_sandbox.exec_remote_calls[-1]
        assert output_trajectory(call["cmd"]) == path
        assert call["env"]["MSWEA_RESUME"] == "true"


async def test_mini_applies_explicit_resume_in_each_store(
    mini_sandbox: FakeSandbox,
) -> None:
    sid = str(uuid4())
    path = f"/var/tmp/.mini-swe-trajectory-{sid}.json"
    mini_sandbox.trajectories.add(path)
    agent = mini_module.mini_swe_agent(model="mockllm/model", resume_session_id=sid)
    fresh = AgentState(messages=[ChatMessageUser(content="Task")])
    followup = AgentState(
        messages=[ChatMessageAssistant(content="Done"), ChatMessageUser(content="Next")]
    )
    await agent(fresh)
    assert output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]) == path
    parent = store()
    init_subtask_store(deepcopy(parent))
    await agent(fresh)
    assert output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]) != path
    init_subtask_store(parent)
    await agent(followup)
    assert output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]) == path
    init_subtask_store(Store())
    await agent(fresh)
    assert output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]) == path


async def test_mini_resumes_only_its_own_trajectory(mini_sandbox: FakeSandbox) -> None:
    alice = mini_module.mini_swe_agent(model="mockllm/model")
    bob = mini_module.mini_swe_agent(model="mockllm/model")
    first = ChatMessageUser(content="First task")
    await alice(AgentState(messages=[first]))
    await bob(AgentState(messages=[ChatMessageUser(content="Other task")]))
    await alice(
        AgentState(messages=[first, ChatMessageAssistant(content="Done"), first])
    )

    alice_first, bob_first, alice_second = [
        output_trajectory(call["cmd"]) for call in mini_sandbox.exec_remote_calls
    ]
    assert alice_first == alice_second
    assert alice_first != bob_first
    assert mini_sandbox.exec_remote_calls[-1]["env"]["MSWEA_RESUME"] == "true"


@pytest.mark.parametrize("case", ["unowned", "deleted", "explicit"])
async def test_mini_refuses_missing_trajectory_before_launch(
    mini_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    alice = mini_module.mini_swe_agent(
        model="mockllm/model",
        resume_session_id=str(uuid4()) if case == "explicit" else None,
    )
    first = ChatMessageUser(content="First task")
    state = AgentState(messages=[first])
    if case == "deleted":
        await alice(AgentState(messages=[first]))
        mini_sandbox.trajectories.clear()
    if case != "explicit":
        state.messages.extend([ChatMessageAssistant(content="Done"), first])
    launches = len(mini_sandbox.exec_remote_calls)
    install = AsyncMock(side_effect=RuntimeError("Mini installation failed"))
    monkeypatch.setattr(mini_module, "ensure_agent_wheel_installed", install)

    reason = "no owned session ID" if case == "unowned" else "is missing"
    with pytest.raises(RuntimeError, match=reason):
        await alice(state)
    assert len(mini_sandbox.exec_remote_calls) == launches
    install.assert_not_awaited()


async def test_mini_refuses_trajectory_removed_during_setup(
    mini_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = mini_module.mini_swe_agent(model="mockllm/model")
    first = ChatMessageUser(content="First task")
    await agent(AgentState(messages=[first]))

    async def install(*_: Any, **__: Any) -> str:
        mini_sandbox.trajectories.clear()
        return "mini"

    monkeypatch.setattr(mini_module, "ensure_agent_wheel_installed", install)
    with pytest.raises(RuntimeError, match="Cannot resume mini-swe-agent:.*missing"):
        await agent(
            AgentState(messages=[first, ChatMessageAssistant(content="Done"), first])
        )
    assert len(mini_sandbox.exec_remote_calls) == 1


async def test_mini_retries_attachment_after_interrupted_setup(
    mini_sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = str(uuid4())
    trajectory = f"/var/tmp/.mini-swe-trajectory-{session_id}.json"
    mini_sandbox.trajectories.add(trajectory)
    agent = mini_module.mini_swe_agent(
        model="mockllm/model", resume_session_id=session_id
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            mini_module,
            "ensure_agent_wheel_installed",
            AsyncMock(side_effect=TimeoutError),
        )
        with pytest.raises(TimeoutError):
            await agent(AgentState(messages=[ChatMessageUser(content="Continue")]))
    await agent(AgentState(messages=[ChatMessageUser(content="Continue")]))
    (call,) = mini_sandbox.exec_remote_calls
    assert output_trajectory(call["cmd"]) == trajectory
    assert call["env"]["MSWEA_RESUME"] == "true"


async def test_mini_attaches_by_uuid(mini_sandbox: FakeSandbox) -> None:
    session_id = str(uuid4())
    trajectory = f"/var/tmp/.mini-swe-trajectory-{session_id}.json"
    mini_sandbox.trajectories.add(trajectory)
    mini_sandbox.user = "worker"
    agent = mini_module.mini_swe_agent(
        model="mockllm/model", user="worker", resume_session_id=session_id.upper()
    )
    await agent(AgentState(messages=[ChatMessageUser(content="Continue")]))

    (call,) = mini_sandbox.exec_remote_calls
    assert output_trajectory(call["cmd"]) == trajectory
    assert call["env"]["MSWEA_RESUME"] == "true"

    fresh = ChatMessageUser(content="Start fresh")
    await agent(AgentState(messages=[fresh]))
    independent = mini_sandbox.exec_remote_calls[-1]
    fresh_trajectory = output_trajectory(independent["cmd"])
    assert fresh_trajectory != trajectory
    assert independent["env"]["MSWEA_RESUME"] == "false"
    await agent(
        AgentState(
            messages=[
                fresh,
                ChatMessageAssistant(content="Done"),
                ChatMessageUser(content="Follow-up"),
            ]
        )
    )
    assert (
        output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"]) == fresh_trajectory
    )


async def test_mini_failed_launch_preserves_session_ownership(
    mini_sandbox: FakeSandbox,
) -> None:
    agent = mini_module.mini_swe_agent(model="mockllm/model")
    first = ChatMessageUser(content="First task")
    reply = ChatMessageAssistant(content="Done")
    follow_up = ChatMessageUser(content="Continue")
    success = ExecResult(True, 0, "", "")
    failure = ExecResult(False, 1, "", "Startup failed")

    mini_sandbox.launch_result = failure
    with pytest.raises(RuntimeError, match="Error executing mini-swe-agent"):
        await agent(AgentState(messages=[first]))
    mini_sandbox.launch_result = success
    with pytest.raises(RuntimeError, match="no owned session ID"):
        await agent(AgentState(messages=[first, reply, follow_up]))

    await agent(AgentState(messages=[first]))
    owned = output_trajectory(mini_sandbox.exec_remote_calls[-1]["cmd"])
    mini_sandbox.launch_result = failure
    with pytest.raises(RuntimeError, match="Error executing mini-swe-agent"):
        await agent(AgentState(messages=[ChatMessageUser(content="New conversation")]))
    mini_sandbox.launch_result = success
    await agent(AgentState(messages=[first, reply, follow_up]))

    resumed = mini_sandbox.exec_remote_calls[-1]
    assert output_trajectory(resumed["cmd"]) == owned
    assert resumed["env"]["MSWEA_RESUME"] == "true"


async def test_mini_carries_system_context_on_fresh_launch(
    mini_sandbox: FakeSandbox,
) -> None:
    agent = mini_module.mini_swe_agent(
        model="mockllm/model", system_prompt="Append instructions here"
    )
    await agent(
        AgentState(
            messages=[
                ChatMessageSystem(content="Initial instructions"),
                ChatMessageUser(content="First task"),
            ]
        )
    )

    (call,) = mini_sandbox.exec_remote_calls
    assert call["cmd"][-2:] == ["--task", "First task"]
    assert call["env"]["INSPECT_SWE_MINI_SYSTEM_PROMPT"] == (
        "Initial instructions\n\nAppend instructions here"
    )


async def test_mini_sends_only_new_task_on_resume(mini_sandbox: FakeSandbox) -> None:
    agent = mini_module.mini_swe_agent(
        model="mockllm/model", system_prompt="Append instructions here"
    )
    system = ChatMessageSystem(content="Initial instructions")
    first = ChatMessageUser(content="First task")
    second = ChatMessageUser(content="New task")
    await agent(AgentState(messages=[system, first]))
    await agent(
        AgentState(
            messages=[system, first, ChatMessageAssistant(content="Done"), second]
        )
    )

    _, resumed = mini_sandbox.exec_remote_calls
    assert resumed["cmd"][-2:] == ["--task", second.text]
    assert not resumed["env"].get("INSPECT_SWE_MINI_SYSTEM_PROMPT")


@pytest.fixture
def mini_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ResumableAgent:
    model = Mock()
    model.format_message.side_effect = dict
    model.get_template_vars.return_value = {}
    model.serialize.return_value = {}
    env = Mock()
    env.get_template_vars.return_value = {}
    env.serialize.return_value = {}
    agent = ResumableAgent(
        model,
        env,
        system_template="Native instructions.\n",
        instance_template="Task: {{ task }}",
        output_path=tmp_path / "trajectory.json",
    )
    monkeypatch.setattr(agent, "step", lambda: agent.add_messages({"role": "exit"}))
    return agent


def test_mini_renders_literal_system_text(
    mini_agent: ResumableAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    instructions = (
        "Show the closing tag {% endraw %} and a literal backtick `.\n\n"
        "Keep {{ missing }} and {% raw %} as written.\nSecond line."
    )
    monkeypatch.setenv("INSPECT_SWE_MINI_SYSTEM_PROMPT", instructions)
    monkeypatch.setenv("MSWEA_RESUME", "false")
    mini_agent.run("Write a file.")

    assert mini_agent.messages[:2] == [
        {"role": "system", "content": f"Native instructions.\n\n{instructions}"},
        {"role": "user", "content": "Task: Write a file."},
    ]


def test_mini_keeps_native_system_template_without_instructions(
    mini_agent: ResumableAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INSPECT_SWE_MINI_SYSTEM_PROMPT", "")
    monkeypatch.setenv("MSWEA_RESUME", "false")
    mini_agent.run("Write a file.")

    assert mini_agent.messages[0] == {
        "role": "system",
        "content": "Native instructions.",
    }


def test_mini_hides_instructions_from_agent_commands(
    mini_agent: ResumableAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Commands the model runs inherit os.environ.
    monkeypatch.setenv("INSPECT_SWE_MINI_SYSTEM_PROMPT", "Caller instructions")
    monkeypatch.setenv("MSWEA_RESUME", "false")
    mini_agent.run("Write a file.")

    assert "INSPECT_SWE_MINI_SYSTEM_PROMPT" not in os.environ


def test_mini_appends_resume_task_with_exit_reminder(
    mini_agent: ResumableAgent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = [
        {"role": "system", "content": "Original instructions"},
        {"role": "user", "content": "Original task"},
        {"role": "assistant", "content": "Done"},
    ]
    (tmp_path / "trajectory.json").write_text(
        json.dumps({"trajectory_format": "mini-swe-agent-1.1", "messages": history})
    )
    monkeypatch.setenv("MSWEA_RESUME", "true")
    task = "  New task\nKeep this spacing.\n"
    mini_agent.run(task)

    assert mini_agent.messages[:-1] == history + [
        {
            "role": "user",
            "content": task + "\n\nWhen you are done, submit by running: "
            "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`",
        }
    ]

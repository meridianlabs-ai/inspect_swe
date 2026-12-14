"""mini-swe-agent runs keep the task's PYTHONPATH away from mini but give it to the model.

mini imports ResumableAgent (and, in centaur mode, CentaurAgent) from the
agent file's directory, so mini's interpreter starts with only that directory
on PYTHONPATH: the task's own path can hold incompatible versions of mini's
dependencies. The model's commands inherit mini's environment, so the agent
module puts the task's PYTHONPATH (from the image or the caller's `env=`) back.
"""

import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import anyio
import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import ChatMessageUser
from inspect_swe._mini_swe_agent import resumable_agent
from inspect_swe._mini_swe_agent.setup import RESUMABLE_AGENT_PATH

mini_module = importlib.import_module("inspect_swe._mini_swe_agent.mini_swe_agent")
mini_setup = importlib.import_module("inspect_swe._mini_swe_agent.setup")
sandbox_module = importlib.import_module("inspect_swe._util.sandbox")

# The env var that carries the task's PYTHONPATH to the agent module. A literal,
# not an import, so this file also runs against code that predates the name.
TASK_PYTHONPATH_ENV_WIRE_NAME = "INSPECT_SWE_TASK_PYTHONPATH"

AGENT_DIR = RESUMABLE_AGENT_PATH.rsplit("/", 1)[0]
BASH = shutil.which("bash") or "/bin/bash"
AGENT_MODULE_DIR = Path(resumable_agent.__file__).parent

# Stands in for mini: records the PYTHONPATH its interpreter starts with, loads
# the agent module the way mini's --agent-class does, then records what the
# model's commands would inherit.
FAKE_MINI_PY = f"""import json, os, sys
started_with = os.environ.get("PYTHONPATH")
sys.path.insert(0, {str(AGENT_MODULE_DIR)!r})
import resumable_agent
print(json.dumps({{"mini": started_with, "model": os.environ.get("PYTHONPATH")}}))
"""


def write_fake_mini(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mini.py"
    script.write_text(FAKE_MINI_PY)
    # A bash wrapper, so a Python path with spaces still works.
    mini = tmp_path / "mini"
    mini.write_text(
        f"#!{BASH}\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    )
    mini.chmod(0o755)
    return mini


class FakeResult:
    success = True
    returncode = 0
    stdout = ""
    stderr = ""


class FakeSandbox:
    def __init__(self) -> None:
        self.exec_remote_calls: list[dict[str, Any]] = []

    async def exec(self, cmd: list[str], **kwargs: Any) -> FakeResult:
        return FakeResult()

    async def write_file(self, path: str, contents: str) -> None:
        pass

    async def exec_remote(
        self, cmd: list[str], options: Any, stream: bool
    ) -> FakeResult:
        self.exec_remote_calls.append({"cmd": cmd, "env": options.env})
        return FakeResult()


class FakeBridge:
    port = 3001

    def __init__(self, state: AgentState) -> None:
        self.state = state


class FakeStore:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.values[key] = value


def run_mini_swe_agent(
    monkeypatch: pytest.MonkeyPatch, fake_mini: Path, **kwargs: Any
) -> dict[str, Any]:
    """Run mini_swe_agent's execute() against fakes; return its exec_remote call."""
    sbox = FakeSandbox()
    store = FakeStore()

    @asynccontextmanager
    async def fake_bridge(state: AgentState, **_: Any) -> AsyncIterator[FakeBridge]:
        yield FakeBridge(state)

    async def fake_cwd(*_: Any) -> str:
        return "/root"

    async def fake_install(*_: Any, **__: Any) -> str:
        return str(fake_mini)

    monkeypatch.setattr(mini_module, "sandbox_env", lambda *_: sbox)
    monkeypatch.setattr(mini_module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(mini_module, "resolve_agent_cwd", fake_cwd)
    monkeypatch.setattr(mini_module, "ensure_agent_wheel_installed", fake_install)
    monkeypatch.setattr(sandbox_module, "store", lambda: store)
    monkeypatch.setattr(mini_module, "store", lambda: store)

    agent = mini_module.mini_swe_agent(model="mockllm/model", **kwargs)
    anyio.run(agent, AgentState(messages=[ChatMessageUser(content="hi")]))
    (call,) = sbox.exec_remote_calls
    return call


@pytest.mark.parametrize(
    "caller_env, image_env, task_pythonpath",
    [
        (None, {}, None),
        (None, {"PYTHONPATH": "/opt/image"}, "/opt/image"),
        (None, {"PYTHONPATH": ""}, ""),
        ({"PYTHONPATH": "/opt/caller"}, {}, "/opt/caller"),
        # A task toolchain PATH without coreutils: mini still has to start.
        (None, {"PYTHONPATH": "/opt/image", "PATH": "/nonexistent"}, "/opt/image"),
    ],
)
def test_unattended_mini_isolates_and_restores_pythonpath(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caller_env: dict[str, str] | None,
    image_env: dict[str, str],
    task_pythonpath: str | None,
) -> None:
    call = run_mini_swe_agent(monkeypatch, write_fake_mini(tmp_path), env=caller_env)

    # The sandbox applies the exec env on top of its own (image) environment.
    base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    assert call["cmd"][0] == "bash"
    result = subprocess.run(
        [BASH, *call["cmd"][1:]],
        env=base | image_env | call["env"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen == {"mini": AGENT_DIR, "model": task_pythonpath}


def test_centaur_alias_isolates_and_restores_pythonpath(tmp_path: Path) -> None:
    bashrc = mini_module._centaur_bashrc(
        mini_cmd=[str(write_fake_mini(tmp_path))],
        agent_env={"PYTHONPATH": "/caller/lib"},
    )
    script = tmp_path / "run.sh"
    script.write_text(f"shopt -s expand_aliases\n{bashrc}\nmini\n")
    result = subprocess.run(
        ["bash", "--norc", str(script)], capture_output=True, text=True, check=True
    )
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen == {"mini": AGENT_DIR, "model": "/caller/lib"}


@pytest.mark.parametrize(
    "environ, expected",
    [
        # "=" plus the value when the task set PYTHONPATH, "" when it didn't.
        (
            {TASK_PYTHONPATH_ENV_WIRE_NAME: "=/opt/task", "PYTHONPATH": "/var/tmp"},
            "/opt/task",
        ),
        ({TASK_PYTHONPATH_ENV_WIRE_NAME: "=", "PYTHONPATH": "/var/tmp"}, ""),
        ({TASK_PYTHONPATH_ENV_WIRE_NAME: "", "PYTHONPATH": "/var/tmp"}, None),
        ({"PYTHONPATH": "/somewhere"}, "/somewhere"),
    ],
)
def test_agent_module_restores_task_pythonpath(
    environ: dict[str, str], expected: str | None
) -> None:
    # Import the module the way mini does, in a fresh interpreter whose whole
    # environment is `environ`, and report what the model's commands inherit.
    probe = (
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(AGENT_MODULE_DIR)!r})\n"
        "import resumable_agent\n"
        "print(json.dumps(dict(os.environ)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        # The child keeps the suite's home isolation (tests/conftest.py).
        env={
            **environ,
            "MSWEA_GLOBAL_CONFIG_DIR": os.environ["MSWEA_GLOBAL_CONFIG_DIR"],
        },
        capture_output=True,
        text=True,
        check=True,
    )
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen.get("PYTHONPATH") == expected
    assert TASK_PYTHONPATH_ENV_WIRE_NAME not in seen


def test_agent_module_and_setup_agree_on_the_variable_name() -> None:
    # resumable_agent.py runs in the sandbox without inspect_swe, so it
    # repeats the name instead of importing it.
    assert (
        resumable_agent._TASK_PYTHONPATH_ENV
        == mini_setup.TASK_PYTHONPATH_ENV
        == TASK_PYTHONPATH_ENV_WIRE_NAME
    )

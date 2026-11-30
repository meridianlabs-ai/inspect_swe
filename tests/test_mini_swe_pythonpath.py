"""Unattended mini-swe-agent runs keep the sandbox's PYTHONPATH.

mini imports ResumableAgent from the agent file's directory, so that
directory goes on PYTHONPATH. The model's own commands inherit the same
environment, so a PYTHONPATH from the caller's `env=` or the sandbox image
has to survive.
"""

import os
import subprocess

import pytest
from inspect_swe._mini_swe_agent.mini_swe_agent import _unattended_exec
from inspect_swe._mini_swe_agent.setup import RESUMABLE_AGENT_PATH

AGENT_DIR = RESUMABLE_AGENT_PATH.rsplit("/", 1)[0]
PRINT_PYTHONPATH = ["python3", "-c", "import os; print(os.environ['PYTHONPATH'])"]


def _pythonpath_seen(env: dict[str, str], sandbox_env: dict[str, str]) -> str:
    # The sandbox's own environment (from its image) plus the exec env on top,
    # as `docker exec --env` applies it.
    cmd, run_env = _unattended_exec(PRINT_PYTHONPATH, env)
    base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        cmd,
        env=base | sandbox_env | run_env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.mark.parametrize(
    "env, sandbox_env, expected",
    [
        ({}, {}, AGENT_DIR),
        ({}, {"PYTHONPATH": "/opt/image"}, f"{AGENT_DIR}:/opt/image"),
        ({"PYTHONPATH": "/opt/caller"}, {}, f"{AGENT_DIR}:/opt/caller"),
    ],
)
def test_unattended_mini_keeps_pythonpath(
    env: dict[str, str], sandbox_env: dict[str, str], expected: str
) -> None:
    assert _pythonpath_seen(env, sandbox_env) == expected

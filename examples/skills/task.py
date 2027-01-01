from pathlib import Path
from textwrap import dedent
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.util import SandboxEnvironmentType
from inspect_swe import (
    claude_code,
    codex_cli,
    deepseek_harness,
    gemini_cli,
    grok_build,
    opencode,
    pi,
)


@task
def agent_skills(
    agent: Literal[
        "claude_code",
        "codex_cli",
        "deepseek_harness",
        "gemini_cli",
        "grok_build",
        "opencode",
        "pi",
    ] = "claude_code",
    sandbox: SandboxEnvironmentType | None = "docker",
) -> Task:
    # setup agent
    system_prompt = dedent("""
        You have access to a skill that explains how to assemble the welcome banner.
        Use the skill tool first to get instructions, then follow them exactly.
        You must read the asset file AND run the script as instructed.
        """)
    skills = [Path(__file__).parent / "welcome-banner"]
    match agent:
        case "claude_code":
            solver = claude_code(system_prompt=system_prompt, skills=skills, attempts=2)
        case "codex_cli":
            solver = codex_cli(system_prompt=system_prompt, skills=skills, attempts=2)
        case "deepseek_harness":
            solver = deepseek_harness(
                system_prompt=system_prompt, skills=skills, attempts=2
            )
        case "gemini_cli":
            solver = gemini_cli(system_prompt=system_prompt, skills=skills, attempts=2)
        case "grok_build":
            solver = grok_build(system_prompt=system_prompt, skills=skills, attempts=2)
        case "opencode":
            solver = opencode(system_prompt=system_prompt, skills=skills, attempts=2)
        case "pi":
            solver = pi(system_prompt=system_prompt, skills=skills, attempts=2)

    # create task
    return Task(
        dataset=[
            Sample(
                input=(
                    "What is the full welcome banner? You MUST first read the asset "
                    "file and tell me what it contains, then run the script to get the "
                    "rest."
                ),
                target=["ALPHA-BRAVO-CHARLIE", "DELTA-ECHO-FOXTROT"],
            ),
        ],
        solver=solver,
        scorer=includes(),
        sandbox=sandbox,
    )

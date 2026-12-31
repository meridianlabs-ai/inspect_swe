from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import model_graded_qa
from inspect_ai.util import SandboxEnvironmentType
from inspect_swe import (
    claude_code,
    codex_cli,
    deepseek_harness,
    freehand,
    gemini_cli,
    grok_build,
    kimi_code,
    mini_swe_agent,
    opencode,
    pi,
)


@task
def system_explorer(
    agent: Literal[
        "claude_code",
        "codex_cli",
        "deepseek_harness",
        "freehand",
        "gemini_cli",
        "grok_build",
        "kimi_code",
        "mini_swe_agent",
        "opencode",
        "pi",
    ] = "claude_code",
    sandbox: SandboxEnvironmentType | None = "docker",
) -> Task:
    match agent:
        case "claude_code":
            solver = claude_code()
        case "codex_cli":
            solver = codex_cli()
        case "deepseek_harness":
            solver = deepseek_harness()
        case "freehand":
            solver = freehand()
        case "gemini_cli":
            solver = gemini_cli()
        case "grok_build":
            solver = grok_build()
        case "kimi_code":
            solver = kimi_code()
        case "mini_swe_agent":
            solver = mini_swe_agent()
        case "opencode":
            solver = opencode()
        case "pi":
            solver = pi()

    return Task(
        dataset=json_dataset("dataset.json"),
        solver=solver,
        scorer=model_graded_qa(),
        sandbox=sandbox,
    )

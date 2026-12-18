"""claude_code keeps the task prompt and the system prompts off Claude Code's argv.

They were arguments of the `claude` process, so `pkill -f` with a pattern that
occurs in them killed Claude Code and the sample failed with `Error executing
claude code agent -15`. The task prompt now goes on stdin and the system prompts
in files. mockllm answers, so the tests need a sandbox but no model API.
"""

from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.log import resolve_sample_attachments
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import match
from inspect_swe import claude_code

from tests.conftest import assert_eval_completed, skip_if_no_docker

# characters a shell or an argv parser could alter, and a leading dash
PROMPT = '-x "quoted" $HOME `tick` ünïcødé: restart the zebra-service worker.'

DONE = ModelOutput.from_content("mockllm/model", "Done.")


def _bash(command: str) -> ModelOutput:
    return ModelOutput.for_tool_call("mockllm/model", "Bash", {"command": command})


@pytest.mark.slow
@skip_if_no_docker
def test_claude_code_survives_a_script_that_pkills_a_word_from_its_prompt() -> None:
    # `zebra-%s` keeps the pattern out of the argv of the shell that runs this
    restart = (
        "printf 'pkill -f zebra-%s\\n' service > /tmp/restart.sh; sh /tmp/restart.sh"
    )
    task = Task(
        dataset=[Sample(input=PROMPT)],
        solver=claude_code(model_config="claude-sonnet-4-5"),
        sandbox="docker",
    )

    log = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=[_bash(restart), DONE, DONE]),
        time_limit=300,
    )[0]

    assert_eval_completed(log)


@pytest.mark.slow
@skip_if_no_docker
@pytest.mark.parametrize(
    "system_prompt_arg", ["system_prompt", "replace_system_prompt"]
)
def test_claude_code_keeps_prompts_off_argv_on_first_and_resumed_launch(
    system_prompt_arg: str,
) -> None:
    count_on_argv = (
        "echo ZEBRAS=$(ps -eo args | grep -c zebr[a])"
        " REPLACED=$(ps -eo args | grep -q -- --system-prompt-fil[e] && echo yes || echo no)"
        " FILES=$(ls /tmp | grep -c system-prompt-file)"
    )
    agent_args: dict[str, Any] = {system_prompt_arg: "Caller prompt: zebra-caller."}
    task = Task(
        dataset=[
            Sample(
                input=[
                    ChatMessageSystem(content="Task prompt: zebra-task."),
                    ChatMessageUser(content=PROMPT),
                ],
                target="unreachable",
            )
        ],
        solver=claude_code(model_config="claude-sonnet-4-5", attempts=2, **agent_args),
        scorer=match(),
        sandbox="docker",
    )

    log = eval(
        task,
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                _bash(count_on_argv),
                DONE,
                _bash(count_on_argv),
                DONE,
                DONE,
                DONE,
            ],
        ),
        time_limit=300,
    )[0]

    sample = resolve_sample_attachments(assert_eval_completed(log)[0])
    calls = [event for event in sample.events if event.event == "model"]
    last = calls[-1].input
    counts = [
        " ".join(m.text.split()[:3]) for m in last if isinstance(m, ChatMessageTool)
    ]
    replaced = "yes" if system_prompt_arg == "replace_system_prompt" else "no"
    # the first launch's files are deleted, and appended text is not sent again
    files = [2, 1] if replaced == "yes" else [1, 0]
    assert counts == [f"ZEBRAS=0 REPLACED={replaced} FILES={n}" for n in files]
    for call in calls:
        system = "\n".join(m.text for m in call.input if m.role == "system")
        assert system.count("zebra-task") == 1
        assert system.count("zebra-caller") == 1
    users = [m.text for m in last if isinstance(m, ChatMessageUser)]
    assert any(PROMPT in text for text in users)
    assert any("incorrect" in text for text in users)

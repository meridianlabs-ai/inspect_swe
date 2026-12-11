"""Freehand edits of the task message, end to end in docker with a scripted model.

Freehand lets the model rewrite its own transcript.json. An edit that removes or
rewrites the task message breaks the bridge's tracking of the main thread
(it matches requests by the conversation's opening messages), so without
`follow_main_thread` the sample ends on a stale tool-call turn instead of the
model's final answer. No API key is needed: mockllm scripts the model.
"""

from typing import Literal

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import run
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_swe import freehand

from tests.conftest import skip_if_no_docker

EDITS = {
    "remove": "d['items']=d['items'][1:]",
    "rewrite": "d['items'][0]['content'][0]['text']='(summarized) write hi to x.txt'",
}


def bash(command: str) -> ModelOutput:
    return ModelOutput.for_tool_call(
        "mockllm/model", "bash", {"command": command, "description": "Run it"}
    )


def edit_command(edit: str) -> str:
    return (
        'python3 -c "import json,os;'
        "p=os.environ['FREEHAND_SESSION']+'/transcript.json';"
        f"d=json.load(open(p));{edit};json.dump(d,open(p,'w'))\""
    )


@solver
def two_turns() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        agent = freehand()
        agent_state = await run(agent, state.messages)
        state.metadata["first_turn_output"] = agent_state.output.completion
        agent_state.messages.append(ChatMessageUser(content="And now?"))
        agent_state = await run(agent, agent_state)
        state.messages = agent_state.messages
        state.output = agent_state.output
        return state

    return solve


@pytest.mark.slow
@skip_if_no_docker
@pytest.mark.parametrize("case", ["remove", "rewrite"])
def test_task_message_edit_keeps_final_answer(
    case: Literal["remove", "rewrite"],
) -> None:
    outputs = [
        bash("echo hi > x.txt"),
        bash(edit_command(EDITS[case])),
        ModelOutput.from_content("mockllm/model", "DONE: first turn"),
        ModelOutput.from_content("mockllm/model", "DONE: second turn"),
    ]
    log = eval(
        Task(
            dataset=[Sample(input='Write "hi" to x.txt.')],
            solver=two_turns(),
            sandbox="docker",
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        display="none",
    )[0]
    assert log.status == "success", log.error
    assert log.samples
    sample = log.samples[0]
    # the bridge loses track of the edited thread within the run that made the
    # edit; a later turn's fresh bridge picks it up again
    assert sample.metadata["first_turn_output"] == "DONE: first turn"
    assert sample.output.completion == "DONE: second turn"

    texts = [(m.role, m.text) for m in sample.messages]
    assert ("assistant", "DONE: first turn") in texts
    assert texts[-2:] == [("user", "And now?"), ("assistant", "DONE: second turn")]
    task_messages = [t for r, t in texts if r == "user" and "x.txt" in t]
    # the state is the conversation the model saw after its edit
    if case == "remove":
        assert task_messages == []
    else:
        assert task_messages == ["(summarized) write hi to x.txt"]

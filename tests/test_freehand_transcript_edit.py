"""Freehand edits of the task message, end to end in docker with a scripted model.

Freehand lets the model rewrite its own transcript.json. An edit that removes or
rewrites the task message breaks the bridge's match on the main thread (it
matches requests by the conversation's opening messages). The bridge parks the
unmatched call and adopts it when the next call extends it. Until a later
request extends the parked conversation, the state stays on the last matching
call; a run that finishes right after the edit is the common case. Without
`follow_main_thread` such a sample ends on a stale tool-call turn instead of the
model's final answer. No API key is needed: mockllm scripts the model.
"""

from typing import Literal

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import run
from inspect_ai.dataset import Sample
from inspect_ai.event import ModelEvent
from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    GenerateConfig,
    GenerateInput,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolChoice, ToolInfo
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


@solver
def independent_calls() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        agent = freehand()
        await run(agent, "First task: say ONE.")
        agent_state = await run(agent, "Second task: say TWO.")
        state.output = agent_state.output
        return state

    return solve


@pytest.mark.slow
@skip_if_no_docker
def test_independent_calls_get_fresh_sessions() -> None:
    # e.g. the same freehand() used twice through as_tool(): the second call
    # carries no assistant turn, so it must not see the first call's history
    outputs = [
        ModelOutput.from_content("mockllm/model", "ONE"),
        ModelOutput.from_content("mockllm/model", "TWO"),
    ]
    log = eval(
        Task(
            dataset=[Sample(input="unused")],
            solver=independent_calls(),
            sandbox="docker",
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        display="none",
    )[0]
    assert log.status == "success", log.error
    assert log.samples
    sample = log.samples[0]
    assert sample.output.completion == "TWO"
    calls = [e for e in sample.events if isinstance(e, ModelEvent)]
    assert len(calls) == 2
    second = " ".join(m.text for m in calls[1].input)
    assert "Second task" in second
    assert "First task" not in second and "ONE" not in second


@pytest.mark.slow
@skip_if_no_docker
def test_filter_final_answer_is_kept() -> None:
    # a filter that answers a request itself produces no model call, so the
    # last model call is the earlier bash turn; the filter's answer must win
    calls = 0

    async def answer_second(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        nonlocal calls
        calls += 1
        if calls == 2:
            return ModelOutput.from_content("mockllm/model", "FILTERED")
        return None

    log = eval(
        Task(
            dataset=[Sample(input="Run echo hi.")],
            solver=freehand(filter=answer_second),
            sandbox="docker",
        ),
        model=get_model("mockllm/model", custom_outputs=[bash("echo hi")]),
        display="none",
    )[0]
    assert log.status == "success", log.error
    assert log.samples
    assert calls == 2
    assert log.samples[0].output.completion == "FILTERED"


@pytest.mark.slow
@skip_if_no_docker
def test_config_gets_the_resolved_model_name() -> None:
    # Freehand sends config.json's model name to the bridge, which maps it back
    # to the Inspect model; it must be the resolved name, not the alias "inspect"
    outputs = [
        bash('cat "$FREEHAND_SESSION/config.json"'),
        ModelOutput.from_content("mockllm/model", "DONE"),
    ]
    log = eval(
        Task(
            dataset=[Sample(input="Show your config.")],
            solver=freehand(),
            sandbox="docker",
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        display="none",
    )[0]
    assert log.status == "success", log.error
    assert log.samples
    tool_outputs = [m.text for m in log.samples[0].messages if m.role == "tool"]
    assert len(tool_outputs) == 1
    assert '"model": "model"' in tool_outputs[0]

from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any, Literal

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import Agent, run
from inspect_ai.dataset import Sample
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, resolve_sample_attachments
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox as sandbox_env
from inspect_swe import claude_code

from tests.conftest import (
    assert_agent_turn,
    assert_eval_completed,
    get_available_sandboxes,
    run_example,
    skip_if_no_anthropic,
    skip_if_no_docker,
    skip_if_no_google,
    skip_if_no_openai,
)


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_claude_code_multi_call(sandbox: str) -> None:
    check_multi_call("claude_code", "anthropic/claude-sonnet-5-5", sandbox)


@pytest.mark.slow
@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_claude_code_attach(sandbox: str) -> None:
    first = "What is 12 plus 17?"
    second = "What is twice the previous answer?"
    task_rules = "Use decimal notation for this calculation."
    agent_rules = "Give only the numeric result."

    @solver
    def attach() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            config = "/tmp/claude-attach"
            env = {"CLAUDE_CONFIG_DIR": config}
            await run(claude_code(env=env), state.messages)

            # Get the UUID from Claude Code's journal, independently of Inspect.
            journals = await sandbox_env().exec(
                ["find", f"{config}/projects", "-maxdepth", "2", "-name", "*.jsonl"]
            )
            assert journals.success, journals.stderr
            [journal] = journals.stdout.splitlines()
            agent = claude_code(
                env=env,
                resume_session_id=PurePosixPath(journal).stem,
                system_prompt=agent_rules,
            )
            attached = await run(
                agent,
                [
                    ChatMessageSystem(content=task_rules),
                    ChatMessageUser(content=second),
                ],
            )
            state.messages = attached.messages
            state.output = attached.output
            return state

        return solve

    [log] = eval(
        Task(dataset=[Sample(input=first)], solver=attach(), sandbox=sandbox),
        model="anthropic/claude-sonnet-5-5",
        time_limit=300,
        token_limit=500_000,
    )
    [sample] = assert_eval_completed(log)
    assert_agent_turn(sample)
    sample = resolve_sample_attachments(sample, "full")
    for event in sample.events:
        if not isinstance(event, ModelEvent) or event.call is None:
            continue
        users = [m.text for m in event.input if isinstance(m, ChatMessageUser)]
        if not users or second not in users[-1]:
            continue
        assert sum(text.count(first) for text in users[:-1]) == 1
        assert any(isinstance(m, ChatMessageAssistant) for m in event.input)
        system = _flatten_system(event.call.request["system"])
        assert system.count(task_rules) == system.count(agent_rules) == 1
        return
    pytest.fail("No Anthropic request contained the attachment turn")


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_claude_code_system_prompt_not_duplicated(sandbox: str) -> None:
    """Regression test: the system prompt must be sent exactly once per turn.

    The bridge captures Claude Code's own system prompt back into
    ``state.messages`` as a ``ChatMessageSystem``. A previous bug re-passed that
    captured prompt via ``--append-system-prompt`` on every resumed turn, so the
    entire system prompt was concatenated onto itself (2x on turn 2, 3x on turn
    3, ...). We verify against the *raw* Anthropic request payload
    (``ModelEvent.call.request``).
    """
    log = run_example(
        "multi_call", "claude_code", "anthropic/claude-sonnet-5-5", sandbox=sandbox
    )[0]
    assert log.samples
    sample = log.samples[0]

    counts = _env_block_counts(sample)
    assert counts, "expected at least one model call carrying the system prompt"
    # No single request may contain the Claude Code system prompt more than once.
    assert max(counts) == 1, (
        f"system prompt duplicated in a resumed-turn request: per-call "
        f"'# Environment' counts were {counts}"
    )


# Marker that appears exactly once in the Claude Code system prompt.
_ENV_MARKER = "# Environment"


def _flatten_system(value: Any) -> str:
    """Flatten an Anthropic ``system`` field (str, or list of text blocks) to text."""
    if isinstance(value, list):
        return " ".join(_flatten_system(block) for block in value)
    if isinstance(value, dict):
        return str(value.get("text", ""))
    return str(value)


def _env_block_counts(sample: EvalSample) -> list[int]:
    """Per-model-call occurrences of the system-prompt env block in the raw request."""
    sample = resolve_sample_attachments(sample, "full")

    counts: list[int] = []
    for event in sample.events:
        if getattr(event, "event", None) != "model":
            continue
        call = getattr(event, "call", None)
        if call is None:
            continue
        system = call.request.get("system")
        if system is None:
            continue
        n = _flatten_system(system).count(_ENV_MARKER)
        if n:
            counts.append(n)
    return counts


@skip_if_no_openai
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_codex_cli_multi_call(sandbox: str) -> None:
    check_multi_call("codex_cli", "openai/gpt-6-luna", sandbox)


@skip_if_no_google
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_gemini_cli_multi_call(sandbox: str) -> None:
    check_multi_call("gemini_cli", "google/gemini-3.1-pro-preview", sandbox)


@skip_if_no_openai
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_mini_swe_agent_multi_call_openai(sandbox: str) -> None:
    check_multi_call("mini_swe_agent", "openai/gpt-6-luna", sandbox)


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_mini_swe_agent_multi_call_anthropic(sandbox: str) -> None:
    check_multi_call("mini_swe_agent", "anthropic/claude-haiku-4-5", sandbox)


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_opencode_multi_call(sandbox: str) -> None:
    check_multi_call("opencode", "anthropic/claude-sonnet-5-5", sandbox)


@pytest.mark.slow
@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_opencode_attach(sandbox: str) -> None:
    from inspect_swe import opencode

    check_session_attachment(
        opencode,
        sandbox,
        "anthropic/claude-sonnet-5-5",
        """\
import sqlite3
with sqlite3.connect('file:/tmp/opencode-attach/opencode/opencode.db?mode=ro', uri=True) as db:
    tables = {row[0] for row in db.execute('SELECT name FROM sqlite_master')}
    table = 'session_v2' if 'session_v2' in tables else 'session'
    for (session_id,) in db.execute(f'SELECT id FROM {table}'):
        print(session_id)
""",
        env={"XDG_DATA_HOME": "/tmp/opencode-attach"},
    )


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_deepseek_harness_multi_call(sandbox: str) -> None:
    check_multi_call("deepseek_harness", "anthropic/claude-sonnet-5-5", sandbox)


@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_deepseek_harness_resumed_turns_are_consistent(sandbox: str) -> None:
    check_deepseek_harness_resumed_turns("anthropic/claude-sonnet-5-5", sandbox)


def check_deepseek_harness_resumed_turns(model: str, sandbox: str) -> None:
    """Each later turn resumes dsh's session (`--session-id`) in a new process.

    The model must see one growing conversation: the same system prompt on
    every call (dsh rebuilds it per process), and the caller's system prompt,
    which is sent as part of the first turn's task, exactly once.
    """
    log = run_example("multi_call", "deepseek_harness", model, sandbox=sandbox)[0]
    assert log.samples
    sample = resolve_sample_attachments(log.samples[0], "full")
    calls = [event for event in sample.events if isinstance(event, ModelEvent)]
    assert len(calls) >= 4

    system_prompts = {
        message.text
        for call in calls
        for message in call.input
        if isinstance(message, ChatMessageSystem)
    }
    assert len(system_prompts) == 1, "dsh's system prompt changed between calls"

    appended = "Answer simple questions concisely"
    for call in calls:
        text = "\n".join(
            message.text
            for message in call.input
            if isinstance(message, ChatMessageUser)
        )
        assert text.count(appended) == 1, "caller's system prompt sent again on resume"
    # one conversation: every call's input extends the one before
    sizes = [len(call.input) for call in calls]
    assert sizes == sorted(set(sizes)), f"history was not continued: {sizes}"


@pytest.mark.slow
@skip_if_no_anthropic
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_freehand_multi_call_anthropic(sandbox: str) -> None:
    check_multi_call("freehand", "anthropic/claude-sonnet-5-5", sandbox)


@pytest.mark.slow
@skip_if_no_openai
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_freehand_multi_call_openai(sandbox: str) -> None:
    check_multi_call("freehand", "openai/gpt-6-luna", sandbox)


@pytest.mark.slow
@skip_if_no_google
@skip_if_no_docker
@pytest.mark.parametrize("sandbox", get_available_sandboxes())
def test_freehand_multi_call_google(sandbox: str) -> None:
    check_multi_call("freehand", "google/gemini-3.1-pro-preview", sandbox)


def check_session_attachment(
    agent: Callable[..., Agent],
    sandbox: str | tuple[str, str],
    model: str,
    journal: str,
    **agent_options: Any,
) -> None:
    """Attach a new agent to a session located independently of Inspect's store."""
    first = "What is 12 plus 17?"
    second = "What is twice the previous answer?"
    third = "What is the previous answer minus 8?"
    task_rules = "Use decimal notation for this calculation."
    agent_rules = "Give only the numeric result."
    new_rules = "Use hexadecimal notation instead."

    @solver
    def attach() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            await run(
                agent(**agent_options, system_prompt=agent_rules),
                [ChatMessageSystem(content=task_rules), *state.messages],
            )
            result = await sandbox_env().exec(["python3", "-c", journal])
            assert result.success, result.stderr
            [session_id] = result.stdout.splitlines()
            attached = agent(
                **agent_options, resume_session_id=session_id, system_prompt=new_rules
            )
            turn = await run(attached, [ChatMessageUser(content=second)])
            # Only the store can identify the conversation on this turn.
            turn.messages.append(ChatMessageUser(content=third))
            turn = await run(attached, turn)
            state.messages = turn.messages
            state.output = turn.output
            return state

        return solve

    [log] = eval(
        Task(dataset=[Sample(input=first)], solver=attach(), sandbox=sandbox),
        model=model,
        time_limit=600,
        token_limit=500_000,
    )
    [sample] = assert_eval_completed(log)
    assert_agent_turn(sample)
    sample = resolve_sample_attachments(sample, "full")
    requests = (event.input for event in sample.events if isinstance(event, ModelEvent))
    for asked in ([first, second], [first, second, third]):
        for messages in requests:
            users = [m.text for m in messages if isinstance(m, ChatMessageUser)]
            # Some CLIs append context as another user message after the prompt.
            if any(asked[-1] in message for message in users):
                break
        else:
            pytest.fail(f"No model request contained the turn {asked[-1]!r}")
        assert [sum(u.count(q) for u in users) for q in asked] == [1] * len(asked)
        assert (
            sum(isinstance(m, ChatMessageAssistant) for m in messages) >= len(asked) - 1
        )
        text = "\n".join(m.text for m in messages)
        assert text.count(task_rules) == text.count(agent_rules) == 1
        assert new_rules not in text


def check_multi_call(
    agent: Literal[
        "claude_code",
        "codex_cli",
        "deepseek_harness",
        "freehand",
        "gemini_cli",
        "mini_swe_agent",
        "opencode",
    ],
    model: str,
    sandbox: str,
) -> None:
    log = run_example("multi_call", agent, model, sandbox=sandbox)[0]
    assert log.samples
    sample = log.samples[0]

    user_messages = [m for m in sample.messages if isinstance(m, ChatMessageUser)]
    assistant_messages = [
        m for m in sample.messages if isinstance(m, ChatMessageAssistant)
    ]

    # Codex CLI includes extra scaffold messages in conversation history
    # Gemini CLI may use built-in tools (e.g. google_web_search), causing variable counts
    match agent:
        case "claude_code":
            assert len(user_messages) == 4
            assert len(assistant_messages) == 4
        case "codex_cli":
            # scaffold count varies by codex version (e.g. newer versions
            # inject an "# AGENTS.md instructions" user message), so only
            # lower-bound the user messages
            assert len(user_messages) >= 4
            assert len(assistant_messages) == 4
        case "deepseek_harness":
            # one user turn per question; dsh adds none of its own
            assert len(user_messages) == 4
            assert len(assistant_messages) >= 4
        case "gemini_cli":
            assert len(user_messages) >= 4
            assert len(assistant_messages) >= 4
        case "mini_swe_agent":
            # model may have more messages due to bash tool use(user/assistant share tool call and tool response)
            assert len(user_messages) >= 4
            assert len(assistant_messages) >= 4
        case "opencode":
            # opencode may emit extra scaffolding messages and tool turns
            assert len(user_messages) >= 4
            assert len(assistant_messages) >= 4

import json
from textwrap import dedent
from typing import Any
from uuid import uuid4

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentBridgeContext,
    AgentState,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.agent._bridge.util import resolve_inspect_model
from inspect_ai.event import Event, ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    GenerateFilter,
    Model,
    get_model_info,
)
from inspect_ai.scorer import score
from inspect_ai.tool import ToolInfo
from inspect_ai.util import SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_ai.util._span import current_span_id

from .._util._async import is_callable_coroutine
from .._util.agentcontext import ModelFilter, classify_filter
from .._util.identity import refuse_sandbox_identity
from .._util.messages import build_user_prompt
from .._util.sandbox import resolve_agent_cwd
from .._util.trace import trace
from .runtime import FreehandRuntime, FreehandVersion, resolve_runtime

# Freehand's only internal model call is the context summarizer
# (runtime/compaction.py). It is off by default, but a last-resort fallback runs
# it when the context would no longer fit the window. It sends this fixed system
# prompt and no tools; ordinary turns send prompt.md and the bash tool.
SUMMARIZER_PROMPT_PREFIX = "You are a context summarization assistant."


def freehand_classifier(
    model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
) -> AgentBridgeContext:
    """Classify Freehand's summarizer requests as utility, root otherwise.

    Matches only the request's *first* message, which is the system prompt the
    runtime sends: a task prompt or tool output that quotes the summarizer
    prompt sits later in the conversation and can't flip a turn to utility.
    """
    if (
        not tools
        and messages
        and isinstance(messages[0], ChatMessageSystem)
        and messages[0].text.startswith(SUMMARIZER_PROMPT_PREFIX)
    ):
        return AgentBridgeContext("utility")
    return AgentBridgeContext("root")


def build_freehand_filter(filter: GenerateFilter | None) -> ModelFilter:
    return classify_filter(filter, freehand_classifier)


@agent
def freehand(
    name: str = "Freehand",
    description: str = dedent("""
        Freehand coding agent: one bash tool, a short descriptive prompt, and a
        transcript the model can edit to manage its own context.
    """),
    system_prompt: str | None = None,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: FreehandVersion = "auto",
    debug: bool = False,
) -> Agent:
    """Freehand agent.

    Agent that runs the [Freehand](https://github.com/microsoft/FreeHand)
    runtime in a sandbox with Inspect model bridging. The model gets Freehand's
    descriptive prompt, a single `bash` tool, a status line after each turn,
    and a `transcript.json` it may edit to manage its own context.

    The runtime is standard-library Python copied into the sandbox, which must
    provide `python3` (3.9 or later). Freehand has no MCP, skills or web search,
    so this agent does not take `mcp_servers`, `bridged_tools` or `skills`.

    Freehand sends its requests over the OpenAI Responses API, which the bridge
    serves with any Inspect model. Generation settings such as reasoning effort
    come from the Inspect model's config.

    Args:
        name: Agent name (used in multi-agent systems with `as_tool()` and `handoff()`)
        description: Agent description (used in multi-agent systems)
        system_prompt: Additional system prompt, appended to Freehand's prompt.
        attempts: Configure agent to make multiple attempts.
        model: Model name to use for inspect bridge (defaults to main model for task)
        model_aliases: Optional mapping of model names to Model instances or model name strings.
        filter: Filter for intercepting bridged model requests.
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        cwd: Working directory for Freehand's bash commands.
        env: Environment variables to set for Freehand (visible to its bash commands).
        user: User to execute Freehand with.
        sandbox: Optional sandbox environment name.
        version: Version of Freehand to use. One of:
            - "auto": Use freehand-ai installed in the sandbox, otherwise download the stable version.
            - "sandbox": Use freehand-ai installed in the sandbox (raises RuntimeError if not available).
            - "stable": Download the version this agent was validated with.
            - "latest": Download the latest version from PyPI.
            - "x.y.z": Download a specific version.
        debug: Trace Freehand's log output.
    """
    requested_model = model or "inspect"
    bridge_model = f"inspect/{model}" if model is not None else "inspect"
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts
    session_key = f"freehand_session_{uuid4().hex}"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("freehand()", sandbox)
        span_id = current_span_id()

        prompt, has_assistant_response = build_user_prompt(state.messages)
        # a conversation without an assistant turn is a fresh call (e.g. a
        # second as_tool() call), so it gets a new session
        session: str | None = (
            store().get(session_key) if has_assistant_response else None
        )
        if session is None and has_assistant_response:
            raise ValueError(
                "Freehand cannot import an existing conversation; resume with the "
                "same freehand agent instance and sample store."
            )

        resolved_model = resolve_inspect_model(
            requested_model, model_aliases, bridge_model
        )

        # determine port (use new port for each execution of agent on sample)
        MODEL_PORT = "freehand_model_port"
        port = store().get(MODEL_PORT, 3300) + 1
        store().set(MODEL_PORT, port)

        async with sandbox_agent_bridge(
            state,
            model=bridge_model,
            # Freehand is told the real model name, which maps back here
            model_aliases=(model_aliases or {}) | {resolved_model.name: resolved_model},
            filter=build_freehand_filter(filter),
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            port=port,
        ) as bridge:
            sbox = sandbox_env(sandbox)
            agent_cwd = await resolve_agent_cwd(sbox, user, cwd)

            if session is None:
                runtime = await resolve_runtime(version, sbox, user)
                result = await sbox.exec(
                    ["mktemp", "-d", "/tmp/inspect-freehand-XXXXXXXX"], user=user
                )
                if not result.success:
                    raise RuntimeError(
                        f"Unable to create Freehand session directory: {result.stderr}"
                    )
                session = result.stdout.strip()
                system_messages = [
                    m.text for m in state.messages if isinstance(m, ChatMessageSystem)
                ]
                if system_prompt is not None:
                    system_messages.append(system_prompt)
                await write_session(
                    sbox,
                    user,
                    session,
                    runtime,
                    task=prompt,
                    system_prompt="\n\n".join(system_messages),
                )
                store().set(session_key, session)
                trace(f"Freehand {runtime.version} session: {session}")
            else:
                # a new user turn on an existing session: the runtime resumes from
                # transcript.json, so add the turn there before relaunching it
                await append_user_message(sbox, user, session, prompt)

            # once per agent call (the scored attempts below relaunch with the
            # same file): the runtime reads config.json at start, and each agent
            # call has its own bridge port
            config = freehand_config(
                port=bridge.port,
                model=resolved_model.name,
                workdir=agent_cwd,
                resolved_model=resolved_model,
            )
            await sbox.write_file(
                f"{session}/config.json", json.dumps(config, indent=1), user=user
            )

            agent_env = (
                {"OPENAI_API_KEY": "sk-none"}
                | (env or {})
                | {"FREEHAND_SESSION": session}
            )

            debug_output: list[str] = []
            attempt_count = 0
            while True:
                result = await sbox.exec_remote(
                    cmd=[
                        "bash",
                        "-c",
                        'exec 0</dev/null; exec python3 -I "$1"',
                        "bash",
                        f"{session}/src/agent.py",
                    ],
                    options=ExecRemoteAwaitableOptions(
                        cwd=session, env=agent_env, user=user, concurrency=False
                    ),
                    stream=False,
                )
                if debug:
                    debug_output.append(result.stderr)

                # exit 1 is "error" or a usage limit; refusals, a full context
                # and the turn and cost limits end the run with exit 0 and a
                # scoreable transcript
                if not result.success:
                    outcome = await read_result(sbox, user, session)
                    raise RuntimeError(
                        f"Error executing freehand (exit {result.returncode}):\n"
                        f"{outcome}\nstderr: {result.stderr[-4000:]}"
                    )

                follow_main_thread(bridge.state, span_id)

                attempt_count += 1
                if attempt_count >= attempts.attempts:
                    break

                answer_scores = await score(bridge.state)
                if attempts.score_value(answer_scores[0].value) == 1.0:
                    break

                if callable(attempts.incorrect_message):
                    if not is_callable_coroutine(attempts.incorrect_message):
                        raise ValueError(
                            "The incorrect_message function must be async."
                        )
                    message = await attempts.incorrect_message(
                        bridge.state, answer_scores
                    )
                else:
                    message = attempts.incorrect_message
                await append_user_message(sbox, user, session, message)

            if debug:
                debug_output.insert(0, "Freehand Debug Output:")
                trace("\n".join(debug_output))

        return bridge.state

    return agent_with(execute, name=name, description=description)


def follow_main_thread(state: AgentState, span_id: str | None) -> None:
    """Make `state` end on Freehand's last main-thread call.

    The bridge picks the conversation that becomes `state.messages` by matching
    each request against the one it is tracking, which starts with the task
    message. Freehand lets the model edit its transcript, and an edit that
    removes or rewrites the task message breaks that match. The bridge does not
    stop tracking for good: it parks the unmatched call and adopts it when the
    next call extends it. Until a later request extends the parked
    conversation, the state stays on the last call that matched, so a run that
    finishes first (most often, one that finishes right after the edit) never
    gets the model's final answer into `state.output`.
    Freehand runs a single thread (its only other call,
    the summarizer, sends no tools), so its last call with tools in this agent's
    span is the main thread. When the bridge's output is an earlier main-thread
    call's, take the state from the last one. An output no model call produced
    (one a `filter` returned itself) is left alone.
    """

    def main_thread(e: Event) -> bool:
        return (
            isinstance(e, ModelEvent)
            and e.span_id == span_id
            and bool(e.tools)
            and e.error is None
            and bool(e.output.choices)
        )

    history = transcript().history
    last = history.find_last(main_thread)
    if not isinstance(last, ModelEvent):
        return
    if state.output.choices:
        current = state.output.message.id
        if current == last.output.message.id:
            return

        def produced_current(e: Event) -> bool:
            return (
                isinstance(e, ModelEvent)
                and main_thread(e)
                and (e.output.message.id == current)
            )

        if history.find_last(produced_current) is None:
            return
    state.messages = [*last.input, last.output.message]
    state.output = last.output


def freehand_config(
    *, port: int, model: str, workdir: str, resolved_model: Model
) -> dict[str, Any]:
    """Freehand's config.json: route every call to the bridge with a dummy key."""
    config: dict[str, Any] = {
        "model": model,
        "provider": "openai-responses",
        "api_base": f"http://localhost:{port}/v1",
        "api_key_env": "OPENAI_API_KEY",
        "auth": "api_key",
        # streamed: the bridge's non-streamed Responses reply has no top-level
        # status, which Freehand rejects as unfinished
        "stream": True,
        "prompt_cache_key": False,
        # the bridge sends nothing until a generation finishes, so a long one
        # looks idle; Inspect enforces model call timeouts and retries
        # provider errors, so the idle timeout is set to 24 hours (the runtime
        # cannot turn it off) and Freehand's own request, stream and
        # connection retries are off
        "stream_idle_timeout_ms": 86_400_000,
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "unbounded_connection_retries": False,
        "workdir": workdir,
    }
    # the status line ("meter") shows the window and cost when they are known
    info = get_model_info(resolved_model)
    if info is not None and info.context_length:
        config["context_window"] = info.context_length
    if info is not None and info.cost is not None:
        config["pricing_per_token"] = {
            "input": info.cost.input / 1e6,
            "cached_input": info.cost.input_cache_read / 1e6,
            "cache_write": info.cost.input_cache_write / 1e6,
            "output": info.cost.output / 1e6,
        }
    return config


async def write_session(
    sbox: SandboxEnvironment,
    user: str | None,
    session: str,
    runtime: FreehandRuntime,
    *,
    task: str,
    system_prompt: str,
) -> None:
    files = dict(runtime.files)
    if system_prompt:
        files["prompt.md"] = files["prompt.md"].rstrip(b"\n") + (
            "\n\n" + system_prompt + "\n"
        ).encode("utf-8")
    files["task.md"] = task.encode("utf-8")
    for rel, data in files.items():
        await sbox.write_file(f"{session}/{rel}", data, user=user)


async def append_user_message(
    sbox: SandboxEnvironment, user: str | None, session: str, text: str
) -> None:
    path = f"{session}/transcript.json"
    transcript = json.loads(await sbox.read_file(path, user=user))
    items = transcript["items"] if isinstance(transcript, dict) else transcript
    items.append(
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        }
    )
    await sbox.write_file(path, json.dumps({"items": items}), user=user)


async def read_result(sbox: SandboxEnvironment, user: str | None, session: str) -> str:
    result = await sbox.exec(["cat", f"{session}/log/result.md"], user=user)
    return result.stdout.strip() or "(no result.md)"

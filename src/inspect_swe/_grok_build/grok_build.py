from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from logging import getLogger
from pathlib import Path
from textwrap import dedent
from typing import Any, Literal
from uuid import uuid4

from inspect_ai._util.logger import warn_once
from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentState,
    BridgedToolsSpec,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.agent._bridge.util import resolve_inspect_model
from inspect_ai.model import (
    ChatMessageSystem,
    GenerateFilter,
    Model,
    ModelOutput,
    get_model_info,
)
from inspect_ai.scorer import score
from inspect_ai.tool import (
    MCPServerConfig,
    MCPServerConfigHTTP,
    Skill,
    Tool,
    install_skills,
    read_skills,
)
from inspect_ai.util import OutputLimitExceededError, SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions

from .._util._async import is_callable_coroutine
from .._util.agentbinary import ensure_agent_binary_installed
from .._util.bridged_tools import resolve_bridged_tools
from .._util.identity import refuse_sandbox_identity
from .._util.mcp_ready import DEFAULT_MCP_READY_TIMEOUT, wait_for_mcp_endpoints
from .._util.messages import build_user_prompt
from .._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
)
from .._util.session import find_session_files, missing_session_error
from .._util.trace import trace
from .agentbinary import check_grok_version, grok_build_binary_source
from .agentcontext import grok_filter, is_internal_conversation
from .config import (
    bind_stdio_servers,
    check_mcp_server,
    check_mcp_server_name,
    check_mcp_server_names,
    grok_command,
    grok_config_toml,
    grok_environment,
    grok_policy_toml,
    grok_requirements_toml,
    grok_result_error,
    ignored_disallowed_tools,
)
from .dispatch import recognise_mcp_dispatcher
from .host_mcp import host_mcp_server, host_mcp_tools, is_host_side
from .spans import TitleSpans

logger = getLogger(__name__)

# Linux limits one argument to 128 KiB including its terminator, and the text is
# passed as "--rules=<text>".
_MAX_SYSTEM_PROMPT_BYTES = 128 * 1024 - len("--rules=") - 1

# Stop reasons the CLI may report as an error (it exits 1 on a truncated reply,
# without running a tool call in it or asking again) although the bridge recorded a
# complete, scoreable response.
_SCOREABLE_STOP_REASONS = ("content_filter", "max_tokens", "model_length")


@agent
def grok_build(
    name: str = "Grok Build",
    description: str = dedent("""
        SpaceXAI Grok Build terminal coding agent that reads and edits code, runs
        shell commands, searches files, and iterates based on feedback.
    """),
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    mcp_servers: Sequence[MCPServerConfig] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    mcp_ready_timeout: float = DEFAULT_MCP_READY_TIMEOUT,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    max_context_size: int | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    disallowed_tools: Sequence[str] | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    debug: bool = False,
) -> Agent:
    """Grok Build agent.

    Agent that uses [Grok Build](https://x.ai/cli) 2.x running in a sandbox with
    Inspect model bridging.

    Model calls use the Inspect bridge's OpenAI Chat Completions endpoint, not
    xAI credentials. The CLI's config, sessions and runtime are kept in a directory
    of their own, so `~/.grok` in the sandbox is neither read nor written.
    Sub-agents, workflows, goals, memory and web search are turned off.

    Use the `attempts` option to enable additional submissions if the initial
    submission(s) are incorrect (by default, no additional attempts are permitted).

    Args:
        name: Agent name (used in multi-agent systems with `as_tool()` and `handoff()`)
        description: Agent description
        system_prompt: Additional system prompt to append to the default system prompt.
        skills: Additional [skills](https://inspect.aisi.org.uk/tools-standard.html#sec-skill) to make available to the agent.
        mcp_servers: MCP servers to make available to the agent. An HTTP server
            with `headers` set (even to `{}`), or with a user, password, query
            string or fragment in its URL, is connected from the Inspect host. The others run in or are reached from the sandbox: each must
            expose all of its tools (`tools="all"`), and a stdio server with a
            credential in its `env` or `args` raises an error.
        bridged_tools: Host-side Inspect tools to expose to the agent via MCP.
            Each BridgedToolsSpec creates an MCP server; plain Tools are
            grouped into one MCP server named `tools`.
        mcp_ready_timeout: Seconds to wait for bridged MCP endpoints to serve
            tools before the agent launch errors.
        attempts: Configure agent to make multiple attempts
        model: Model name to use for inspect bridge (defaults to main model for task)
        max_context_size: Context window to configure for Grok Build, which
            compacts the conversation as it fills. Defaults to the model's context
            length from Inspect model metadata; required when that metadata is
            unavailable.
        model_aliases: Optional mapping of model names to Model instances or model name strings.
        filter: Filter for intercepting bridged model requests
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        disallowed_tools: Built-in tools to remove, by the name shown to the model
            (e.g. `"Shell"`) or Grok Build's internal id. A name that removes
            nothing raises an error when the first run ends.
        cwd: Working directory to run Grok Build within
        env: Environment variables to set for Grok Build. These are visible to the
            agent. The variables that isolate its config cannot be overridden.
        user: User to execute Grok Build with
        sandbox: Optional sandbox environment name
        version: Version of Grok Build to use (2.0.0 or later). One of:
            - "auto": Use any available version in sandbox, otherwise download latest
            - "sandbox": Use sandbox version (raises RuntimeError if not available)
            - "stable"/"latest": Download and use the latest version
            - "x.x.x": Download and use a specific version
        debug: Trace all debug output.
    """
    # validate and resolve once, so bad input fails at construction
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts
    if attempts.attempts < 1:
        raise ValueError("attempts must be at least 1")
    if max_context_size is not None and max_context_size <= 0:
        raise ValueError("max_context_size must be positive")
    if version not in ("auto", "sandbox", "stable", "latest"):
        check_grok_version(version)
    resolved_skills = read_skills(skills) if skills is not None else None
    bridged_tools_specs = resolve_bridged_tools(bridged_tools)
    for spec in bridged_tools_specs or []:
        check_mcp_server_name(spec.name)
    # a server that carries a credential is connected from the host, since the
    # agent's tools can read anything given to the CLI
    sandbox_mcp_servers = [s for s in mcp_servers or [] if not is_host_side(s)]
    for server in mcp_servers or []:
        check_mcp_server_name(server.name)
    for server in sandbox_mcp_servers:
        check_mcp_server(server)
    check_mcp_server_names(
        [server.name for server in mcp_servers or []]
        + [spec.name for spec in bridged_tools_specs or []]
    )
    host_mcp_servers = [
        host_mcp_server(s)
        for s in mcp_servers or []
        if isinstance(s, MCPServerConfigHTTP) and is_host_side(s)
    ]

    # resolve the name Grok Build sends and the bridge fallback independently: the
    # bridge matches aliases against the raw requested name before stripping
    # the inspect/ prefix from its fallback.
    requested_model = model or "inspect"
    bridge_model = f"inspect/{model}" if model is not None else "inspect"
    session_key = f"grok_build_session_{uuid4().hex}"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("grok_build()", sandbox)

        prompt, has_assistant_response = build_user_prompt(state.messages)
        session: dict[str, Any] | None = store().get(session_key)
        if session is None and has_assistant_response:
            raise ValueError(
                "Grok Build cannot import an existing conversation; resume with the "
                "same grok_build() agent instance and sample store."
            )

        resolved_model = resolve_inspect_model(
            requested_model, model_aliases, bridge_model
        )
        context_window = _resolve_context_window(resolved_model, max_context_size)

        sbox = sandbox_env(sandbox)
        agent_cwd = await resolve_agent_cwd(sbox, user, cwd)

        # Each agent instance has its own config and session, and continues only
        # its most recent conversation.
        resume = session is not None and has_assistant_response
        if session is None or not has_assistant_response:
            system_messages = [
                m.text for m in state.messages if isinstance(m, ChatMessageSystem)
            ]
            if system_prompt is not None:
                system_messages.append(system_prompt)
            session = {
                "id": str(uuid4()),
                "directory": await _create_session_directory(sbox, user),
                "system_prompt": _check_system_prompt("\n\n".join(system_messages)),
                "skills_directory": await _install_skills(resolved_skills, sbox, user),
            }
            store().set(session_key, session)
        directory: str = session["directory"]

        # the tracked output when the main thread last asked for a response
        previous_output = state.output

        def on_main_request() -> None:
            nonlocal previous_output
            previous_output = bridge.state.output
            keep_conversation()

        async with (
            _own_conversation(state) as keep_conversation,
            TitleSpans() as title_spans,
            host_mcp_tools(host_mcp_servers, "grok_build") as host_specs,
            sandbox_agent_bridge(
                state,
                model=bridge_model,
                # The CLI asks for every model by this one name, so it must reach
                # the resolved model even if the caller has an alias spelled alike.
                model_aliases=(model_aliases or {})
                | {resolved_model.name: resolved_model},
                filter=grok_filter(filter, on_main_request, title_spans),
                model_event_sink=title_spans,
                sandbox=sandbox,
                retry_refusals=retry_refusals,
                port=next_bridge_port(sbox),
                bridged_tools=[*(bridged_tools_specs or []), *host_specs] or None,
                web_search=False,
            ) as bridge,
        ):
            recognise_mcp_dispatcher(bridge)

            agent_env = grok_environment(directory=directory, env=env)

            async def installed_version(binary: str) -> str:
                return await _installed_version(sbox, binary, agent_env, user)

            grok_binary = await ensure_agent_binary_installed(
                grok_build_binary_source(),
                version,
                user,
                sbox,
                sandbox_version=installed_version,
            )

            bridged_endpoints = [
                config
                for config in bridge.mcp_server_configs
                if isinstance(config, MCPServerConfigHTTP)
            ]

            for attempt in range(attempts.attempts):
                if bridged_endpoints:
                    await wait_for_mcp_endpoints(
                        bridged_endpoints,
                        bridge,
                        sandbox=sandbox,
                        timeout=mcp_ready_timeout,
                        required=True,
                    )

                # Written again for each attempt, since the agent can edit them, and
                # with a new token, since it can read them.
                launch_servers = bind_stdio_servers(
                    [*sandbox_mcp_servers, *bridge.mcp_server_configs]
                )
                requirements = grok_requirements_toml(launch_servers)
                requirements_file = f"{directory}/home/requirements.toml"
                for path, contents in {
                    f"{directory}/home/config.toml": grok_config_toml(
                        port=bridge.port,
                        model=resolved_model.name,
                        context_window=context_window,
                        mcp_servers=launch_servers,
                        skills_dir=session["skills_directory"],
                    ),
                    f"{directory}/home/managed_config.toml": grok_policy_toml(
                        launch_servers
                    ),
                    requirements_file: requirements,
                }.items():
                    await sbox.write_file(path, contents, user=user)

                # a file avoids argv limits and passes the prompt unescaped
                prompt_file = f"{directory}/prompt.txt"
                await sbox.write_file(prompt_file, prompt, user=user)
                resuming = resume or attempt > 0
                if resuming:
                    await _require_session(sbox, directory, session["id"], user)
                cmd = grok_command(
                    binary=grok_binary,
                    prompt_file=prompt_file,
                    session_id=session["id"],
                    resume=resuming,
                    system_prompt=session["system_prompt"],
                    disallowed_tools=disallowed_tools or (),
                )

                check_agent_launch_limits()
                previous_output = bridge.state.output
                result = await sbox.exec_remote(
                    cmd=["bash", "-c", 'exec 0</dev/null; "$@"', "bash", *cmd],
                    options=ExecRemoteAwaitableOptions(
                        cwd=agent_cwd, env=agent_env, user=user, concurrency=False
                    ),
                    stream=False,
                )
                title_spans.reset()
                if debug:
                    trace(f"Grok Build Debug Output:\n{result.stdout}\n{result.stderr}")

                ignored = ignored_disallowed_tools(result.stderr)
                if ignored:
                    raise ValueError(
                        "Grok Build has no tool to remove for these disallowed_tools "
                        f"entries: {', '.join(ignored)}"
                    )
                error = grok_result_error(result.stdout, session["id"])
                scoreable = (error is None or error.reported) and _has_scoreable_output(
                    bridge.state, previous_output
                )
                if (not result.success or error) and not scoreable:
                    detail = (
                        (error and error.message)
                        or result.stderr
                        or result.stdout
                        or "No output"
                    )
                    raise RuntimeError(
                        f"Error executing Grok Build agent {result.returncode}: "
                        f"{detail[:2000]}"
                    )

                await _check_requirements_kept(
                    sbox, requirements_file, requirements, user
                )

                if attempt + 1 >= attempts.attempts:
                    break
                answer_scores = await score(bridge.state)
                if attempts.score_value(answer_scores[0].value) == 1.0:
                    break
                if callable(attempts.incorrect_message):
                    if not is_callable_coroutine(attempts.incorrect_message):
                        raise ValueError(
                            "The incorrect_message function must be async."
                        )
                    prompt = await attempts.incorrect_message(
                        bridge.state, answer_scores
                    )
                else:
                    prompt = attempts.incorrect_message

        return bridge.state

    return agent_with(execute, name=name, description=description)


def _resolve_context_window(model: Model, max_context_size: int | None) -> int:
    if max_context_size is not None:
        return max_context_size
    model_info = get_model_info(model)
    if model_info is None or not model_info.context_length:
        raise ValueError(
            f"Context length metadata is unavailable for model {model.name!r}; "
            "pass max_context_size to grok_build()."
        )
    return model_info.context_length


def _check_system_prompt(system_prompt: str) -> str:
    size = len(system_prompt.encode())
    if size > _MAX_SYSTEM_PROMPT_BYTES:
        raise ValueError(
            f"The system prompt for grok_build() is {size} bytes; Grok Build takes "
            f"it as a command line argument of at most {_MAX_SYSTEM_PROMPT_BYTES} "
            "bytes."
        )
    return system_prompt


async def _create_session_directory(
    sandbox: SandboxEnvironment, user: str | None
) -> str:
    # mktemp makes the directory private to the user
    result = await sandbox.exec(
        [
            "sh",
            "-c",
            'd=$(mktemp -d /tmp/inspect-grok-build-XXXXXXXX) && mkdir "$d/home" && echo "$d"',
        ],
        user=user,
    )
    if not result.success:
        raise RuntimeError(f"Unable to create Grok Build directory: {result.stderr}")
    return result.stdout.strip()


async def _install_skills(
    skills: list[Skill] | None, sandbox: SandboxEnvironment, user: str | None
) -> str | None:
    """Install `skills` for one session, returning their directory.

    `install_skills` writes as the sandbox's default user, who may have no access
    to the private directory `_create_session_directory` makes for `user`.
    """
    if skills is None:
        return None
    result = await sandbox.exec(
        [
            "sh",
            "-c",
            'd=$(mktemp -d /tmp/inspect-grok-skills-XXXXXXXX) && chmod 755 "$d" && echo "$d"',
        ]
    )
    if not result.success:
        raise RuntimeError(f"Unable to create skills directory: {result.stderr}")
    directory = result.stdout.strip()
    await install_skills(skills, sandbox, user, directory)
    return directory


async def _installed_version(
    sandbox: SandboxEnvironment, binary: str, env: dict[str, str], user: str | None
) -> str:
    """The version of a CLI that was already in the sandbox, refusing a 1.x one."""
    result = await sandbox.exec([binary, "--version"], env=env, user=user)
    fields = result.stdout.split()
    if not result.success or len(fields) < 2 or fields[0] != "grok":
        raise RuntimeError(
            f"Unable to run Grok Build at {binary}: {result.stderr or result.stdout}"
        )
    check_grok_version(fields[1])
    return fields[1]


async def _require_session(
    sandbox: SandboxEnvironment, directory: str, session_id: str, user: str | None
) -> None:
    found = await find_session_files(
        sandbox,
        "Grok Build",
        f"{directory}/home/agent-host/sessions",
        # each session is a directory
        ["-mindepth", "1", "-maxdepth", "1", "-name", session_id, "-print", "-quit"],
        user,
    )
    if not found:
        raise missing_session_error("Grok Build", session_id)


async def _check_requirements_kept(
    sandbox: SandboxEnvironment, path: str, expected: str, user: str | None
) -> None:
    """Warn if the file that keeps project MCP servers and hooks off was changed.

    A release that treats the file differently would otherwise go unnoticed (see
    `GROK_MANAGED_CONFIG` in config.py).
    """
    try:
        kept = await sandbox.read_file(path, user=user) == expected
    except (
        FileNotFoundError,
        IsADirectoryError,
        PermissionError,
        UnicodeDecodeError,
        OutputLimitExceededError,
    ):
        kept = False
    if not kept:
        warn_once(
            logger,
            "Grok Build's requirements.toml was changed or removed during a run, so "
            "MCP servers and hooks from the project may have started.",
        )


@asynccontextmanager
async def _own_conversation(
    state: AgentState,
) -> AsyncIterator[Callable[[], None]]:
    """Don't leave one of the CLI's internal calls behind as the conversation.

    The bridge tracks the title call until the agent's first response, so a limit
    or an error before then would leave the title as the sample's messages and
    output. Yields a function that records the conversation to go back to.
    """
    kept = (list(state.messages), state.output)

    def keep() -> None:
        nonlocal kept
        if not is_internal_conversation(state.messages):
            kept = (list(state.messages), state.output)

    try:
        yield keep
    finally:
        if is_internal_conversation(state.messages):
            state.messages, state.output = kept


def _has_scoreable_output(state: AgentState, previous: ModelOutput) -> bool:
    """Whether the main thread's last request got a response that ends the turn."""
    output = state.output
    return (
        output is not previous
        and not is_internal_conversation(state.messages)
        and not output.empty
        and output.stop_reason in _SCOREABLE_STOP_REASONS
    )

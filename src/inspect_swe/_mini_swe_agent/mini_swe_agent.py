import posixpath
import shlex
from textwrap import dedent
from typing import Literal
from uuid import uuid4

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentState,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.model import (
    CompactionStrategy,
    GenerateFilter,
    Model,
    ModelName,
    get_model,
)
from inspect_ai.scorer import score
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util import store
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions

from .._util._async import is_callable_coroutine
from .._util.agentcontext import ModelFilter, classify_filter, static_root_classifier
from .._util.agentwheel import AgentWheelSource, ensure_agent_wheel_installed
from .._util.centaur import CentaurOptions, run_centaur
from .._util.identity import refuse_sandbox_identity
from .._util.messages import build_user_prompt, system_texts
from .._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
)
from .._util.session import (
    missing_session_error,
    owned_session_id,
    validate_resume_session_id,
)
from .._util.trace import trace
from .setup import (
    RESUMABLE_AGENT_PATH,
    SYSTEM_PROMPT_ENV,
    TASK_PYTHONPATH_ENV,
    install_resumable_agent,
    validate_version,
)

# mini-swe-agent wheel source configuration (v2.x)
MINI_SWE_AGENT_SOURCE = AgentWheelSource(
    agent="mini-swe-agent",
    package="mini-swe-agent",
    binary="mini",  # CLI entrypoint
    default_version="2.2.3",
)


def build_mini_swe_filter(filter: GenerateFilter | None) -> ModelFilter:
    """mini-swe-agent bridge filter: static root agent context."""
    return classify_filter(filter, static_root_classifier)


@agent
def mini_swe_agent(
    name: str = "mini-swe-agent",
    description: str = dedent("""
       Minimal AI agent that solves software engineering tasks using bash commands.
       100 lines of Python, radically simple, scores >74% on SWE-bench verified.
    """),
    system_prompt: str | None = None,
    centaur: bool | CentaurOptions = False,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    compaction: CompactionStrategy | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["stable", "sandbox", "latest"] | str = "stable",
    debug: bool | None = None,
    resume_session_id: str | None = None,
) -> Agent:
    """mini-swe-agent agent.

    Agent that uses [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)
    running in a sandbox. Mini-swe-agent is a minimal 100-line agent that solves
    GitHub issues using only bash commands.

    The agent can either use a version of mini-swe-agent installed in the sandbox,
    or can download and install it via pip (see docs on `version` option below).

    Use `attempts` to enable additional submissions if initial submission(s)
    are incorrect (by default, no additional attempts are permitted).

    This agent does not handle compaction natively. Use `compaction` to specify a compaction strategy.

    Args:
        name: Agent name (used in multi-agent systems with `as_tool()` and `handoff()`)
        description: Agent description (used in multi-agent systems)
        system_prompt: Additional instructions appended after the task's system
            messages in mini-swe-agent's system template when starting a new
            headless session.
        centaur: Run in 'centaur' mode, which makes mini-swe-agent available
            to an Inspect `human_cli()` agent rather than running it unattended.
        attempts: Configure agent to make multiple attempts.
        model: Model name to use (defaults to main model for task).
        model_aliases: Optional mapping of model names to Model instances or model name
            strings. Allows using custom Model implementations (e.g., wrapped Agents)
            instead of standard models. When a model name in the mapping is referenced,
            the corresponding Model/string is used.
        filter: Filter for intercepting bridged model requests.
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        compaction: Compaction strategy for managing context window overflow.
        cwd: Working directory to run mini-swe-agent within.
        env: Environment variables to set for mini-swe-agent.
        user: User to execute mini-swe-agent with.
        sandbox: Optional sandbox environment name.
        version: Version of mini-swe-agent to use. One of:
            - "stable": Download and install the default pinned version.
            - "sandbox": Use version in sandbox (raises RuntimeError if not available)
            - "latest": Download and install latest version from PyPI.
            - "x.x.x": Install and use a specific version.
        debug: Trace all debug output.
        resume_session_id: Native session ID to resume on the first headless
            call. For mini-swe-agent, use the trajectory UUID.
    """
    # validate version before anything else
    validate_version(version)

    # resolve centaur
    if centaur is True:
        centaur = CentaurOptions()
    resume_session_id = validate_resume_session_id(
        resume_session_id, headless=not centaur
    )

    # resolve models
    inspect_model = f"inspect/{model}" if model is not None else "inspect"

    # resolve attempts
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts
    session_key = f"mini_swe_agent_session_id_{uuid4().hex}"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("mini_swe_agent()", sandbox)
        if not centaur:
            check_agent_launch_limits()
        sbox = sandbox_env(sandbox)

        if not centaur:
            prompt, has_assistant_response = build_user_prompt(state.messages)
            requested_session_id = (
                resume_session_id if store().get(session_key) is None else None
            )
            session_id = owned_session_id(
                session_key, has_assistant_response, requested_session_id
            )
            if session_id is None and has_assistant_response:
                raise missing_session_error("mini-swe-agent")
            resuming = session_id is not None
            session_id = session_id or str(uuid4())
            trajectory_path = f"/var/tmp/.mini-swe-trajectory-{session_id}.json"

            async def require_trajectory() -> None:
                result = await sbox.exec(["test", "-f", trajectory_path], user=user)
                if not result.success:
                    raise missing_session_error("mini-swe-agent", session_id)

            if resuming:
                await require_trajectory()

        # determine port (shared across all agent types in the sandbox)
        port = next_bridge_port(sbox)

        bridge_model = get_model(model)
        inspect_aliases: dict[str, str | Model] = {inspect_model: bridge_model}

        async with sandbox_agent_bridge(
            state,
            model=inspect_model,
            model_aliases=inspect_aliases | (model_aliases or {}),
            filter=build_mini_swe_filter(filter),
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            compaction=compaction,
            port=port,
        ) as bridge:
            # resolve working directory (home dir if sandbox default is '/')
            agent_cwd = await resolve_agent_cwd(sbox, user, cwd)

            # ensure mini-swe-agent is installed
            mini_binary = await ensure_agent_wheel_installed(
                source=MINI_SWE_AGENT_SOURCE,
                version=version,
                user=user,
                sandbox=sbox,
            )

            # MSWEA_MODEL_NAME uses "{provider}/inspect" so litellm routes
            # to the correct provider while
            # "inspect" avoids litellm's model-specific routing logic.
            agent_env = {
                "MSWEA_CONFIGURED": "true",
                "MSWEA_MODEL_NAME": f"{ModelName(bridge_model).api}/inspect",
                # litellm prices calls from a bundled table (the sandbox usually
                # can't fetch the live one), so a model newer than that table
                # fails every call. Inspect tracks usage itself.
                "MSWEA_COST_TRACKING": "ignore_errors",
                "OPENAI_BASE_URL": f"http://localhost:{bridge.port}/v1",
                "OPENAI_API_BASE": f"http://localhost:{bridge.port}/v1",
                "OPENAI_API_KEY": "sk-none",
                "ANTHROPIC_BASE_URL": f"http://localhost:{bridge.port}",
                "ANTHROPIC_API_KEY": "sk-none",
            } | (env or {})

            # agent classes for --agent-class: ResumableAgent for unattended
            # runs, CentaurAgent for the centaur mini command (it prints
            # readable text in place of the bridge's encoded reasoning)
            await install_resumable_agent(sbox)

            # centaur mode uses human_cli with custom instructions and bashrc
            if centaur:
                await _run_mini_swe_centaur(
                    options=centaur,
                    mini_cmd=[
                        mini_binary,
                        "--agent-class",
                        "resumable_agent.CentaurAgent",
                    ],
                    agent_env=agent_env,
                    state=state,
                )
            else:
                # base command with v2 agent-class and output flags
                cmd = [
                    mini_binary,
                    "--yolo",
                    "--exit-immediately",
                    "--agent-class",
                    "resumable_agent.ResumableAgent",
                    "--output",
                    trajectory_path,
                ]

                # execute the agent
                debug_output: list[str] = []
                agent_prompt = prompt
                attempt_count = 0

                while True:
                    is_resume = resuming or attempt_count > 0
                    if is_resume:
                        await require_trajectory()
                    run_env = agent_env | {
                        "MSWEA_RESUME": "true" if is_resume else "false",
                        SYSTEM_PROMPT_ENV: (
                            ""
                            if is_resume
                            else "\n\n".join(
                                system_texts(state.messages, system_prompt)
                            )
                        ),
                    }
                    check_agent_launch_limits()
                    result = await sbox.exec_remote(
                        cmd=_unattended_cmd(cmd + ["--task", agent_prompt]),
                        options=ExecRemoteAwaitableOptions(
                            cwd=agent_cwd,
                            env=run_env,
                            user=user,
                            concurrency=False,
                        ),
                        stream=False,
                    )

                    # track debug output
                    if debug:
                        debug_output.append(f"[stdout]\n{result.stdout}")
                        debug_output.append(f"[stderr]\n{result.stderr}")

                    # raise for error
                    if not result.success:
                        raise RuntimeError(
                            f"Error executing mini-swe-agent (cwd={agent_cwd}):\n"
                            f"stdout: {result.stdout}\n"
                            f"stderr: {result.stderr}"
                        )
                    store().set(session_key, session_id)

                    # exit if we are at max_attempts
                    attempt_count += 1
                    if attempt_count >= attempts.attempts:
                        break

                    # score this attempt
                    answer_scores = await score(state)

                    # break if we score 'correct'
                    if attempts.score_value(answer_scores[0].value) == 1.0:
                        break

                    # otherwise update prompt with incorrect message and continue
                    else:
                        if callable(attempts.incorrect_message):
                            if not is_callable_coroutine(attempts.incorrect_message):
                                raise ValueError(
                                    "The incorrect_message function must be async."
                                )
                            agent_prompt = await attempts.incorrect_message(
                                state, answer_scores
                            )
                        else:
                            agent_prompt = attempts.incorrect_message

                # trace debug info
                if debug:
                    debug_output.insert(0, "mini-swe-agent Debug Output:")
                    trace("\n".join(debug_output))

        return bridge.state

    return agent_with(execute, name=name, description=description)


def _mini_env_prefix() -> str:
    """Shell prefix that starts mini with only the agent file's directory on PYTHONPATH.

    mini imports ResumableAgent and CentaurAgent from there. mini's own
    interpreter must not see the task's PYTHONPATH, which can hold
    incompatible versions of mini's dependencies. The task's value travels in
    TASK_PYTHONPATH_ENV ("=" plus the value, or "" if it was unset), and the
    agent module puts it back for the commands the model runs. Bash's
    command-scoped assignments need no `env` on the task's PATH.
    """
    agent_dir = shlex.quote(posixpath.dirname(RESUMABLE_AGENT_PATH))
    return (
        f'{TASK_PYTHONPATH_ENV}="${{PYTHONPATH+=$PYTHONPATH}}" PYTHONPATH={agent_dir}'
    )


def _unattended_cmd(agent_cmd: list[str]) -> list[str]:
    script = f'exec 0</dev/null; {_mini_env_prefix()} "$@"'
    return ["bash", "-c", script, "bash"] + agent_cmd


async def _run_mini_swe_centaur(
    options: CentaurOptions,
    mini_cmd: list[str],
    agent_env: dict[str, str],
    state: AgentState,
) -> None:
    instructions = (
        "mini-swe-agent:\n\n - You may use mini-swe-agent via the 'mini' command."
    )

    # run the human cli
    await run_centaur(
        options, instructions, _centaur_bashrc(mini_cmd, agent_env), state
    )


def _centaur_bashrc(mini_cmd: list[str], agent_env: dict[str, str]) -> str:
    agent_env_vars = [f"export {k}={shlex.quote(v)}" for k, v in agent_env.items()]
    alias_cmd = f"{_mini_env_prefix()} {shlex.join(mini_cmd)}"
    alias_cmd = "alias mini='" + alias_cmd.replace("'", "'\\''") + "'"
    return "\n".join(agent_env_vars + ["", alias_cmd])

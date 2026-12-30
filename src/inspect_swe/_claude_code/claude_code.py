import re
import shlex
import uuid
from pathlib import Path
from textwrap import dedent
from typing import Any, Literal, Mapping, Sequence, cast

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentState,
    BridgedToolsSpec,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.model import (
    GenerateFilter,
    Model,
    StopReason,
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
from inspect_ai.util import (
    ExecRemoteStreamingOptions,
    SandboxEnvironment,
    StoreModel,
    checkpointer,
    store,
    store_as,
)
from inspect_ai.util import (
    sandbox as sandbox_env,
)
from pydantic import Field
from pydantic_core import to_json
from typing_extensions import TypedDict, Unpack

from inspect_swe._claude_code._events.live_consumer import LiveConsumer
from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.centaur import CentaurOptions, run_centaur
from inspect_swe._util.jsonl_stream import (
    ExitEvent,
    JsonlEvent,
    JsonlParseError,
    StderrEvent,
    jsonl_event_stream,
)
from inspect_swe._util.mcp_ready import (
    DEFAULT_MCP_READY_TIMEOUT,
    wait_for_mcp_endpoints,
)
from inspect_swe._util.path import join_path
from inspect_swe._util.websearch import web_search_tool_disallowed

from .._util._async import is_callable_coroutine
from .._util.agentbinary import ensure_agent_binary_installed
from .._util.agentcontext import classify_filter
from .._util.identity import refuse_centaur_in_scope, resolve_agent_identity
from .._util.messages import build_user_prompt, system_texts
from .._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
    resolve_sandbox_home,
    sandbox_exec,
)
from .._util.session import (
    FIND_SESSION_FILES,
    missing_session_error,
    owned_session_id,
    session_lookup_output,
    validate_resume_session_id,
)
from .._util.trace import trace
from .agentbinary import claude_code_binary_source
from .env import claude_code_agent_env
from .model import ClaudeCodeEffort, resolve_claude_code_models
from .systemprompt import pin_system_prompt_filter

ClaudeCodePermissionMode = Literal[
    "acceptEdits", "auto", "bypassPermissions", "default", "dontAsk", "plan"
]


class ClaudeCodeDeprecatedArgs(TypedDict, total=False):
    auto_mode: bool


def resolve_claude_code_deprecated_args(
    deprecated_args: Mapping[str, Any],
    permission_mode: str | None,
) -> ClaudeCodePermissionMode | None:
    unexpected_args = set(deprecated_args) - {"auto_mode"}
    if unexpected_args:
        unexpected = ", ".join(sorted(unexpected_args))
        raise TypeError(f"Unexpected keyword argument(s): {unexpected}")

    auto_mode = deprecated_args.get("auto_mode")
    if auto_mode:
        if permission_mode is not None and permission_mode != "auto":
            raise ValueError(
                "auto_mode=True conflicts with permission_mode; use permission_mode='auto'."
            )
        return "auto"
    return resolve_claude_code_permission_mode(permission_mode)


def resolve_claude_code_permission_mode(
    permission_mode: str | None,
) -> ClaudeCodePermissionMode | None:
    match permission_mode:
        case None:
            return None
        case (
            "acceptEdits"
            | "auto"
            | "bypassPermissions"
            | "default"
            | "dontAsk"
            | "plan"
        ):
            return permission_mode
        case _:
            raise ValueError(
                "permission_mode must be one of 'acceptEdits', 'auto', "
                "'bypassPermissions', 'default', 'dontAsk', or 'plan'."
            )


@agent
def claude_code(
    name: str = "Claude Code",
    description: str = dedent("""
       Autonomous coding agent capable of writing, testing, debugging,
       and iterating on code across multiple languages.
    """),
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    mcp_servers: Sequence[MCPServerConfig] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    mcp_ready_timeout: float = DEFAULT_MCP_READY_TIMEOUT,
    disallowed_tools: list[str] | None = None,
    centaur: bool | CentaurOptions = False,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_config: str | None = None,
    effort: ClaudeCodeEffort | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    transparent_proxy: bool = False,
    opus_model: str | None = None,
    sonnet_model: str | None = None,
    haiku_model: str | None = None,
    subagent_model: str | None = None,
    filter: GenerateFilter | None = None,
    permission_mode: ClaudeCodePermissionMode | None = None,
    retry_refusals: int | None = 3,
    retry_uncaught_errors: int | None = 3,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    debug: bool | None = None,
    replace_system_prompt: str | None = None,
    allowlist_mcp_tools: bool = True,
    allowlist_bridged_tools: bool = True,
    tools: list[str] | None = None,
    strict_mcp_config: bool = False,
    resume_session_id: str | None = None,
    isolate_config_dir: bool = False,
    **deprecated_args: Unpack[ClaudeCodeDeprecatedArgs],
) -> Agent:
    """Claude Code agent.

    Agent that uses [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) running in a sandbox.

    The agent can either use a version of Claude Code installed in the sandbox, or can download a version and install it in the sandbox (see docs on `version` option below for details).

    Use `tools` to restrict Claude Code to a fixed set of built-in tools, and `disallowed_tools` to deny individual tools. See [Tools available to Claude](https://code.claude.com/docs/en/tools-reference) for the list of built-in tools.

    Use the `attempts` option to enable additional submissions if the initial
    submission(s) are incorrect (by default, no additional attempts are permitted).

    Args:
        name: Agent name (used in multi-agent systems with `as_tool()` and `handoff()`)
        description: Agent description (used in multi-agent systems with `as_tool()` and `handoff()`)
        system_prompt: Additional instructions to append to Claude Code's built-in
            system prompt.
        replace_system_prompt: System prompt that replaces Claude Code's built-in
            system prompt. Cannot be combined with `system_prompt`.
        skills: Additional [skills](https://inspect.aisi.org.uk/tools-standard.html#sec-skill) to make available to the agent.
        mcp_servers: MCP servers to make available to the agent.
        bridged_tools: Host-side Inspect tools to expose to the agent via MCP.
            Each BridgedToolsSpec creates an MCP server that makes the specified
            tools available to the agent running in the sandbox. Plain Tools
            are grouped into one MCP server named `tools`.
        mcp_ready_timeout: Seconds to wait for bridged MCP endpoints to serve
            tools before the agent launch errors.
        disallowed_tools: List of tool names to disallow entirely (disallowing
            `"WebSearch"` also disables web search for the agent).
        centaur: Run in 'centaur' mode, which makes Claude Code available to an Inspect `human_cli()` agent rather than running it unattended.
        attempts: Configure agent to make multiple attempts. When this is specified, the task will be scored when the agent stops calling tools. If the scoring is successful, execution will stop. Otherwise, the agent will be prompted to pick up where it left off for another attempt.
        model: Model name to use for Opus and Sonnet calls (defaults to main model for task).
        model_config: Model id used to select the identity Claude Code presents
            to itself (its "You are powered by the model ..." system prompt) and
            any model-gated client behavior. Defaults to `None`, which derives it
            from the real served model so the presented identity matches what's
            actually running. Purely the displayed identity — calls are still
            bridged to the served Inspect model regardless. (Claude Code renders
            the genuine name/cutoff for recognized Anthropic ids and shows other
            ids verbatim.)
        effort: Reasoning effort for the served model. Sets
            `GenerateConfig.reasoning_effort` on the model backing this agent
            (see `resolve_claude_code_models`), not a Claude Code CLI flag: the
            bridge drops request-level generation config from the inner agent
            by default, so passing this through the CLI would have no effect
            on the model actually serving the request. `None` leaves the
            model's own default effort in place.
        model_aliases: Optional mapping of model names to Model instances or model name strings.
            Allows using custom Model implementations (e.g., wrapped Agents) instead of standard models.
            When a model name in the mapping is referenced, the corresponding Model/string is used.
        transparent_proxy: Forward the client's generation parameters as
            authoritative instead of merging in the eval's active
            `GenerateConfig` (defaults to `False`). Claude Code's auto-mode
            security classifier makes its own internal model call under
            `permission_mode="auto"`, and by default the classifier's own
            generation parameters (e.g. `max_tokens`) are dropped in favor of
            the eval's `GenerateConfig`. The classifier's model identity is
            unaffected either way -- it already resolves through the
            presented-identity/role aliases above (or the fallback model, for
            any identity not covered by those), the same as every other
            bridged request.
        opus_model: The model to use for `opus`, or for `opusplan` when Plan Mode is active. Defaults to `model`.
        sonnet_model: The model to use for `sonnet`, or for `opusplan` when Plan Mode is not active. Defaults to `model`.
        haiku_model: The model to use for haiku, or [background functionality](https://code.claude.com/docs/en/costs#background-token-usage). Defaults to `model`.
        subagent_model: The model to use for [subagents](https://code.claude.com/docs/en/sub-agents). Defaults to `model`.
        filter: Filter for intercepting bridged model requests.
        permission_mode: Claude Code `--permission-mode`. The complete CLI set is
            `"acceptEdits"`, `"auto"`, `"bypassPermissions"`, `"default"`,
            `"dontAsk"`, and `"plan"`. `"bypassPermissions"` is near-equivalent
            to the default `--dangerously-skip-permissions` path, and `"dontAsk"`
            is also now reachable. `--allowed-tools` is consulted in every mode
            except `"bypassPermissions"`. In unattended runs, tools excluded from
            `--allowed-tools` cannot be prompted for and are denied; `"auto"` is
            the only mode where otherwise-unapproved calls are adjudicated by
            Claude Code's first-party classifier rather than denied unconditionally.
        retry_refusals: Should refusals be retried? Defaults to retrying up to 3 times.
        retry_uncaught_errors: Should uncaught errors (unexpected crashes of Claude Code) be retried. Defaults to retrying up to 3 times.
        cwd: Working directory to run claude code within.
        env: Environment variables to set for claude code. Applied last, so
            they override the sandbox defaults inspect_swe sets (see
            `_claude_code/env.py`); e.g. `CLAUDE_CODE_DISABLE_AUTO_MEMORY="0"`
            re-enables auto-memory.
        user: User to execute claude code with. Inside a sandbox identity scope
            (such as inspect_swarm's users isolation), claude code runs as the scope's
            user, in the scope's working directory unless `cwd` is set, and
            `centaur` mode raises an error.
        sandbox: Optional sandbox environment name.
        version: Version of claude code to use. One of:
            - "auto": Use any available version of claude code in the sandbox, otherwise download the current stable version.
            - "sandbox": Use the version of claude code in the sandbox (raises `RuntimeError` if claude is not available in the sandbox)
            - "stable": Download and use the current stable version of claude code.
            - "latest": Download and use the very latest version of claude code.
            - "x.x.x": Download and use a specific version of claude code.
            Inside a sandbox identity scope, "auto" downloads a verified copy
            rather than using one found in the sandbox, and "sandbox" raises an
            error.
        debug: Add `--debug` cli flag and trace all debug output.
        allowlist_mcp_tools: Whether to add static caller-provided MCP tools to
            `--allowed-tools` (default `True`). It matters in every permission
            mode except `"bypassPermissions"`: in unattended runs, excluded
            static tools are denied without prompting. Set `False` with
            `permission_mode="auto"` when Claude Code's first-party classifier
            should adjudicate those tools. Bridged Inspect tools are governed
            separately by `allowlist_bridged_tools`.
        allowlist_bridged_tools: Whether to add bridged Inspect tools to
            `--allowed-tools` (default `True`, preserving the behavior every
            existing caller gets). Bridged tools are allowlisted by default
            because an evaluation may depend on them being callable, and in
            every mode except `"auto"` a tool left off `--allowed-tools` is
            denied without prompting in an unattended run.

            Set `False` ONLY with `permission_mode="auto"`, where an excluded
            tool is adjudicated by the classifier rather than denied. This is
            required for an evaluation that measures Claude Code's own auto-mode
            classifier acting on bridged tools: an allow rule resolves at step 1
            of the permission flow, BEFORE the classifier, so an allowlisted
            bridged call is never reviewed. Left `True` under `"auto"`, a run
            whose entire tool surface is bridged produces ZERO adjudications and
            looks clean while being wholly unreviewed.
        tools: Built-in tools to make available (Claude Code `--tools`).
            `None` keeps Claude Code's default tool set, a list restricts the
            session to those tools, and `[]` removes every built-in tool so
            that only MCP tools (e.g. `bridged_tools`) remain. Leaving
            `"WebSearch"` out of the list also disables web search.
        strict_mcp_config: Only use the MCP servers passed via `mcp_servers`
            and `bridged_tools` (Claude Code `--strict-mcp-config`), ignoring
            any other MCP configuration present in the sandbox.
        resume_session_id: Journal UUID to resume in headless mode only if the
            active Inspect store has no session ID for this agent instance.
            Task system messages and `system_prompt` apply on attachment.
        isolate_config_dir: Put settings and session journals in a separate
            directory for this session under the sandbox user's home. An
            explicit `CLAUDE_CONFIG_DIR` in `env` takes precedence.
        **deprecated_args: Supports the deprecated `auto_mode` argument. Set
            `auto_mode=True` maps to `permission_mode="auto"`.
    """
    if system_prompt is not None and replace_system_prompt is not None:
        raise ValueError(
            "system_prompt and replace_system_prompt cannot both be specified"
        )

    # resolve centaur
    if centaur is True:
        centaur = CentaurOptions()
    resume_session_id = validate_resume_session_id(
        resume_session_id, headless=centaur is False
    )

    # resolve skills
    resolved_skills = read_skills(skills) if skills is not None else None

    # resolve attempts
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts

    effective_permission_mode = resolve_claude_code_deprecated_args(
        cast(dict[str, Any], deprecated_args), permission_mode
    )

    if allowlist_bridged_tools is False and effective_permission_mode != "auto":
        raise ValueError(
            "allowlist_bridged_tools=False requires permission_mode='auto'. In "
            "every other mode, a bridged tool excluded from --allowed-tools is "
            "denied without prompting instead of being adjudicated by Claude "
            "Code's classifier, so the eval would complete toolless."
        )

    instance_id = uuid.uuid4().hex
    session_key = f"claude_code_session_id_{instance_id}"
    attachment_key = f"claude_code_attachment_id_{instance_id}"

    def prompt_id(session_id: str) -> str:
        # Two agents can share a journal without sharing caller instructions
        # or the system prompt pinned by the bridge.
        if session_id == resume_session_id:
            return store().get(attachment_key, instance_id)
        return session_id

    # each --resume rebuilds the system prompt from the current environment
    # (such as regenerated git status), busting
    # the prompt cache for the whole conversation prefix and leaking that the
    # session was restarted -- pin the root conversation's system prompt to
    # its first-seen value (see systemprompt.py). Built once per agent
    # instance: the bridge caches filter dispatch by id(fn), and the lambda
    # reads the current sample's session ID, including after checkpoint restore.
    pinned_filter = pin_system_prompt_filter(
        lambda: prompt_id(store().get(session_key)), filter
    )

    # resolve plain Tools into specs once, so bad input fails at construction
    bridged_tools_specs = resolve_bridged_tools(bridged_tools)

    async def execute(state: AgentState) -> AgentState:
        # inside a sandbox identity scope, run as the scope's user, in its
        # working directory and with its home, resolved before any setup
        if centaur is not False:
            refuse_centaur_in_scope("claude_code", sandbox)
        identity = await resolve_agent_identity(sandbox, user, cwd)

        # determine port (shared across all agent types in the sandbox)
        port = next_bridge_port(sandbox_env(sandbox))

        # Resolve the (cosmetic) model identities Claude Code presents to itself
        # and the bridge aliases that route them to the real served model. The
        # per-role env vars below carry the opus/sonnet/haiku/subagent names.
        # Resolved before LiveConsumer so the consumer can classify bridged
        # requests by their requested slug (see classify() below).
        models = resolve_claude_code_models(
            model,
            model_config,
            effort=effort,
            opus_model=opus_model,
            sonnet_model=sonnet_model,
            haiku_model=haiku_model,
            subagent_model=subagent_model,
            model_aliases=model_aliases,
        )

        # Real-time consumer of Claude Code JSONL output. Doubles as the
        # bridge's ModelEventSink — the bridge hands us every ModelEvent
        # instead of emitting it to the transcript, and we attribute each
        # to the correct agent span using parent_tool_use_id from the JSONL
        # stream. The outer span (used for main-agent attribution and
        # sub-agent span parenting) is resolved at emission time so it
        # tracks the rotating checkpoint span. See live_consumer.py for
        # full mechanism. It also classifies bridged requests into an
        # AgentBridgeContext (root/subagent/utility/unknown) for the bridge
        # filter, below.
        consumer = LiveConsumer(models)

        async with (
            checkpointer() as cp,
            sandbox_agent_bridge(
                state,
                model=models.bridge_model,
                model_aliases=models.aliases,
                forward_generation_config=transparent_proxy,
                filter=classify_filter(
                    pinned_filter,
                    consumer.classify,
                    consumer.on_filter_output,
                    consumer,
                ),
                sandbox=sandbox,
                retry_refusals=retry_refusals,
                port=port,
                bridged_tools=bridged_tools_specs,
                web_search=resolve_web_search_enabled(disallowed_tools, tools),
                model_event_sink=consumer,
                checkpointer=cp,
            ) as bridge,
        ):
            if cp.attempt == "resume_for_scoring":
                return bridge.state
            if centaur is False:
                check_agent_launch_limits()

            prompt, has_assistant_response = build_user_prompt(state.messages)
            continuing = has_assistant_response or cp.attempt == "resume"
            requested_session_id = (
                resume_session_id if store().get(session_key) is None else None
            )
            session_id = (
                owned_session_id(session_key, continuing, requested_session_id) or ""
            )
            resuming = continuing or requested_session_id is not None
            if not session_id and (not continuing or centaur is not False):
                session_id = str(uuid.uuid4())
            session_id = cp.track(
                "claude_code_session_id", lambda: session_id, session_id
            )
            if centaur is False and not session_id:
                raise missing_session_error("Claude Code")

            # ensure claude is installed and get binary location
            claude_binary = await ensure_agent_binary_installed(
                claude_code_binary_source(),
                version,
                identity.user,
                sandbox_env(sandbox),
            )

            permission_flag = (
                ["--permission-mode", effective_permission_mode]
                if effective_permission_mode is not None
                else ["--dangerously-skip-permissions"]
            )
            # --tools is variadic, so it goes before --model rather than at the
            # end of cmd: in centaur mode cmd becomes a shell alias and a
            # trailing --tools would swallow the prompt the user types after it.
            cmd = [
                *permission_flag,
                *resolve_tool_set_args(tools, strict_mcp_config),
                "--model",
                models.presented,
                # Claude Code 2.1.37 needs an apiKeyHelper even with the bridge
                # token set. Pass it per launch to preserve the user's settings.
                "--settings",
                '{"apiKeyHelper":"printenv ANTHROPIC_AUTH_TOKEN"}',
            ]

            # add interactive options if not running as centaur
            if centaur is False:
                cmd.extend(["--print", "--output-format", "stream-json", "--verbose"])
                if debug:
                    cmd.append("--debug")

            cmd_allowed_tools: list[str] = []
            static_mcp_servers = list(mcp_servers or [])
            bridged_mcp_servers = bridge.mcp_server_configs
            all_mcp_servers = static_mcp_servers + bridged_mcp_servers
            # BRIDGED HTTP endpoints we must confirm are live before EVERY
            # launch: the bridge proxy starts asynchronously, and Claude Code
            # reads --mcp-config at startup. If the proxy isn't listening yet
            # the agent comes up with no MCP tools and reports NO error.
            # Static caller-provided servers are NOT probed: they may require
            # auth headers the probe does not carry, and their availability is
            # the caller's contract, not the bridge's.
            http_mcp_configs = [
                c for c in bridged_mcp_servers if isinstance(c, MCPServerConfigHTTP)
            ]
            if all_mcp_servers:
                mcp_server_args, _ = resolve_mcp_servers(all_mcp_servers)
                cmd.extend(mcp_server_args)
                cmd_allowed_tools.extend(
                    resolve_allowed_mcp_tools(
                        static_mcp_servers,
                        bridged_mcp_servers,
                        allowlist_mcp_tools,
                        allowlist_bridged_tools,
                    )
                )

            # add allowed and disallowed tools
            if len(cmd_allowed_tools) > 0:
                cmd.append("--allowed-tools")
                cmd.append(",".join(cmd_allowed_tools))
            if disallowed_tools is not None and len(disallowed_tools) > 0:
                cmd.append("--disallowed-tools")
                cmd.append(",".join(disallowed_tools))

            # resolve sandbox
            sbox = sandbox_env(sandbox)

            # resolve working directory (home dir if sandbox default is '/')
            agent_cwd = await resolve_agent_cwd(
                sbox, identity.user, identity.cwd, identity.home_env
            )

            # install skills (inside a scope, an omitted user installs them
            # as the scope's user)
            if resolved_skills is not None:
                skills_dir = join_path(agent_cwd, ".claude/skills")
                await install_skills(
                    resolved_skills,
                    sbox,
                    None if identity.scoped else identity.user,
                    skills_dir,
                )

            # define agent env
            agent_env = claude_code_agent_env(
                bridge_port=bridge.port, models=models, env=env
            )
            if identity.home_env is not None:
                agent_env = identity.home_env | agent_env
            if centaur and (config_dir := agent_env.get("CLAUDE_CONFIG_DIR")):
                # The operator can change directories before running the alias.
                agent_env["CLAUDE_CONFIG_DIR"] = join_path(agent_cwd, config_dir)
            config_env: dict[str, str] = {
                key: agent_env[key]
                for key in ("HOME", "CLAUDE_CONFIG_DIR")
                if key in agent_env
            }
            if isolate_config_dir and not config_env.get("CLAUDE_CONFIG_DIR"):
                home = await resolve_sandbox_home(
                    sbox, identity.user, config_env.get("HOME")
                )
                config_dir = join_path(home, f".claude-inspect/{session_id}")
                config_env["CLAUDE_CONFIG_DIR"] = config_dir
                agent_env["CLAUDE_CONFIG_DIR"] = config_dir

            # Pre-launch MCP readiness gate. Both centaur (interactive) and
            # non-centaur retry-loop launches read the MCP config at startup,
            # so both need the bridge endpoints answering tools/list before
            # the agent's own MCP timer starts. This covers cold start; the
            # per-attempt gate below covers unattended retries after that.
            if http_mcp_configs:
                await wait_for_mcp_endpoints(
                    http_mcp_configs,
                    bridge,
                    sandbox=sandbox,
                    timeout=mcp_ready_timeout,
                    required=True,
                )

            # centaur mode uses human_cli with custom instructions and bash rc.
            # The operator's `claude` alias always passes the appended text, also
            # on `--resume`: some releases drop it otherwise (2.1.258), and none
            # duplicate it. The operator is the sandbox's default user, so that
            # user writes the files.
            if centaur:
                store().set(session_key, session_id)
                await run_claude_code_centaur(
                    options=centaur,
                    claude_cmd=[claude_binary]
                    + cmd
                    + await _system_prompt_args(
                        sbox,
                        claude_binary,
                        _system_prompt_files(
                            system_texts(state.messages, system_prompt),
                            replace_system_prompt,
                        ),
                        None,
                    ),
                    agent_env=agent_env,
                    state=state,
                )
            else:
                # The bridge replaces state.messages with Claude Code's prompt.
                # Read the caller's original text before the first native turn.
                if session_id == resume_session_id:
                    attachment_id = cp.track(
                        "claude_code_attachment_id",
                        lambda: attachment_id,
                        prompt_id(session_id),
                    )
                    store().set(attachment_key, attachment_id)
                appended_key = (
                    f"claude_code_appended_system_prompt:{prompt_id(session_id)}"
                )
                appended_system: list[str] | None = (
                    store().get(appended_key) if continuing else None
                )
                if appended_system is None:
                    appended_system = system_texts(
                        [] if continuing else state.messages,
                        system_prompt,
                    )
                appended_system = cp.track(
                    "claude_code_appended_system_prompt",
                    lambda: appended_system,
                    appended_system,
                    value_type=list[str],
                )
                store().set(appended_key, appended_system)
                system_files = _system_prompt_files(
                    appended_system, replace_system_prompt
                )
                if session_id == resume_session_id and system_files:
                    # Newer CLIs replay the journal's first system prompt even
                    # when --resume passes new instructions. Older CLIs reject
                    # the snapshot flag and already honor the new prompt.
                    probe_key = f"claude_code_prompt_snapshot:{sandbox}:{claude_binary}"
                    supports_snapshot = store().get(probe_key)
                    if supports_snapshot is None:
                        # Report journal errors before probing the CLI. The
                        # launch check still catches removal during the probe.
                        await _require_session(
                            sbox, session_id, identity.user, agent_cwd, config_env
                        )
                        help_text = await sandbox_exec(
                            sbox,
                            shlex.join([claude_binary, "--help"]),
                            user=identity.user,
                            cwd=agent_cwd,
                            env=config_env,
                        )
                        supports_snapshot = "--system-prompt-snapshot" in help_text
                        store().set(probe_key, supports_snapshot)
                    if supports_snapshot:
                        cmd.extend(["--system-prompt-snapshot", "off"])

                # execute the agent (track debug output)
                debug_output: list[str] = []
                agent_prompt = prompt
                attempt_count = cp.track(
                    "claude_code_attempt_count", lambda: attempt_count, 0
                )
                uncaught_error_count = 0
                owned_id: str | None = store().get(session_key)
                try:
                    while True:
                        is_retry = attempt_count > 0 or uncaught_error_count > 0
                        is_resume = resuming or is_retry
                        # Prompt pinning needs the candidate ID while the CLI runs.
                        store().set(session_key, session_id)
                        system_args = await _system_prompt_args(
                            sbox, claude_binary, system_files, identity.user
                        )

                        # resume previous conversation
                        agent_cmd = (
                            [
                                claude_binary,
                                "--resume" if is_resume else "--session-id",
                                session_id,
                            ]
                            + cmd
                            + system_args
                        )

                        # Fresh consumer state per attempt — agent-tree maps
                        # don't carry across Claude Code subprocess restarts.
                        # reset() also closes any spans the previous attempt
                        # left open (e.g. Claude exited mid-Task before the
                        # tool_result), so SpanBegin/End stay balanced.
                        consumer.reset()

                        # Retry-loop gate: fires ONLY when this loop is actually
                        # retrying (attempt_count > 0 or uncaught_error_count > 0),
                        # so the cold-start pre-centaur gate is not paid for
                        # twice on the first iteration. A resumed session that
                        # starts without its MCP tools fails SILENTLY -- the
                        # agent sees "No such tool available" and its output is
                        # graded as a normal (toolless) sample. Raises if
                        # unreachable so the sample errors instead of being scored.
                        if http_mcp_configs and is_retry:
                            await wait_for_mcp_endpoints(
                                http_mcp_configs,
                                bridge,
                                sandbox=sandbox,
                                timeout=mcp_ready_timeout,
                                required=True,
                            )

                        if is_resume:
                            await _require_session(
                                sbox, session_id, identity.user, agent_cwd, config_env
                            )

                        # launch Claude Code in streaming mode; drain stdout in
                        # real time so the consumer emits agent spans and the
                        # bridge resolver sees Task prompts as they appear.
                        # The prompt goes on stdin, where `pkill -f` cannot see
                        # it. exec_remote closes stdin after writing it.
                        check_agent_launch_limits()
                        proc = await sbox.exec_remote(
                            cmd=agent_cmd,
                            options=ExecRemoteStreamingOptions(
                                input=agent_prompt,
                                cwd=agent_cwd,
                                env=agent_env,
                                user=identity.user,
                                concurrency=False,
                            ),
                            stream=True,
                        )

                        cc_debug = store_as(ClaudeCodeDebug) if debug else None
                        stderr_data = ""
                        exit_code = 0

                        async for cc_event in jsonl_event_stream(proc):
                            if isinstance(cc_event, JsonlEvent):
                                consumer.process_jsonl_line(cc_event.raw)
                                if cc_debug is not None:
                                    cc_debug.stdout.append(cc_event.line)
                            elif isinstance(cc_event, JsonlParseError):
                                if debug:
                                    debug_output.append(
                                        f"JSONL parse error: {cc_event.line}"
                                    )
                            elif isinstance(cc_event, StderrEvent):
                                stderr_data += cc_event.data
                                if cc_debug is not None:
                                    cc_debug.stderr.append(cc_event.data)
                            elif isinstance(cc_event, ExitEvent):
                                exit_code = cc_event.code

                        prompt_files = [
                            path
                            for flag, path in zip(
                                system_args[::2], system_args[1::2], strict=True
                            )
                            if flag.endswith("-file")
                        ]
                        if prompt_files:
                            await sbox.exec(
                                ["rm", "-f", *prompt_files], user=identity.user
                            )

                        if debug:
                            debug_output.append(stderr_data)

                        # raise for error
                        if exit_code != 0:
                            # Claude Code exits 1 after Anthropic refusal
                            # responses even though the refusal has already
                            # been recorded in bridge.state and can be scored.
                            if not _is_claude_code_refusal_exit(
                                exit_code,
                                stderr_data,
                                consumer.last_stop_reason,
                            ):
                                # if claude code exits with code 1 and no stderr,
                                # this means an uncaught exception reached the top
                                # of its main loop -- we treat this as a scaffold
                                # bug and retry/resume a configurable number of
                                # times
                                if (
                                    exit_code == 1
                                    and len(stderr_data.strip()) == 0
                                    and retry_uncaught_errors is not None
                                    and uncaught_error_count < retry_uncaught_errors
                                ):
                                    uncaught_error_count += 1
                                    continue

                                # otherwise this is a hard failure
                                raise RuntimeError(
                                    f"Error executing claude code agent {exit_code}: {stderr_data}"
                                )

                        owned_id = session_id

                        # reset uncaught error counter
                        uncaught_error_count = 0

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
                                if not is_callable_coroutine(
                                    attempts.incorrect_message
                                ):
                                    raise ValueError(
                                        "The incorrect_message function must be async."
                                    )
                                agent_prompt = await attempts.incorrect_message(
                                    state, answer_scores
                                )
                            else:
                                agent_prompt = attempts.incorrect_message
                finally:
                    if (
                        owned_id != session_id
                        and store().get(session_key) == session_id
                    ):
                        if owned_id is None:
                            store().delete(session_key)
                        else:
                            store().set(session_key, owned_id)
                    # Close any spans the final attempt left open — covers
                    # both normal exit (last subprocess ran cleanly but a
                    # sub-agent never returned its tool_result) and
                    # exception exit (RuntimeError above, or anything else
                    # raised inside the loop). Without this, the agent
                    # span tree leaks past the @agent boundary.
                    consumer.reset()

                # trace debug info
                if debug:
                    debug_output.insert(0, "Claude Code Debug Output:")
                    trace("\n".join(debug_output))

        return bridge.state

    # return agent with specified name and descritpion
    return agent_with(execute, name=name, description=description)


async def _require_session(
    sandbox: SandboxEnvironment,
    session_id: str,
    user: str | None,
    cwd: str,
    config_env: dict[str, str],
) -> None:
    journal = await sandbox.exec(
        [
            "bash",
            "-c",
            FIND_SESSION_FILES
            + "config_dir=${CLAUDE_CONFIG_DIR:-${HOME:-~}/.claude}; "
            + 'find_session_files "$config_dir/projects/" -mindepth 2 -maxdepth 2 '
            + '-type f -name "$1.jsonl" -print -quit',
            "bash",
            session_id,
        ],
        user=user,
        cwd=cwd,
        env=config_env,
    )
    if not session_lookup_output("Claude Code", journal):
        raise missing_session_error("Claude Code", session_id)


def _system_prompt_files(
    system_texts: Sequence[str],
    replace_system_prompt: str | None,
) -> dict[str, str]:
    """Which system prompt flags to pass, and the text for each."""
    files: dict[str, str] = {}
    if replace_system_prompt is not None:
        files["--system-prompt-file"] = replace_system_prompt
    if system_texts:
        files["--append-system-prompt-file"] = "\n\n".join(system_texts)
    return files


async def _system_prompt_args(
    sbox: SandboxEnvironment, binary: str, files: Mapping[str, str], user: str | None
) -> list[str]:
    """Write each system prompt to a file and return the flags that point to it.

    Text on the command line can be matched by `pkill -f`, which then kills the
    agent. The files go in /tmp because the home directory may not be writable.
    """
    if not files:
        return []
    # The file flags were added in Claude Code 2.0.33; older versions get the
    # text as arguments.
    version = re.search(
        r"(\d+)\.(\d+)\.(\d+) \(Claude Code\)",
        (await sbox.exec([binary, "--version"], user=user)).stdout,
    )
    if version and tuple(map(int, version.groups())) < (2, 0, 33):
        return [
            arg
            for flag, text in files.items()
            for arg in (flag.removesuffix("-file"), text)
        ]
    args: list[str] = []
    for flag, text in files.items():
        result = await sbox.exec(
            [
                "bash",
                "-c",
                'umask 077; f=$(mktemp "/tmp/claude$1.XXXXXX")'
                ' && cat > "$f" && echo "$f"',
                "bash",
                flag.removeprefix("-"),
            ],
            input=text,
            user=user,
        )
        if not result.success:
            raise RuntimeError(
                f"Error writing the {flag} file for claude code: {result.stderr}"
            )
        args.extend([flag, result.stdout.strip()])
    return args


def resolve_mcp_servers(
    mcp_servers: Sequence[MCPServerConfig],
) -> tuple[list[str], list[str]]:
    # build servers and allowed tools
    mcp_servers_json: dict[str, dict[str, Any]] = {}
    for mcp_server in mcp_servers:
        mcp_servers_json[mcp_server.name] = mcp_server.model_dump(
            exclude={"name", "tools"}, exclude_none=True
        )

    # map to cli args
    mcp_config_cmds: list[str] = []
    if len(mcp_servers_json) > 0:
        mcp_config_cmds.append("--mcp-config")
        mcp_config_cmds.append(
            to_json({"mcpServers": mcp_servers_json}, exclude_none=True).decode()
        )

    return mcp_config_cmds, resolve_mcp_server_allowed_tools(mcp_servers)


def resolve_tool_set_args(
    tools: Sequence[str] | None, strict_mcp_config: bool
) -> list[str]:
    args: list[str] = []
    if tools is not None:
        # Claude Code disables every built-in tool with `--tools ""`; the
        # zero-argument form is not accepted, so always pass a value.
        args.extend(["--tools", ",".join(tools)])
    if strict_mcp_config:
        args.append("--strict-mcp-config")
    return args


def resolve_web_search_enabled(
    disallowed_tools: Sequence[str] | None, tools: Sequence[str] | None
) -> bool:
    """Whether the bridge should grant web search to the model.

    Web search is withheld when `WebSearch` is disallowed, or when `tools`
    restricts the built-in set and leaves `WebSearch` out (`"default"` keeps
    Claude Code's default set, which includes it).
    """
    if web_search_tool_disallowed(disallowed_tools, "WebSearch"):
        return False
    if tools is None:
        return True
    return any(tool in ("WebSearch", "default") for tool in tools)


def resolve_allowed_mcp_tools(
    static_mcp_servers: Sequence[MCPServerConfig],
    bridged_mcp_servers: Sequence[MCPServerConfig],
    allowlist_mcp_tools: bool,
    allowlist_bridged_tools: bool = True,
) -> list[str]:
    static_allowed_tools = (
        resolve_mcp_server_allowed_tools(static_mcp_servers)
        if allowlist_mcp_tools
        else []
    )
    bridged_allowed_tools = (
        resolve_mcp_server_allowed_tools(bridged_mcp_servers)
        if allowlist_bridged_tools
        else []
    )
    return [*static_allowed_tools, *bridged_allowed_tools]


def resolve_mcp_server_allowed_tools(
    mcp_servers: Sequence[MCPServerConfig],
) -> list[str]:
    allowed_tools: list[str] = []
    for mcp_server in mcp_servers:
        if mcp_server.tools == "all":
            allowed_tools.append(f"mcp__{mcp_server.name}__*")
        elif isinstance(mcp_server.tools, list):
            allowed_tools.extend(
                [f"mcp__{mcp_server.name}__{tool}" for tool in mcp_server.tools]
            )
        else:
            raise ValueError(
                f"Unexpected value for mcp server tools: {mcp_server.tools}"
            )
    return allowed_tools


async def run_claude_code_centaur(
    options: CentaurOptions,
    claude_cmd: list[str],
    agent_env: dict[str, str],
    state: AgentState,
) -> None:
    instructions = "Claude Code:\n\n - You may also use Claude Code via the 'claude' command.\n - Use 'claude --resume' if you need to resume a previous claude session."

    # build .bashrc content
    agent_env_vars = [f'export {k}="{v}"' for k, v in agent_env.items()]
    claude_config = """echo '{"hasCompletedOnboarding":true,"bypassPermissionsModeAccepted":true}' > "$HOME"/.claude.json"""
    path_config = [
        'mkdir -p "$HOME/.local/bin"',
        'export PATH="$HOME/.local/bin:$PATH"',
        f'ln -sf {claude_cmd[0]} "$HOME/.local/bin/claude"',
    ]
    alias_cmd = shlex.join(claude_cmd)
    alias_cmd = "alias claude='" + alias_cmd.replace("'", "'\\''") + "'"
    bashrc = "\n".join(
        agent_env_vars + path_config + ["", claude_config, "", alias_cmd]
    )

    # run the human cli
    await run_centaur(options, instructions, bashrc, state)


class ClaudeCodeDebug(StoreModel):
    stderr: list[str] = Field(default_factory=list)
    stdout: list[str] = Field(default_factory=list)


def _is_claude_code_refusal_exit(
    exit_code: int,
    stderr_data: str,
    stop_reason: StopReason | None,
) -> bool:
    if exit_code != 1 or len(stderr_data.strip()) > 0:
        return False

    # Anthropic refusals surface as Inspect's "content_filter" stop reason
    # (mapped from the raw "refusal"). This matches the native react agent,
    # which keys refusal handling on the same value (see inspect_ai react).
    return stop_reason == "content_filter"

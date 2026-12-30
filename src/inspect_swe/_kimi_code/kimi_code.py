import json
import re
import shlex
import tomllib
from functools import partial
from pathlib import Path, PurePosixPath
from textwrap import dedent
from typing import Any, Literal, Sequence
from uuid import uuid4

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentBridgeContext,
    AgentState,
    BridgedToolsSpec,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.agent._bridge.util import resolve_inspect_model
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentText,
    GenerateConfig,
    GenerateFilter,
    GenerateInput,
    Model,
    ModelOutput,
    get_model_info,
)
from inspect_ai.scorer import score
from inspect_ai.tool import (
    MCPServerConfig,
    MCPServerConfigHTTP,
    MCPServerConfigStdio,
    Skill,
    Tool,
    ToolChoice,
    ToolInfo,
    install_skills,
    read_skills,
)
from inspect_ai.util import SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions

from inspect_swe._util._async import is_callable_coroutine
from inspect_swe._util.agentcontext import ModelFilter, classify_filter
from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.centaur import CentaurOptions, run_centaur
from inspect_swe._util.mcp_ready import (
    DEFAULT_MCP_READY_TIMEOUT,
    wait_for_mcp_endpoints,
)
from inspect_swe._util.messages import build_user_prompt, system_texts
from inspect_swe._util.trace import trace

from .._util.agentbinary import ensure_agent_binary_installed
from .._util.identity import refuse_sandbox_identity
from .._util.path import join_path
from .._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
    resolve_sandbox_home,
)
from .._util.session import (
    find_session_files,
    missing_session_error,
    normalize_session_uuid,
    owned_session_id,
    validate_resume_session_id,
)
from .._util.toml import _format_value, quote_toml_key
from .agentbinary import kimi_code_binary_source

# Kimi Code's CLI appends escalating <system-reminder> nags to tool results when
# it detects an identical tool call repeated N times in a row (tool-dedup: tier 1
# at streak >= 3, tier 2 at >= 5, tier 3 "respond now" at >= 8, forced turn stop
# at >= 12). Re-polling the same read tool with the same arguments is legitimate
# (a build hasn't finished, a status is still pending), so tiers 1-2 are harness
# artifacts rather than part of the task; strip them before the bridged model
# sees them. Tier 3 is deliberately NOT stripped: kimi force-stops the turn at
# streak 12 regardless of what the model saw, so hiding the "write your final
# response now" instruction would only turn a graceful wrap-up into an abrupt
# cutoff. Markers cover both wordings (rewritten in kimi-code 0.23.4, PR #1518).
_REPEAT_REMINDER_MARKERS = (
    # kimi-code >= 0.23.4
    "The same tool call has been repeated",
    "The same tool call has now been issued",
    # kimi-code < 0.23.4
    "You are repeating the exact same tool call",
    "Repeated tool call detected",
)
_REPEAT_REMINDER_RE = re.compile(
    r"<system-reminder>(?:(?!</system-reminder>).)*?(?:"
    + "|".join(re.escape(marker) for marker in _REPEAT_REMINDER_MARKERS)
    + r").*?</system-reminder>",
    re.DOTALL,
)

# Kimi Code's own context-compaction summarizer runs through the same bridge
# as ordinary turns: when the conversation nears max_context_size (which this
# agent always configures), kimi appends a plain ChatMessageUser carrying a
# fixed compaction instruction to the (still-full) projected history and sends
# that as the request -- there is no separate system prompt, model name, or
# port to key off of. Left unclassified, the request would fall to root,
# falsely attributing kimi's own housekeeping call to the agent's own thread;
# inspect_ai's AgentBridgeContext names this exact case "utility" (machinery
# serving the main agent's plumbing -- compaction is its canonical example,
# per inspect_ai/agent/_bridge/context.py).
#
# The preamble is the instruction's first sentence and the marker the phrase
# that follows it, from
# packages/agent-core/src/agent/compaction/compaction-instruction.md (rendered
# via buildInstruction/createUserMessage in
# packages/agent-core/src/agent/compaction/full.ts:compactionRound, with
# nothing prepended). Verified byte-identical across @moonshot-ai/kimi-code
# tags 0.23.4 through 0.34.0 (latest at check time, 2026-08-08; re-checked
# against upstream main 2026-09-03). This module has no hard version pin --
# "auto"/"stable"/"latest" all resolve against Kimi's own latest.json at
# runtime -- so there is no single version to key a per-era marker set to the
# way _REPEAT_REMINDER_MARKERS does; unlike that nag wording, this instruction
# has not changed release to release, so one preamble + marker suffices.
# tests/test_kimi_setup.py::test_live_compaction_instruction_marker checks
# upstream main for drift.
_COMPACTION_INSTRUCTION_PREAMBLE = "You are about to run out of context."
_COMPACTION_INSTRUCTION_MARKER = "Write a first-person handoff note"


def kimi_classifier(
    model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
) -> AgentBridgeContext:
    """Classify kimi's auto-compaction summarizer requests as utility, root otherwise.

    Positive match requires the last message to be a ChatMessageUser that
    *opens* with the preamble sentence and carries the marker — tool output
    echoing kimi's own docs/source can't flip a main-thread request to utility
    (the harmful failure direction; a missed match merely reverts to root,
    which no gate acts on differently), and neither can a task prompt that
    merely mentions the marker phrase mid-text (which would otherwise make
    every turn ending in that prompt "utility"). Whitespace is collapsed
    before matching so upstream re-wrapping the template doesn't break it.
    """
    if messages and isinstance(messages[-1], ChatMessageUser):
        text = " ".join(messages[-1].text.split())
        if (
            text.startswith(_COMPACTION_INSTRUCTION_PREAMBLE)
            and _COMPACTION_INSTRUCTION_MARKER in text
        ):
            return AgentBridgeContext("utility")
    return AgentBridgeContext("root")


def build_kimi_filter(filter: GenerateFilter | None) -> ModelFilter:
    """Kimi bridge filter: message cleanup + agent-context classification."""
    delegate = classify_filter(filter, kimi_classifier)

    async def kimi_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        # in place (not via GenerateInput) so the rewritten ids persist in
        # both the recorded ModelEvent input and bridge.state.messages
        _dedupe_tool_call_ids(messages)
        cleaned, changed = _strip_repeat_reminders(messages)
        result = await delegate(model, cleaned, tools, tool_choice, config)
        if result is not None:
            return result
        if changed:
            return GenerateInput(
                input=cleaned, tools=tools, tool_choice=tool_choice, config=config
            )
        return None

    return kimi_filter


@agent
def kimi_code(
    name: str = "Kimi Code",
    description: str = dedent("""
        MoonshotAI Kimi Code terminal coding agent — reads and edits code, runs
        shell commands, searches files, and iterates based on feedback.
    """),
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    mcp_servers: Sequence[MCPServerConfig] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    mcp_ready_timeout: float = DEFAULT_MCP_READY_TIMEOUT,
    centaur: bool | CentaurOptions = False,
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
    home_dir: str | None = None,
    resume_session_id: str | None = None,
) -> Agent:
    """Kimi Code agent.

    Agent that uses [Kimi Code](https://github.com/MoonshotAI/kimi-code)
    running in a sandbox with Inspect model bridging.

    Kimi's model calls are routed through a generated `config.toml` whose
    `openai`-protocol provider points at the Inspect bridge, so the returned
    transcript is the bridge's record of those calls (Kimi CLI stdout is not
    parsed). MCP servers are wired natively via `mcp.json`.

    Use the `attempts` option to enable additional submissions if the initial
    submission(s) are incorrect (by default, no additional attempts are permitted).

    Args:
        name: Agent name (used in multi-agent systems with `as_tool()` and `handoff()`)
        description: Agent description
        system_prompt: Additional system prompt to append
        skills: Additional [skills](https://inspect.aisi.org.uk/tools-standard.html#sec-skill) to make available to the agent.
        mcp_servers: MCP servers to make available to the agent
        bridged_tools: Host-side Inspect tools to expose to the agent via MCP.
            Each BridgedToolsSpec creates an MCP server; plain Tools are
            grouped into one MCP server named `tools`.
        mcp_ready_timeout: Seconds to wait for bridged MCP endpoints to serve
            tools before the agent launch errors.
        centaur: Run in 'centaur' mode, which makes Kimi Code available to an Inspect `human_cli()` agent rather than running it unattended.
        attempts: Configure agent to make multiple attempts
        model: Model name to use for inspect bridge (defaults to main model for task)
        max_context_size: Context window to configure for Kimi. Defaults to the
            bridged model's context length from Inspect model metadata; required
            when that metadata is unavailable.
        model_aliases: Optional mapping of model names to Model instances or model name strings.
        filter: Filter for intercepting bridged model requests
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        disallowed_tools: Tool names to deny via Kimi permission rules
        cwd: Working directory to run kimi within
        env: Environment variables to set for kimi
        user: User to execute kimi with
        sandbox: Optional sandbox environment name
        version: Version of kimi to use. One of:
            - "auto": Use any available version in sandbox, otherwise download latest
            - "sandbox": Use sandbox version (raises RuntimeError if not available)
            - "stable"/"latest": Download and use the latest version
            - "x.x.x": Download and use a specific version
        debug: Trace all debug output.
        home_dir: Directory for Kimi's native sessions and configuration. Defaults
            to a private directory under `$HOME/.kimi-code` in headless mode,
            using an explicit nonempty HOME from env when supplied. Centaur mode
            defaults to the sandbox user's `.kimi-code` directory.
        resume_session_id: Native session ID to resume in headless mode only if
            the active Inspect store has no session ID for this agent instance.
            For Kimi Code, use the `session_<uuid>` directory name.
    """
    # resolve centaur
    if centaur is True:
        centaur = CentaurOptions()
    resume_session_id = validate_resume_session_id(
        resume_session_id,
        headless=centaur is False,
        normalize=partial(normalize_session_uuid, prefix="session_"),
    )

    # resolve the name Kimi sends and the bridge fallback independently: the
    # bridge matches aliases against the raw requested name before stripping
    # the inspect/ prefix from its fallback.
    requested_model = model or "inspect"
    bridge_model = f"inspect/{model}" if model is not None else "inspect"

    # resolve skills / attempts
    resolved_skills = read_skills(skills) if skills is not None else None
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts

    resolved_disallowed = list(disallowed_tools or [])

    # resolve plain Tools into specs once, so bad input fails at construction
    bridged_tools_specs = resolve_bridged_tools(bridged_tools)
    instance_id = uuid4().hex
    session_key = f"kimi_code_session_id_{instance_id}"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("kimi_code()", sandbox)
        if centaur is False:
            check_agent_launch_limits()

        resolved_model = _resolve_model(model=model, model_aliases=model_aliases)
        resolved_max_context_size = _resolve_max_context_size(
            model=resolved_model, max_context_size=max_context_size
        )

        sbox = sandbox_env(sandbox)
        agent_cwd = await resolve_agent_cwd(sbox, user, cwd)
        sandbox_home = join_path(
            agent_cwd,
            await resolve_sandbox_home(
                sbox, user, (env or {}).get("HOME") if centaur is False else None
            ),
        )
        default_home = join_path(sandbox_home, ".kimi-code")
        if centaur is False:
            default_home = join_path(default_home, f"inspect-{instance_id}")
        configured_home = (env or {}).get("KIMI_CODE_HOME") or home_dir
        kimi_home = join_path(agent_cwd, configured_home or default_home)

        prompt, has_assistant_response = build_user_prompt(state.messages)
        session_id = owned_session_id(
            session_key, has_assistant_response, resume_session_id
        )
        resuming = bool(session_id) or has_assistant_response
        if centaur is False and resuming:
            await _require_session(sbox, kimi_home, session_id, user)

        # determine port (shared across all agent types in the sandbox)
        port = next_bridge_port(sbox)

        async with sandbox_agent_bridge(
            state,
            model=bridge_model,
            model_aliases=model_aliases,
            filter=build_kimi_filter(filter),
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            port=port,
            bridged_tools=bridged_tools_specs,
            # granted unconditionally to preserve today's behaviour; a grant is
            # inert unless the CLI declares a native web tool
            web_search=True,
        ) as bridge:
            # install kimi in sandbox
            kimi_binary = await ensure_agent_binary_installed(
                kimi_code_binary_source(), version, user, sbox
            )

            # combine static mcp configs with bridged tools' mcp servers
            all_mcp_servers = list(mcp_servers or []) + list(bridge.mcp_server_configs)

            await sbox.exec(["mkdir", "-p", kimi_home], user=user)

            # Kimi reads both files from KIMI_CODE_HOME. Keep the same launch
            # path even when the caller's home starts empty.
            launch_home = kimi_home
            profile_home = None
            if centaur or configured_home:
                profile_home = kimi_home
                launch_home = join_path(kimi_home, "inspect")
            elif (env or {}).get("HOME"):
                profile_home = join_path(sandbox_home, ".kimi-code")

            # Kimi ranks the launch home's skills/ above $HOME/.agents/skills and
            # extra_skill_dirs, so a supplied skill still replaces a profile
            # skill of the same name, as it did when main wrote into the profile.
            skills_dir = join_path(launch_home, "skills")

            config = {}
            mcp = {}
            if profile_home:
                await _link_profile(
                    sbox,
                    profile_home,
                    launch_home,
                    user,
                    link_sessions=launch_home != kimi_home,
                    supplied_skills=[skill.name for skill in resolved_skills or []],
                )
                try:
                    config = tomllib.loads(
                        await sbox.read_file(f"{profile_home}/config.toml", user=user)
                    )
                except FileNotFoundError:
                    pass
                except tomllib.TOMLDecodeError as ex:
                    raise RuntimeError(
                        f"Cannot parse Kimi settings at {profile_home}/config.toml: {ex}"
                    ) from ex
                try:
                    mcp = json.loads(
                        await sbox.read_file(f"{profile_home}/mcp.json", user=user)
                    )
                except (FileNotFoundError, json.JSONDecodeError):
                    # Kimi ignores malformed MCP files. Stripping comments here
                    # could activate servers the CLI itself would never start.
                    pass
            if resolved_skills is not None:
                await install_skills(resolved_skills, sbox, user, skills_dir)
            await sbox.write_file(
                f"{launch_home}/config.toml",
                _config_toml(
                    config=config,
                    port=bridge.port,
                    mcp_servers=all_mcp_servers,
                    disallowed_tools=resolved_disallowed,
                    extra_skill_dirs=[skills_dir]
                    if resolved_skills is not None
                    else [],
                    model=requested_model,
                    max_context_size=resolved_max_context_size,
                ),
                user=user,
            )
            await sbox.write_file(
                f"{launch_home}/mcp.json", _mcp_json(all_mcp_servers, mcp), user=user
            )

            cmd = [kimi_binary]
            # kimi rejects --output-format outside -p (prompt) mode, so keep the
            # centaur alias (interactive) free of it
            if centaur is False:
                cmd.extend(["--output-format", "text"])

            # Kimi starts its first turn after at most 2 s of MCP discovery
            # (`startup_wait_ms`), leaving out tools still connecting. The model
            # can still call such a tool by its guessable name, and Kimi runs it
            # once connected, but the bridge denies a bridged host tool the
            # model was never offered. Wait for discovery to settle instead, up
            # to Kimi's own 30 s per-server startup timeout.
            agent_env = (
                {"KIMI_MCP_STARTUP_WAIT_MS": "30000"}
                | (env or {})
                | {"HOME": sandbox_home, "KIMI_CODE_HOME": launch_home}
            )

            # Compute bridged HTTP configs once at the outer scope so both the
            # centaur and non-centaur paths use the same gated set. The
            # pre-launch gate fails fast, with a clear error, on a bridge that
            # never serves its tools.
            _http_mcp_configs = [
                c
                for c in bridge.mcp_server_configs
                if isinstance(c, MCPServerConfigHTTP)
            ]
            if _http_mcp_configs:
                await wait_for_mcp_endpoints(
                    _http_mcp_configs,
                    bridge,
                    sandbox=sandbox,
                    timeout=mcp_ready_timeout,
                    required=True,
                )

            if centaur:
                await _run_kimi_code_centaur(
                    options=centaur,
                    kimi_cmd=cmd,
                    agent_env=agent_env,
                    state=state,
                )
            else:
                debug_output: list[str] = []
                agent_prompt = prompt
                attempt_count = 0
                profile: str | None = None
                existing_journals: set[str] = set()
                if not resuming:
                    existing_journals = await _session_journals(sbox, kimi_home, user)
                    system_messages = system_texts(state.messages, system_prompt)
                    if system_messages:
                        profiles = join_path(kimi_home, "profiles")
                        await sbox.exec(["mkdir", "-p", profiles], user=user)
                        profile = join_path(profiles, f"{uuid4().hex}.md")
                        # Kimi's single-pass renderer expands role_additional to
                        # empty, leaving caller-provided template syntax literal.
                        instructions = "\n\n".join(system_messages).replace(
                            "${", "$${role_additional}{"
                        )
                        await sbox.write_file(
                            profile,
                            "---\nname: inspect-main\ndescription: Inspect SWE\n---\n"
                            f"${{base_prompt}}\n\n{instructions}\n",
                            user=user,
                        )

                while True:
                    agent_cmd = cmd.copy()
                    if session_id is not None:
                        agent_cmd.extend(["--session", session_id])
                    elif profile is not None:
                        agent_cmd.extend(["--agent-file", profile])
                    # Kimi 2.11 accepts an optional prompt value and otherwise
                    # parses the first item of a Markdown list as an option.
                    agent_cmd.append(f"--prompt={agent_prompt}")

                    # Retry-loop gate: fires ONLY when this loop is actually
                    # retrying (attempt_count > 0), so the cold-start
                    # pre-centaur gate is not paid for twice on the first
                    # iteration.
                    if _http_mcp_configs and attempt_count > 0:
                        await wait_for_mcp_endpoints(
                            _http_mcp_configs,
                            bridge,
                            sandbox=sandbox,
                            timeout=mcp_ready_timeout,
                            required=True,
                        )

                    if session_id is not None:
                        await _require_session(sbox, kimi_home, session_id, user)
                    check_agent_launch_limits()
                    result = await sbox.exec_remote(
                        cmd=["bash", "-c", 'exec 0</dev/null; "$@"', "bash"]
                        + agent_cmd,
                        options=ExecRemoteAwaitableOptions(
                            cwd=agent_cwd,
                            env=agent_env,
                            user=user,
                            concurrency=False,
                        ),
                        stream=False,
                    )

                    if debug:
                        debug_output.append(result.stdout)
                        debug_output.append(result.stderr)

                    if not result.success:
                        raise RuntimeError(
                            f"Error executing kimi code agent {result.returncode}:\n"
                            f"stdout: {result.stdout}\nstderr: {result.stderr}"
                        )

                    if session_id is None:
                        journals = await _session_journals(sbox, kimi_home, user)
                        created = journals - existing_journals
                        if len(created) != 1:
                            raise RuntimeError(
                                "Cannot identify Kimi's newly created session."
                            )
                        session_id = PurePosixPath(created.pop()).parents[2].name
                    store().set(session_key, session_id)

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
                        agent_prompt = await attempts.incorrect_message(
                            bridge.state, answer_scores
                        )
                    else:
                        agent_prompt = attempts.incorrect_message

                if debug:
                    debug_output.insert(0, "Kimi Code Debug Output:")
                    trace("\n".join(debug_output))

        return bridge.state

    return agent_with(execute, name=name, description=description)


async def _session_journals(
    sandbox: SandboxEnvironment,
    kimi_home: str,
    user: str | None,
    session_id: str = "session_*",
) -> set[str]:
    output = await find_session_files(
        sandbox,
        "Kimi",
        join_path(kimi_home, "sessions"),
        ["-type", "f", "-path", f"*/{session_id}/agents/main/wire.jsonl", "-print"],
        user,
    )
    return set(output.splitlines())


async def _require_session(
    sandbox: SandboxEnvironment,
    kimi_home: str,
    session_id: str | None,
    user: str | None,
) -> None:
    if not session_id:
        raise missing_session_error("Kimi")
    journals = await _session_journals(sandbox, kimi_home, user, session_id)
    if not journals:
        raise missing_session_error("Kimi", session_id)
    if len(journals) > 1:
        raise RuntimeError(f"Cannot resume Kimi: session {session_id} is ambiguous.")
    (journal,) = journals
    state_file = PurePosixPath(journal).parents[2] / "state.json"
    if not (await sandbox.exec(["test", "-f", str(state_file)], user=user)).success:
        raise missing_session_error("Kimi", session_id)


def _contains_repeat_reminder(text: str) -> bool:
    return any(marker in text for marker in _REPEAT_REMINDER_MARKERS)


def _strip_repeat_reminders(
    messages: list[ChatMessage],
) -> tuple[list[ChatMessage], bool]:
    if not any(_contains_repeat_reminder(m.text) for m in messages):
        return messages, False
    cleaned: list[ChatMessage] = []
    for message in messages:
        if not _contains_repeat_reminder(message.text):
            cleaned.append(message)
            continue
        if isinstance(message.content, str):
            new_text = _REPEAT_REMINDER_RE.sub("", message.content).strip()
            # Dropping a tool/assistant message would orphan a tool-call pairing;
            # only user/system messages are safe to drop when they become empty.
            if not new_text and isinstance(
                message, (ChatMessageUser, ChatMessageSystem)
            ):
                continue
            cleaned.append(message.model_copy(update={"content": new_text}))
        else:
            new_content = [
                item.model_copy(
                    update={"text": _REPEAT_REMINDER_RE.sub("", item.text).strip()}
                )
                if isinstance(item, ContentText)
                else item
                for item in message.content
            ]
            cleaned.append(message.model_copy(update={"content": new_content}))
    # AgentBridge tracks the original input list after generation, so update it
    # in place to keep reminders out of both model input and returned state.
    messages[:] = cleaned
    return messages, True


_DEDUPE_SUFFIX_RE = re.compile(r"__u\d+$")


def _dedupe_tool_call_ids(messages: list[ChatMessage]) -> None:
    # Kimi Code assigns tool_call_ids of the form `functions_<tool>_<n>` whose
    # counter resets, so the same id (e.g. `functions_Bash_0`) recurs within a
    # session — and, in a long enough session, within a single request, which a
    # provider can reject or mispair. Transcript viewers that thread
    # assistant-call<->tool-result on tool_call_id alone also collapse every
    # reuse of an id into one node, rendering the linear chain as a spurious
    # tree. Rewrite repeated ids in place to be unique within the request while
    # preserving pairing: the k-th tool result for an original id maps (FIFO)
    # to the k-th assistant call bearing that id. The first use of an id keeps
    # it, so ids that are already unique still match the ones the model
    # generated. Kimi resends the full history each request, so the rewrite is
    # deterministic across requests; ids that are already unique pass through
    # untouched, which also keeps it idempotent across bridge retries.
    pending: dict[str, list[str]] = {}
    used: set[str] = set()
    counter = 0
    for message in messages:
        if isinstance(message, ChatMessageAssistant) and message.tool_calls:
            for tool_call in message.tool_calls:
                original = tool_call.id
                base = _DEDUPE_SUFFIX_RE.sub("", original)
                unique_id = original
                while unique_id in used:
                    unique_id = f"{base}__u{counter}"
                    counter += 1
                used.add(unique_id)
                tool_call.id = unique_id
                pending.setdefault(original, []).append(unique_id)
        elif isinstance(message, ChatMessageTool) and message.tool_call_id is not None:
            queue = pending.get(message.tool_call_id)
            if queue:
                message.tool_call_id = queue.pop(0)


async def _link_profile(
    sandbox: SandboxEnvironment,
    home: str,
    launch: str,
    user: str | None,
    *,
    link_sessions: bool,
    supplied_skills: Sequence[str] = (),
) -> None:
    await sandbox.exec(["mkdir", "-p", launch], user=user)
    if link_sessions:
        sessions = join_path(home, "sessions")
        await sandbox.exec(["mkdir", "-p", sessions], user=user)
        link = await sandbox.exec(
            ["ln", "-sfnT", sessions, f"{launch}/sessions"], user=user
        )
        if not link.success:
            raise RuntimeError(f"Cannot link Kimi sessions: {link.stderr.strip()}")

    result = await sandbox.exec(
        [
            "sh",
            "-ec",
            """
        home=$1 launch=$2
        shift 2
        for name in hooks agents AGENTS.md SYSTEM.md workspace-trust; do
            if [ -e "$home/$name" ]; then
                ln -sfnT "$home/$name" "$launch/$name"
            fi
        done
        # Rebuild the launch home's skills/ from links to each profile skill,
        # leaving out the supplied names, so the install that follows writes
        # beside the profile's skills and never through a link into them.
        rm -rf "$launch/skills"
        if [ -d "$home/skills" ]; then
            mkdir -p "$launch/skills"
            for entry in "$home"/skills/*; do
                name=${entry##*/}
                for supplied in "$@"; do
                    [ "$name" != "$supplied" ] || continue 2
                done
                if [ -e "$entry" ]; then
                    ln -sfnT "$entry" "$launch/skills/$name"
                fi
            done
        fi
        """,
            "sh",
            home,
            launch,
            *supplied_skills,
        ],
        user=user,
    )
    if not result.success:
        raise RuntimeError(f"Cannot link Kimi profile: {result.stderr.strip()}")


def _mcp_json(
    mcp_servers: Sequence[MCPServerConfig], config: dict[str, Any] | None = None
) -> str:
    # kimi's mcp.json accepts stdio, http, and sse servers, discriminated by a
    # `transport` field that maps directly from the inspect config types.
    if config is None:
        config = {}
    servers = config.setdefault("mcpServers", {})
    for server in mcp_servers:
        entry: dict[str, object]
        if isinstance(server, MCPServerConfigStdio):
            entry = {
                "transport": "stdio",
                "command": server.command,
                "args": list(server.args),
            }
            if server.env:
                entry["env"] = dict(server.env)
            if server.cwd is not None:
                entry["cwd"] = str(server.cwd)
        elif isinstance(server, MCPServerConfigHTTP):
            entry = {"transport": server.type, "url": server.url}
            if server.headers:
                entry["headers"] = dict(server.headers)
        else:
            raise ValueError(
                f"Unsupported MCP server config type: {type(server).__name__}"
            )
        if server.tools != "all":
            entry["enabledTools"] = list(server.tools)
        servers[server.name] = entry
    return json.dumps(config, indent=2)


def _resolve_model(
    *, model: str | None, model_aliases: dict[str, str | Model] | None
) -> Model:
    requested_model = model or "inspect"
    bridge_model = f"inspect/{model}" if model is not None else "inspect"
    return resolve_inspect_model(requested_model, model_aliases, bridge_model)


def _resolve_max_context_size(*, model: Model, max_context_size: int | None) -> int:
    if max_context_size is not None:
        if max_context_size <= 0:
            raise ValueError("max_context_size must be a positive integer")
        return max_context_size

    model_info = get_model_info(model)
    if model_info is None or model_info.context_length is None:
        raise ValueError(
            f"Context length metadata is unavailable for model "
            f"{model.name!r}; pass max_context_size explicitly."
        )
    if model_info.context_length <= 0:
        raise ValueError(
            f"Context length metadata for model {model.name!r} must be "
            "positive; pass max_context_size explicitly."
        )
    return model_info.context_length


def _config_toml(
    *,
    port: int,
    mcp_servers: Sequence[MCPServerConfig],
    disallowed_tools: Sequence[str],
    extra_skill_dirs: Sequence[str],
    model: str,
    max_context_size: int,
    config: dict[str, Any] | None = None,
) -> str:
    if config is None:
        config = {}
    config.update(default_model="bridge", telemetry=False)
    if extra_skill_dirs:
        config.setdefault("extra_skill_dirs", []).extend(extra_skill_dirs)
    config.setdefault("providers", {})["bridge"] = {
        "type": "openai",
        "base_url": f"http://localhost:{port}/v1",
        "api_key": "sk-none",
    }
    config.setdefault("models", {})["bridge"] = {
        "provider": "bridge",
        "model": model,
        "max_context_size": max_context_size,
    }
    # Preserve the caller's permission rules. Kimi gives denials precedence
    # over the auto-approval of the bridge's MCP tools in prompt mode.
    if mcp_servers or disallowed_tools:
        rules = config.setdefault("permission", {}).setdefault("rules", [])
        for server in mcp_servers:
            rules.append({"decision": "allow", "pattern": f"mcp__{server.name}__*"})
        for tool in disallowed_tools:
            rules.append({"decision": "deny", "pattern": tool})

    return "".join(
        f"{quote_toml_key(key)} = {_format_value(value)}\n"
        for key, value in config.items()
    )


async def _run_kimi_code_centaur(
    options: CentaurOptions,
    kimi_cmd: list[str],
    agent_env: dict[str, str],
    state: AgentState,
) -> None:
    instructions = (
        "Kimi Code:\n\n"
        " - You may also use Kimi Code via the 'kimi' command.\n"
        " - Use 'kimi --continue' if you need to resume a previous kimi session."
    )
    # only export vars needed for the kimi alias, not HOME which would break
    # human_cli.
    centaur_env = {k: v for k, v in agent_env.items() if k != "HOME"}
    agent_env_vars = [f"export {k}={shlex.quote(v)}" for k, v in centaur_env.items()]
    alias_cmd = shlex.join(kimi_cmd)
    alias_cmd = "alias kimi='" + alias_cmd.replace("'", "'\\''") + "'"
    bashrc = "\n".join(agent_env_vars + ["", alias_cmd])

    await run_centaur(options, instructions, bashrc, state)

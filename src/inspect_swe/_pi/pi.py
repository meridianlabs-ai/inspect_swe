import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from uuid import uuid4

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentBridgeContext,
    AgentState,
    agent,
    agent_with,
    current_agent_bridge_context,
    sandbox_agent_bridge,
)
from inspect_ai.agent._bridge.util import resolve_inspect_model
from inspect_ai.event import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    GenerateFilter,
    GenerateInput,
    Model,
    ModelOutput,
    StopReason,
    get_model_info,
)
from inspect_ai.scorer import score
from inspect_ai.tool import Skill, ToolChoice, ToolInfo, install_skills, read_skills
from inspect_ai.util import SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions

from inspect_swe._util._async import is_callable_coroutine
from inspect_swe._util.agentbinary import ensure_agent_binary_installed
from inspect_swe._util.agentcontext import ModelFilter, classify_filter
from inspect_swe._util.centaur import CentaurOptions, run_centaur
from inspect_swe._util.identity import refuse_sandbox_identity
from inspect_swe._util.messages import build_user_prompt, system_texts
from inspect_swe._util.model_event_sink import in_filter_generation, mark_started
from inspect_swe._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
    sandbox_exec,
)
from inspect_swe._util.session import (
    check_reported_session_id,
    missing_session_error,
    normalize_session_uuid,
    validate_resume_session_id,
)
from inspect_swe._util.trace import trace

from .agentbinary import pi_binary_source
from .config import (
    pi_command,
    pi_environment,
    pi_models_json,
    pi_result_error,
    pi_session_header,
)

_SUMMARY_SYSTEM_PREFIX = "You are a context summarization assistant."


def pi_classifier(
    model: Model | None, messages: list[ChatMessage], tools: list[ToolInfo]
) -> AgentBridgeContext:
    # Pi 1.5.2 sends a standalone system/user pair without tools for both
    # compaction and branch summaries. Do not match markers in conversation text.
    if (
        not tools
        and len(messages) == 2
        and isinstance(messages[0], ChatMessageSystem)
        and messages[0].text.startswith(_SUMMARY_SYSTEM_PREFIX)
        and isinstance(messages[1], ChatMessageUser)
        and messages[1].text.startswith("<conversation>\n")
    ):
        return AgentBridgeContext("utility")
    return AgentBridgeContext("root")


class PiEventSink:
    def __init__(self) -> None:
        self.last_stop_reason: StopReason | None = None

    def _is_root(self, event: ModelEvent) -> bool:
        context = current_agent_bridge_context()
        return (
            context.kind == "root"
            if context is not None
            else pi_classifier(model=None, messages=event.input, tools=event.tools).kind
            == "root"
        )

    def on_start(self, input: list[ChatMessage]) -> str | None:
        mark_started(sink=self)
        return None

    def on_pending(self, event: ModelEvent) -> None:
        if self._is_root(event=event):
            self.last_stop_reason = None
        transcript()._event(event)

    def on_filter_output(
        self, messages: list[ChatMessage], output: ModelOutput
    ) -> None:
        context = current_agent_bridge_context()
        if context is not None and context.kind == "root":
            self.last_stop_reason = output.stop_reason if output.choices else None

    def on_complete(self, event: ModelEvent) -> None:
        if event.error:
            self.last_stop_reason = None
        elif not in_filter_generation(sink=self) and self._is_root(event=event):
            self.last_stop_reason = (
                event.output.stop_reason
                if event.output and event.output.choices
                else None
            )
        transcript()._event_updated(event)


def pi_request_filter(
    *, user_filter: GenerateFilter | None, sink: PiEventSink
) -> ModelFilter:
    classified = classify_filter(
        user_filter=user_filter,
        classify=pi_classifier,
        on_filter_output=sink.on_filter_output,
        sink=sink,
    )

    async def pi_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        if pi_classifier(model=model, messages=messages, tools=tools).kind == "root":
            sink.last_stop_reason = None
        try:
            return await classified(model, messages, tools, tool_choice, config)
        except Exception:
            sink.last_stop_reason = None
            raise

    return pi_filter


@agent
def pi(
    name: str = "Pi",
    description: str = "Terminal coding agent that reads and edits files and runs shell commands.",
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    agents_md: str | None = None,
    centaur: bool | CentaurOptions = False,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    debug: bool = False,
    thinking: Literal[
        "off", "minimal", "low", "medium", "high", "xhigh", "max"
    ] = "off",
    max_context_size: int | None = None,
    resume_session_id: str | None = None,
) -> Agent:
    """Pi coding agent running in a sandbox with Inspect model bridging.

    Pi's built-in tools run without approval prompts. Model calls use the
    Inspect bridge's OpenAI Chat Completions endpoint, not Pi's provider
    credentials. MCP servers and bridged tools are not supported.

    Args:
        name: Agent name for multi-agent systems.
        description: Agent description.
        system_prompt: Instructions to append to Pi's default system prompt.
        skills: Additional Inspect skills to install for Pi.
        agents_md: Contents of a global AGENTS.md, written to Pi's agent
            directory. Pi also loads AGENTS.md and CLAUDE.md files from its working
            directory and the directories above it.
        centaur: Make Pi available to an Inspect human_cli agent.
        attempts: Number of scored attempts, or an AgentAttempts configuration.
        model: Inspect model name; defaults to the task's main model.
        model_aliases: Mapping of requested model names to Inspect models.
        filter: Filter for intercepting bridged model requests.
        retry_refusals: Number of times to retry refusals.
        cwd: Working directory in the sandbox.
        env: Additional sandbox environment variables. Pi's config directory
            and offline settings are reserved and cannot be overridden.
        user: Sandbox user to run Pi as.
        sandbox: Optional sandbox environment name.
        version: "auto" uses an installed Pi or downloads the latest release;
            "sandbox" requires an installed Pi; "stable" and "latest" download
            the latest release; a version number pins a release.
        debug: Include CLI output in the debug trace.
        thinking: Pi thinking level. "off" sends no reasoning effort, leaving
            Inspect and provider defaults in effect. Other levels are forwarded
            through the bridge and require a model that supports reasoning.
        max_context_size: Context window for Pi's compaction. Defaults to Inspect
            model metadata; required when the model has no context metadata.
        resume_session_id: Native session ID to resume in headless mode only if
            the active Inspect store has no session ID for this agent instance.
    """
    if thinking not in ("off", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"Unsupported Pi thinking level: {thinking}")
    if max_context_size is not None and max_context_size <= 0:
        raise ValueError("max_context_size must be positive")
    if centaur is True:
        centaur = CentaurOptions()
    resume_session_id = validate_resume_session_id(
        resume_session_id, headless=centaur is False
    )
    configured_skills = (
        read_skills(skills=skills)
        if skills is not None and resume_session_id is None
        else None
    )
    attempts = (
        AgentAttempts(attempts=attempts) if isinstance(attempts, int) else attempts
    )
    if attempts.attempts < 1:
        raise ValueError("attempts must be at least 1")
    requested_model = model or "inspect"
    bridge_model = f"inspect/{model}" if model is not None else "inspect"
    session_key = f"pi_session_{uuid4().hex}"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity(agent="pi()", sandbox=sandbox)
        if not centaur:
            check_agent_launch_limits()
        prompt, has_assistant_response = build_user_prompt(messages=state.messages)
        recorded_session: dict[str, str] | None = store().get(session_key)
        session = recorded_session if has_assistant_response else None
        attached_id = (
            resume_session_id
            if recorded_session is None
            or (session is not None and session.get("id") == resume_session_id)
            else None
        )
        if session is None and has_assistant_response and attached_id is None:
            raise missing_session_error("Pi")
        resuming = session is not None or attached_id is not None
        resolved_skills = configured_skills
        if attached_id is None and resume_session_id is not None and skills is not None:
            resolved_skills = read_skills(skills=skills)
        sbox = sandbox_env(name=sandbox)
        agent_cwd = await resolve_agent_cwd(sandbox=sbox, user=user, cwd=cwd)
        resolved_model = resolve_inspect_model(
            model_name=requested_model,
            model_aliases=model_aliases,
            fallback_model=bridge_model,
        )
        model_info = get_model_info(model=resolved_model)
        context_size = max_context_size or (
            model_info.context_length if model_info else None
        )
        if context_size is None or context_size <= 0:
            raise ValueError(
                "Context length metadata is unavailable; pass max_context_size to pi()."
            )
        max_tokens = min(
            resolved_model.config.max_tokens
            or (model_info.output_tokens if model_info else None)
            or 16384,
            context_size,
        )

        # Keep each agent's config and session separate, including within one sample.
        if session is None and attached_id is not None:
            session = await _attach_session(sbox, attached_id, user)
        elif session is None:
            directory = await sandbox_exec(
                sbox, "mktemp -d /tmp/inspect-pi-XXXXXXXX", user=user
            )
            session = {
                "directory": directory,
                "system_prompt": "\n\n".join(
                    system_texts(state.messages, system_prompt)
                ),
            }
            await sbox.write_file(
                file=f"{session['directory']}/session.jsonl",
                contents=pi_session_header(cwd=agent_cwd),
                user=user,
            )
            await sbox.write_file(
                file=f"{directory}/system.txt",
                contents=session["system_prompt"],
                user=user,
            )
        else:
            await _require_session(sbox, session["directory"], user)
        pi_dir = session["directory"]
        sink = PiEventSink()
        pi_filter = pi_request_filter(user_filter=filter, sink=sink)

        port = next_bridge_port(sbox)
        async with sandbox_agent_bridge(
            state=state,
            model=bridge_model,
            model_aliases=(model_aliases or {}) | {resolved_model.name: resolved_model},
            filter=pi_filter,
            model_event_sink=sink,
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            forward_generation_config=True,
            port=port,
        ) as bridge:
            pi_binary = await ensure_agent_binary_installed(
                source=pi_binary_source(), sandbox=sbox, version=version, user=user
            )
            await sbox.write_file(
                file=f"{pi_dir}/models.json",
                contents=pi_models_json(
                    port=bridge.port,
                    model=resolved_model.name,
                    context_size=context_size,
                    max_tokens=max_tokens,
                    reasoning=thinking != "off",
                ),
                user=user,
            )
            await sbox.write_file(
                file=f"{pi_dir}/settings.json",
                contents=json.dumps(
                    {
                        "retry": {"enabled": False},
                        # The bridge returns whole responses, so a long generation
                        # looks idle to Pi. Inspect enforces model call timeouts.
                        # Bun has its own idle timeout too; see agent_env below.
                        "httpIdleTimeoutMs": 0,
                        "compaction": {"reserveTokens": min(16384, context_size // 4)},
                    }
                ),
                user=user,
            )
            if agents_md is not None and attached_id is None:
                await sbox.write_file(
                    file=f"{pi_dir}/AGENTS.md", contents=agents_md, user=user
                )
            cmd = pi_command(
                binary=pi_binary,
                directory=pi_dir,
                model=resolved_model.name,
                thinking=thinking,
            )
            # Pi rebuilds its system prompt on each launch. Reapply only the original
            # instructions, never the full Pi prompt captured by the bridge.
            if session["system_prompt"]:
                system_file = f"{pi_dir}/system.txt"
                if resuming and attached_id is None:
                    await sbox.write_file(
                        file=system_file, contents=session["system_prompt"], user=user
                    )
                cmd.extend(["--append-system-prompt", system_file])
            skills_dir = f"{pi_dir}/skills"
            if resolved_skills is not None:
                await install_skills(
                    skills=resolved_skills, sandbox=sbox, user=user, dir=skills_dir
                )
            if resolved_skills is not None or (
                attached_id is not None
                and (await sbox.exec(["test", "-d", skills_dir], user=user)).success
            ):
                cmd.extend(["--skill", skills_dir])
            agent_env = pi_environment(directory=pi_dir, env=env)
            if centaur:
                exports = [
                    f"export {key}={shlex.quote(s)}" for key, s in agent_env.items()
                ]
                alias = f"alias pi={shlex.quote(shlex.join(cmd))}"
                await run_centaur(
                    options=centaur,
                    instructions="Use 'pi' to run the Pi coding agent. Repeated calls resume the same session. Pi tools run without approval prompts.",
                    bashrc="\n".join([*exports, alias]),
                    state=state,
                )
                store().set(key=session_key, value=session)
            else:
                native_id = attached_id or session.get("id")
                for attempt in range(attempts.attempts):
                    sink.last_stop_reason = None
                    # Stdin avoids argv limits and Pi's @file argument expansion.
                    prompt_file = f"{pi_dir}/prompt.txt"
                    await sbox.write_file(file=prompt_file, contents=prompt, user=user)
                    if attached_id is not None:
                        await _read_session_instructions(
                            sbox, pi_dir, attached_id, user
                        )
                    if resuming or attempt > 0:
                        if native_id is None:
                            raise missing_session_error("Pi")
                        await _require_session(sbox, pi_dir, user, native_id)
                    check_agent_launch_limits()
                    result = await sbox.exec_remote(
                        cmd=[
                            "bash",
                            "-c",
                            'prompt=$1; shift; exec "$@" < "$prompt"',
                            "bash",
                            prompt_file,
                            *cmd,
                            "--print",
                            "--mode",
                            "json",
                        ],
                        options=ExecRemoteAwaitableOptions(
                            cwd=agent_cwd, env=agent_env, user=user, concurrency=False
                        ),
                        stream=False,
                    )
                    if debug:
                        trace(
                            message=f"Pi Debug Output:\n{result.stdout}\n{result.stderr}"
                        )
                    error = pi_result_error(stdout=result.stdout)
                    if (
                        not result.success or error
                    ) and sink.last_stop_reason != "content_filter":
                        detail = result.stderr or error or result.stdout or "No output"
                        raise RuntimeError(
                            f"Error executing Pi agent {result.returncode}: {detail[:2000]}"
                        )
                    if native_id is None:
                        # Pi can replace the seeded UUID on the first accepted turn.
                        journal = f"{pi_dir}/session.jsonl"
                        native_id = await _journal_session_id(sbox, journal, user)
                        if native_id is None:
                            raise missing_session_error("Pi", journal)
                    session["id"] = native_id
                    # Keep the previous owner until a launch produces a scoreable turn.
                    store().set(key=session_key, value=session)
                    if attempt + 1 >= attempts.attempts:
                        break
                    answer_scores = await score(conversation=bridge.state)
                    if attempts.score_value(answer_scores[0].value) == 1.0:
                        break
                    if callable(attempts.incorrect_message):
                        if not is_callable_coroutine(
                            func_or_cls=attempts.incorrect_message
                        ):
                            raise ValueError(
                                "The incorrect_message function must be async."
                            )
                        prompt = await attempts.incorrect_message(
                            bridge.state, answer_scores
                        )
                    else:
                        prompt = attempts.incorrect_message
        return bridge.state

    return agent_with(agent=execute, name=name, description=description)


async def _attach_session(
    sandbox: SandboxEnvironment, session_id: str, user: str | None
) -> dict[str, str]:
    # Pi can replace the seeded UUID on its first turn. The native header is
    # authoritative. Search only the caller's Inspect-managed directories.
    directories = await sandbox_exec(
        sandbox,
        """find /tmp -mindepth 1 -maxdepth 1 -type d -name 'inspect-pi-*' -uid "$(id -u)" -print0""",
        user=user,
    )
    matches: list[str] = []
    for directory in filter(None, directories.split("\0")):
        journal = f"{directory}/session.jsonl"
        if not (await sandbox.exec(["test", "-f", journal], user=user)).success:
            continue
        if await _journal_session_id(sandbox, journal, user) == session_id:
            matches.append(directory)
    if not matches:
        raise missing_session_error("Pi", session_id)
    if len(matches) > 1:
        raise RuntimeError(
            f"Cannot resume Pi: session {session_id} matches multiple journals."
        )
    (directory,) = matches
    instructions = await _read_session_instructions(
        sandbox, directory, session_id, user
    )
    return {"directory": directory, "system_prompt": instructions}


async def _journal_session_id(
    sandbox: SandboxEnvironment, journal: str, user: str | None
) -> str | None:
    header = await sandbox_exec(
        sandbox, f"head -n 1 -- {shlex.quote(journal)}", user=user
    )
    try:
        record = json.loads(header)
        if (
            isinstance(record, dict)
            and record.get("type") == "session"
            and isinstance(session_id := record.get("id"), str)
        ):
            return normalize_session_uuid(session_id)
    except ValueError:
        return None
    return None


async def _read_session_instructions(
    sandbox: SandboxEnvironment, directory: str, session_id: str, user: str | None
) -> str:
    try:
        return await sandbox.read_file(f"{directory}/system.txt", user=user)
    except FileNotFoundError as ex:
        raise RuntimeError(
            f"Cannot resume Pi: saved system instructions for session {session_id} are missing."
        ) from ex


async def _require_session(
    sandbox: SandboxEnvironment,
    directory: str,
    user: str | None,
    session_id: str | None = None,
) -> None:
    session_file = f"{directory}/session.jsonl"
    result = await sandbox.exec(["test", "-f", session_file], user=user)
    if not result.success:
        raise missing_session_error("Pi", session_file)
    if session_id is not None:
        journal_id = await _journal_session_id(sandbox, session_file, user)
        if journal_id is None:
            raise missing_session_error("Pi", session_id)
        check_reported_session_id("Pi", session_id, journal_id)

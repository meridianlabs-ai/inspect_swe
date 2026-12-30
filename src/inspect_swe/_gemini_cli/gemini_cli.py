import json
import re
import shlex
from pathlib import Path, PurePosixPath
from textwrap import dedent
from typing import Any, Literal, Sequence
from uuid import uuid4

from inspect_ai.agent import (
    Agent,
    AgentAttempts,
    AgentState,
    BridgedToolsSpec,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.model import GenerateFilter, Model
from inspect_ai.scorer import score
from inspect_ai.tool import MCPServerConfig, Skill, Tool, install_skills, read_skills
from inspect_ai.tool._mcp._config import MCPServerConfigHTTP
from inspect_ai.util import ExecRemoteStreamingOptions, SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env

from inspect_swe._util._async import is_callable_coroutine
from inspect_swe._util.agentcontext import (
    ModelFilter,
    classify_filter,
    slug_map_classifier,
)
from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.centaur import CentaurOptions, run_centaur
from inspect_swe._util.identity import refuse_sandbox_identity
from inspect_swe._util.jsonl_stream import collect_jsonl_output
from inspect_swe._util.mcp_ready import (
    DEFAULT_MCP_READY_TIMEOUT,
    wait_for_mcp_endpoints,
)
from inspect_swe._util.messages import build_user_prompt, system_texts
from inspect_swe._util.path import join_path
from inspect_swe._util.sandbox import (
    check_agent_launch_limits,
    next_bridge_port,
    resolve_agent_cwd,
    resolve_sandbox_home,
)
from inspect_swe._util.session import (
    check_reported_session_id,
    missing_session_error,
    normalize_session_uuid,
    owned_session_id,
    session_lookup_output,
    validate_resume_session_id,
)
from inspect_swe._util.trace import trace

from .agentbinary import ensure_gemini_cli_setup, ensure_gemini_runtime
from .models import (
    GEMINI_CONCRETE_MODEL_TARGETS,
    GEMINI_PRIMARY_ALIAS_TARGETS,
    GEMINI_UTILITY_MODEL_KINDS,
)


def build_gemini_filter(
    filter: GenerateFilter | None, gemini_model: str
) -> ModelFilter:
    """Gemini CLI bridge filter: agent-context classification by requested slug.

    ``gemini_model`` is the exact ``--model`` value passed to the CLI. The
    root slugs are that value plus, when it is one of gemini-cli's primary
    aliases (``auto``, ``pro``, ``flash``, ...), every concrete slug the alias
    can resolve to before the request reaches the wire
    (``GEMINI_PRIMARY_ALIAS_TARGETS``) -- the bridge never sees ``"flash"``,
    only ``gemini-3-flash-preview``/``gemini-3.5-flash``/``gemini-2.5-flash``.
    A concrete id gets the same treatment (``GEMINI_CONCRETE_MODEL_TARGETS``):
    gemini-cli promotes e.g. ``gemini-3.1-flash-lite`` to
    ``gemini-3.5-flash-lite`` before the wire.
    Anything gemini-cli's internal utility calls resolve to (see
    ``models.py``) is classified "utility" instead.

    When a root slug is itself one of those utility slugs -- the presented
    model is ``gemini-3-pro-preview``, ``flash`` resolves to
    ``gemini-3-flash-preview``, or ``gemini-3.1-flash-lite`` is promoted to
    ``gemini-3.5-flash-lite`` -- utility calls under that slug are
    indistinguishable from main-thread traffic and classify "root". That is
    the under-attribution ``models.py`` documents, the best a slug-only
    classifier can do, and the harmless direction: the alternative (keying
    on the raw alias) would classify the real root thread "utility" for the
    whole episode. Each such slug is dropped from the kind map here rather
    than left for `slug_map_classifier` to warn about on every sample.
    """
    root_slugs = {
        gemini_model,
        *GEMINI_PRIMARY_ALIAS_TARGETS.get(gemini_model, ()),
        *GEMINI_CONCRETE_MODEL_TARGETS.get(gemini_model, ()),
    }
    kind_by_slug = {
        slug: kind
        for slug, kind in GEMINI_UTILITY_MODEL_KINDS.items()
        if slug not in root_slugs
    }
    return classify_filter(filter, slug_map_classifier(root_slugs, kind_by_slug))


@agent
def gemini_cli(
    name: str = "Gemini CLI",
    description: str = dedent("""
       Autonomous coding agent capable of writing, testing, debugging,
       and iterating on code across multiple languages.
    """),
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    mcp_servers: Sequence[MCPServerConfig] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    mcp_ready_timeout: float = DEFAULT_MCP_READY_TIMEOUT,
    web_search: bool = True,
    centaur: bool | CentaurOptions = False,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    gemini_model: str = "gemini-2.5-pro",
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    debug: bool | None = None,
    resume_session_id: str | None = None,
) -> Agent:
    """Gemini CLI agent.

    Agent that uses Google [Gemini CLI](https://github.com/google-gemini/gemini-cli)
    running in a sandbox with Inspect model bridging.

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
        web_search: Enable the agent's web search tool (defaults to `True`).
        centaur: Run in 'centaur' mode, which makes Gemini CLI available to an Inspect `human_cli()` agent rather than running it unattended.
        attempts: Configure agent to make multiple attempts
        model: Model name to use for inspect bridge (defaults to main model for task)
        model_aliases: Optional mapping of model names to Model instances or model name strings.
            Allows using custom Model implementations (e.g., wrapped Agents) instead of standard models.
            When a model name in the mapping is referenced, the corresponding Model/string is used.
        gemini_model: Gemini model name to pass to CLI. This bypasses the auto-router.
            Use "gemini-2.5-pro" (default) or "gemini-2.5-flash". The actual model
            calls still go through the inspect bridge, but this disables the router.
        filter: Filter for intercepting bridged model requests
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        cwd: Working directory to run gemini cli within
        env: Environment variables to set for gemini cli
        user: User to execute gemini cli with
        sandbox: Optional sandbox environment name
        version: Version of gemini cli to use. One of:
            - "auto": Use any available version in sandbox, otherwise download latest
            - "sandbox": Use sandbox version (raises RuntimeError if not available)
            - "stable"/"latest": Download and use the newest release that is
              at least 7 days old
            - "x.x.x": Download and use a specific version
        debug: Trace all debug output.
        resume_session_id: Native session ID to resume in headless mode only if
            the active Inspect store has no session ID for this agent instance.
            For Gemini CLI, use the UUID stored in the session journal.
    """
    # resolve centaur
    if centaur is True:
        centaur = CentaurOptions()
    resume_session_id = validate_resume_session_id(
        resume_session_id, headless=centaur is False
    )

    # resolve model
    model = f"inspect/{model}" if model is not None else "inspect"

    # resolve skills
    resolved_skills = read_skills(skills) if skills is not None else None

    # resolve attempts
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts

    # resolve plain Tools into specs once, so bad input fails at construction
    bridged_tools_specs = resolve_bridged_tools(bridged_tools)
    instance_id = uuid4().hex
    session_key = f"gemini_cli_session_id_{instance_id}"
    home_key = f"gemini_cli_home_{instance_id}"
    env = env or {}

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("gemini_cli()", sandbox)
        if centaur is False:
            check_agent_launch_limits()

        prompt, has_assistant_response = build_user_prompt(state.messages)
        session_id = owned_session_id(
            session_key, has_assistant_response, resume_session_id
        )
        if centaur is False and has_assistant_response and session_id is None:
            raise missing_session_error("Gemini")

        # determine port (shared across all agent types in the sandbox)
        port = next_bridge_port(sandbox_env(sandbox))

        async with sandbox_agent_bridge(
            state,
            model=model,
            model_aliases=model_aliases,
            filter=build_gemini_filter(filter, gemini_model),
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            port=port,
            bridged_tools=bridged_tools_specs,
            web_search=web_search,
        ) as bridge:
            # resolve sandbox
            sbox = sandbox_env(sandbox)

            # resolve working directory (home dir if sandbox default is '/')
            agent_cwd = await resolve_agent_cwd(sbox, user, cwd)

            sandbox_home = join_path(
                agent_cwd,
                await resolve_sandbox_home(
                    sbox, user, env.get("HOME") if centaur is False else None
                ),
            )
            managed_homes = join_path(sandbox_home, ".inspect-gemini")
            configured_home = env.get("GEMINI_CLI_HOME")
            gemini_home = (
                join_path(agent_cwd, configured_home) if configured_home else None
            )

            saved_home: str | None = (
                store().get(home_key) if has_assistant_response else None
            )
            resuming = (
                session_id is not None if centaur is False else saved_home is not None
            )
            gemini_home = gemini_home or saved_home
            runtime = None
            if session_id is not None:
                # Only Node is needed to inspect the journal. A failed CLI
                # install must not hide a missing or ambiguous session.
                runtime = await ensure_gemini_runtime(sbox, user)
                gemini_home = await _require_session(
                    sbox,
                    runtime[1],
                    gemini_home or managed_homes,
                    session_id,
                    agent_cwd,
                    user,
                    discover=gemini_home is None,
                )
            elif gemini_home is None:
                gemini_home = (
                    join_path(managed_homes, uuid4().hex)
                    if centaur is False
                    else sandbox_home
                )

            gemini_binary, node_binary = await ensure_gemini_cli_setup(
                sbox,
                version,
                user,
                runtime=runtime,
                require_cli_home=True,
                home=sandbox_home,
            )
            all_mcp_servers = list(mcp_servers or []) + list(bridge.mcp_server_configs)

            # A selected profile supplies settings and instructions even when
            # the session itself lives in a private, per-conversation home.
            profile = None
            launch_home = gemini_home
            if configured_home or centaur:
                profile = join_path(gemini_home, ".gemini")
                launch_home = join_path(profile, "inspect")
            elif env.get("HOME"):
                profile = join_path(sandbox_home, ".gemini")

            settings_dir = join_path(launch_home, ".gemini")
            settings = {}
            skills_dir = None
            if profile:
                skills_dir = await _link_profile(
                    sbox,
                    profile,
                    settings_dir,
                    user,
                    cwd=agent_cwd,
                    link_sessions=launch_home != gemini_home,
                    supplied=[skill.name for skill in resolved_skills or []],
                )
                settings_path = join_path(profile, "settings.json")
                original = await _profile_file(sbox, settings_path, user)
                if original is not None:
                    settings = _parse_settings(original, settings_path)
                    # Before 0.44, a custom name replaces the default.
                    names = _context_names(settings)
                    if names and "GEMINI.md" not in names:
                        settings["context"]["fileName"] = [*names, "GEMINI.md"]
            elif resolved_skills and await _same_directory(
                sbox, agent_cwd, sandbox_home, user
            ):
                # Gemini reads the default profile's skills as workspace skills here.
                skills_dir = join_path(settings_dir, "skills")
            if resolved_skills:
                await install_skills(
                    resolved_skills,
                    sbox,
                    user,
                    skills_dir or join_path(agent_cwd, ".gemini/skills"),
                )

            await sbox.write_file(
                join_path(settings_dir, "settings.json"),
                build_gemini_settings(all_mcp_servers, settings),
                user=user,
            )

            # The bridge can put Gemini's own instructions back into state.messages.
            # An external journal may predate Inspect's copy of the profile.
            instructions = join_path(settings_dir, "GEMINI.md")
            if not resuming or (
                profile and await _profile_file(sbox, instructions, user) is None
            ):
                messages = (
                    [] if resuming else system_texts(state.messages, system_prompt)
                )
                memory = None
                if profile:
                    memory = await _profile_file(
                        sbox, join_path(profile, "GEMINI.md"), user
                    )
                    # Workspace settings can select memory in the user's profile.
                    names = _context_names(settings)
                    workspace = join_path(agent_cwd, ".gemini/settings.json")
                    config = await _profile_file(sbox, workspace, user)
                    if config is not None:
                        names.extend(_context_names(_parse_settings(config, workspace)))
                    for name in dict.fromkeys(names):
                        if (
                            name == "GEMINI.md"
                            or "/" in name
                            or not name.endswith(".md")
                        ):
                            continue
                        content = await _profile_file(
                            sbox, join_path(profile, name), user
                        )
                        if content is not None:
                            await sbox.write_file(
                                join_path(settings_dir, name), content, user=user
                            )
                if messages or profile:
                    await sbox.write_file(
                        instructions, _literal_instructions(memory, messages), user=user
                    )

            # build base command
            # The gemini binary from npm install is a shell script that invokes node
            cmd = [
                gemini_binary,
                "--model",
                gemini_model,  # Specify model to bypass auto-router
                "--output-format",
                "stream-json" if centaur is False else "text",
            ]

            # Add --yolo only for non-centaur mode (let user approve actions in centaur)
            if centaur is False:
                cmd.append("--yolo")

            # Configure MCP server names if provided
            # (all_mcp_servers defined earlier when writing settings.json)
            for server in all_mcp_servers:
                cmd.extend(["--allowed-mcp-server-names", server.name])

            # setup agent env (add node to PATH so the gemini shell script can find it)
            #
            # GEMINI_CLI_TRUST_WORKSPACE: gemini-cli's settings schema defaults
            # security.folderTrust.enabled to true; with no trustedFolders.json
            # entry for the sandbox cwd, MCP discovery is silently skipped. This
            # env var short-circuits the trust check (core/utils/trust.ts).
            node_dir = str(Path(node_binary).parent)
            agent_env = {
                "GOOGLE_GEMINI_BASE_URL": f"http://localhost:{bridge.port}",
                "GEMINI_API_KEY": "api-key",
                "GEMINI_CLI_TRUST_WORKSPACE": "true",
                "PATH": f"{node_dir}:/usr/local/bin:/usr/bin:/bin",
                **env,
                "HOME": sandbox_home,
                "GEMINI_CLI_HOME": launch_home,
            }

            # Compute bridged HTTP configs once at the outer scope so both the
            # centaur and non-centaur paths gate on the same set. Gemini CLI's
            # headless mode blocks the first turn on MCP connect, but the
            # endpoint has to be answering `tools/list` first -- this pre-launch
            # gate covers the endpoint half in both centaur and non-centaur modes.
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
                store().set(home_key, gemini_home)
                await _run_gemini_cli_centaur(
                    options=centaur,
                    gemini_cmd=_launch_command(
                        cmd, skills_dir, resolved_skills, agent_cwd, interactive=True
                    ),
                    agent_env=agent_env,
                    state=state,
                )
            else:
                # execute the agent (track debug output)
                debug_output: list[str] = []
                agent_prompt = prompt
                attempt_count = 0

                def save_session(native_id: str) -> None:
                    store().set(session_key, native_id)
                    store().set(home_key, gemini_home)

                while True:
                    agent_cmd = cmd.copy()

                    if session_id:
                        agent_cmd.extend(["--resume", session_id])

                    # Gemini omits commands and context records when rebuilding
                    # history. Keep those tasks visible to later turns too.
                    text = re.sub(r"^[\s\ufeff]+", "", agent_prompt)
                    if not text or text.startswith(
                        ("/", "?", "<session_context>", "<hook_context>")
                    ):
                        agent_prompt = f"User task\n{agent_prompt}"
                    # A positional task starting with '-' is parsed as flags.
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
                        await _require_session(
                            sbox,
                            node_binary,
                            launch_home,
                            session_id,
                            agent_cwd,
                            user,
                        )
                    check_agent_launch_limits()
                    proc = await sbox.exec_remote(
                        cmd=_launch_command(
                            agent_cmd, skills_dir, resolved_skills, agent_cwd
                        ),
                        options=ExecRemoteStreamingOptions(
                            cwd=agent_cwd,
                            env=agent_env,
                            user=user,
                            concurrency=False,
                        ),
                    )

                    # A tool deadline during setup must leave attachment eligible.
                    if session_id is not None:
                        save_session(session_id)

                    reported_session_id = None

                    def capture_session(event: dict[str, Any]) -> None:
                        nonlocal reported_session_id
                        if (
                            reported_session_id is None
                            and event.get("type") == "init"
                            and isinstance(native_id := event.get("session_id"), str)
                        ):
                            try:
                                reported_session_id = normalize_session_uuid(native_id)
                            except ValueError:
                                return

                    try:
                        result = await collect_jsonl_output(proc, capture_session)
                    except TimeoutError:
                        # A poll timeout gives no exit status. Keep the journal for recovery.
                        if session_id is None and reported_session_id is not None:
                            save_session(reported_session_id)
                        raise
                    if debug:
                        debug_output.extend((result.stdout, result.stderr))

                    # raise for error
                    if not result.success:
                        cli_error_msg = _clean_gemini_error(
                            result.stdout, result.stderr
                        )
                        raise RuntimeError(
                            f"Error executing gemini cli agent {result.returncode}: {cli_error_msg}"
                        )
                    check_reported_session_id("Gemini", session_id, reported_session_id)
                    if session_id is None:
                        if reported_session_id is None:
                            raise RuntimeError(
                                "Gemini did not report its native session ID."
                            )
                        session_id = reported_session_id
                        save_session(session_id)

                    # exit if we are at max_attempts
                    attempt_count += 1
                    if attempt_count >= attempts.attempts:
                        break

                    # score and check for success
                    answer_scores = await score(bridge.state)
                    # break if we score 'correct'
                    if attempts.score_value(answer_scores[0].value) == 1.0:
                        break

                    # update prompt for retry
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

                # trace debug output
                if debug:
                    debug_output.insert(0, "Gemini CLI Debug Output:")
                    trace("\n".join(debug_output))

        return bridge.state

    return agent_with(execute, name=name, description=description)


def _launch_command(
    command: list[str],
    skills_dir: str | None,
    skills: Sequence[Skill] | None,
    workspace: str,
    *,
    interactive: bool = False,
) -> list[str]:
    if not skills_dir or not skills:
        if interactive:
            return command
        return ["bash", "-c", 'exec 0</dev/null; "$@"', "bash", *command]

    # When the profile is also the workspace, Gemini reads workspace .gemini
    # skills after our private install. Expose only collisions in the last
    # scope it reads, preserving any existing .agents skill there. Never write
    # through a caller's link, and run without the link if it cannot be made.
    script = """
        set -e
        root=$1 count=$2 workspace=$3
        shift 3
        here=0
        [[ ! . -ef "$workspace" ]] || here=1
        links=() dirs=()
        cleanup() {
            for name in "${links[@]}"; do
                path=.agents/skills/$name
                if [[ $(readlink "$path") == "$root/$name" ]]; then
                    unlink "$path"
                fi
            done
            for dir in "${dirs[@]}"; do
                rmdir "$dir" 2>/dev/null || true
            done
        }
        trap cleanup EXIT
        for ((i=0; i<count; i++)); do
            name=$1
            shift
            path=.agents/skills/$name
            [[ $here = 1 && -f .gemini/skills/$name/SKILL.md ]] || continue
            [[ ! -e "$path" && ! -L "$path" ]] || continue
            [[ ! -L .agents && ! -L .agents/skills ]] || continue
            for dir in .agents .agents/skills; do
                if [[ ! -d "$dir" ]]; then
                    mkdir "$dir" 2>/dev/null || continue 2
                    dirs=("$dir" "${dirs[@]}")
                fi
            done
            ln -sT "$root/$name" "$path" 2>/dev/null || continue
            links+=("$name")
        done
        "$@"
    """
    if not interactive:
        script = "exec 0</dev/null\n" + script
    return [
        "bash",
        "-c",
        script,
        "bash",
        skills_dir,
        str(len(skills)),
        workspace,
        *(skill.name for skill in skills),
        *command,
    ]


def _literal_instructions(memory: str | None, texts: Sequence[str]) -> str:
    # Gemini pairs backticks across all of GEMINI.md, including the profile's
    # memory. Its own imports must still work, even when it leaves a span open.
    profile = memory.rstrip("\n") if memory else ""
    content = "\n\n".join([profile, *texts] if profile else texts)

    def quote(match: re.Match[str]) -> str:
        if match.start() < len(profile) or not match[0].startswith("@"):
            return match[0]
        return f"`{match[0]}`"

    # Quoting one token can change which later tokens are inside code spans.
    while True:
        quoted = re.sub(
            r"(`+).*?\1|(?<![^ \t\r\n])@[A-Za-z./][^ \t\r\n`]*",
            quote,
            content,
            flags=re.DOTALL,
        )
        if quoted == content:
            return content
        content = quoted


def _parse_settings(text: str, path: str) -> dict[str, Any]:
    # Gemini strips comments before parsing JSON. Match strings first so that
    # URLs, escaped quotes and comment markers inside values survive.
    stripped = re.sub(
        r'"(?:[^"\\]|\\.)*"|//[^\r\n]*|/\*.*?\*/',
        lambda match: (
            match[0] if match[0].startswith('"') else re.sub(r"[^\r\n]", " ", match[0])
        ),
        text,
        flags=re.DOTALL,
    )
    try:
        settings = json.loads(stripped)
    except json.JSONDecodeError as ex:
        raise RuntimeError(f"Cannot parse Gemini settings at {path}: {ex}") from ex
    if not isinstance(settings, dict):
        raise RuntimeError(f"Expected a JSON object in Gemini settings at {path}.")
    return settings


def _context_names(settings: dict[str, Any]) -> list[str]:
    names = settings.get("context", {}).get("fileName", [])
    return [name.strip() for name in ([names] if isinstance(names, str) else names)]


async def _profile_file(
    sandbox: SandboxEnvironment, path: str, user: str | None
) -> str | None:
    try:
        return await sandbox.read_file(path, user=user)
    except FileNotFoundError:
        return None


async def _link_profile(
    sandbox: SandboxEnvironment,
    profile: str,
    settings: str,
    user: str | None,
    *,
    cwd: str,
    link_sessions: bool,
    supplied: Sequence[str],
) -> str | None:
    """Link the profile and return a private skill location if it is the workspace."""
    # The CLI resolves these paths relative to the generated settings. Never
    # write bridge configuration or instructions into the caller's profile.
    await sandbox.exec(["mkdir", "-p", settings], user=user)
    if link_sessions:
        sessions = join_path(profile, "tmp")
        await sandbox.exec(["mkdir", "-p", sessions], user=user)
        link = await sandbox.exec(
            ["ln", "-sfnT", sessions, join_path(settings, "tmp")], user=user
        )
        if not link.success:
            raise RuntimeError(f"Cannot link Gemini sessions: {link.stderr.strip()}")

    result = await sandbox.exec(
        [
            "sh",
            "-ec",
            """
        for name in skills policies extensions hooks commands agents; do
            # When the profile is the workspace, Gemini already reads its skills.
            # Keep the supplied skills in the generated home, even through an alias,
            # beside links to the profile's other skills for a CLI started elsewhere.
            if [ "$name" = skills ] && [ -n "$5" ] && [ "${1%/.gemini}" -ef "$4" ]; then
                rm -rf "$5"
                mkdir -p "$5"
                for skill in "$1"/skills/*; do
                    [ -e "$skill" ] || continue
                    case " $6 " in *" ${skill##*/} "*) continue ;; esac
                    ln -sfnT "$skill" "$5/${skill##*/}"
                done
                ln -sfnT "$5" "$2/skills"
                printf '%s' "$5"
            elif [ -d "$1/$name" ]; then
                ln -sfnT "$1/$name" "$2/$name"
            fi
        done
        if [ -d "$3" ]; then
            ln -sfnT "$3" "$2/../.agents"
        fi
        # The CLI can update these records. Keep private copies, including
        # the keys it uses to verify installed extensions.
        umask 077
        for name in mcp-server-enablement.json acknowledgments/agents.json \\
            extension_integrity.json gemini-credentials.json integrity.key; do
            if [ -f "$1/$name" ]; then
                mkdir -p "$(dirname "$2/$name")"
                cp "$1/$name" "$2/$name"
            fi
        done
        # HOME selects a profile, but not its journals. Seed the private
        # project once so a follow-up keeps any edits to its memory.
        if [ ! -e "$2/tmp" ]; then
            for project in "$1"/tmp/*; do
                [ -d "$project/memory" ] && [ -f "$project/.project_root" ] || continue
                [ "$(cat "$project/.project_root")" -ef "$4" ] || continue
                target="$2/tmp/${project##*/}"
                mkdir -p "$target"
                cp -R "$project/.project_root" "$project/memory" "$target/"
                if [ -f "$1/projects.json" ]; then
                    cp "$1/projects.json" "$2/projects.json"
                fi
            done
        fi
        """,
            "sh",
            profile,
            settings,
            str(PurePosixPath(profile).parent / ".agents"),
            cwd,
            join_path(settings, "inspect-skills") if supplied else "",
            " ".join(supplied),
        ],
        user=user,
    )
    if not result.success:
        raise RuntimeError(f"Cannot link Gemini profile: {result.stderr.strip()}")
    return result.stdout or None


async def _same_directory(
    sandbox: SandboxEnvironment, first: str, second: str, user: str | None
) -> bool:
    result = await sandbox.exec(
        ["sh", "-c", 'test "$1" -ef "$2"', "sh", first, second], user=user
    )
    return result.success


async def _require_session(
    sandbox: SandboxEnvironment,
    node: str,
    home: str,
    session_id: str | None,
    cwd: str,
    user: str | None,
    *,
    discover: bool = False,
) -> str:
    if not session_id:
        raise missing_session_error("Gemini")
    # Only the first eight UUID characters appear in the filename. Inspect the
    # journal metadata because Gemini's session listing can dispatch a model call.
    find_session = """
        const fs = require("node:fs");
        const path = require("node:path");
        const {createHash} = require("node:crypto");
        const {createInterface} = require("node:readline");
        const [home, id, discover] = process.argv.slice(1);
        const project = process.cwd();
        const legacyProject = createHash("sha256").update(project).digest("hex");
        const matches = [];

        function files(dir) {
            try {
                return fs.readdirSync(dir);
            } catch (error) {
                if (error.code === "ENOENT" || error.code === "ENOTDIR") return [];
                throw error;
            }
        }

        async function metadata(file) {
            if (file.endsWith(".json")) return JSON.parse(fs.readFileSync(file, "utf8"));
            const stream = fs.createReadStream(file);
            try {
                for await (const line of createInterface({input: stream})) {
                    return JSON.parse(line);
                }
            } finally {
                stream.destroy();
            }
        }

        async function hasSession(root) {
            const temp = path.join(root, ".gemini", "tmp");
            for (const directory of files(temp)) {
                const dir = path.join(temp, directory);
                const marker = path.join(dir, ".project_root");
                const owner = fs.existsSync(marker) && fs.readFileSync(marker, "utf8").trim();
                if (owner ? path.resolve(owner) !== project : directory !== legacyProject) continue;
                const chats = path.join(dir, "chats");
                for (const name of files(chats)) {
                    const suffix = "-" + id.slice(0, 8) + ".json";
                    if (!name.startsWith("session-") ||
                        !(name.endsWith(suffix) || name.endsWith(suffix + "l"))) continue;
                    try {
                        const record = await metadata(path.join(chats, name));
                        if (record?.sessionId === id && record.kind !== "subagent") return true;
                    } catch (error) {
                        if (!(error instanceof SyntaxError) && error.code !== "ENOENT") throw error;
                    }
                }
            }
            return false;
        }

        (async () => {
            const homes = discover === "1" ? files(home).map(name => path.join(home, name)) : [home];
            for (const root of homes) {
                if (await hasSession(root)) matches.push(root);
            }
            console.log(JSON.stringify(matches));
        })();
    """
    result = await sandbox.exec(
        [node, "-e", find_session, home, session_id, "1" if discover else "0"],
        cwd=cwd,
        user=user,
    )
    matches: list[str] = json.loads(session_lookup_output("Gemini", result))
    if not matches:
        raise missing_session_error("Gemini", session_id)
    if len(matches) != 1:
        raise RuntimeError(f"Cannot resume Gemini: session {session_id} is ambiguous.")
    return matches[0]


def build_gemini_settings(
    mcp_servers: Sequence[MCPServerConfig], settings: dict[str, Any] | None = None
) -> str:
    """Apply the bridge settings to a copy of the selected profile."""
    if settings is None:
        settings = {}
    # Clearcut usage statistics default to on. Gemini ignores DO_NOT_TRACK
    # and other environment variables, so disable them in the settings file.
    settings.setdefault("privacy", {})["usageStatisticsEnabled"] = False
    # Pin the auth type to the Gemini API key. As of recent gemini-cli
    # releases, getAuthTypeFromEnv() resolves auth to the new
    # AuthType.GATEWAY whenever GOOGLE_GEMINI_BASE_URL is set (which we set
    # to point at the Inspect bridge) — and it checks that *before*
    # GEMINI_API_KEY. But validateAuthMethod() has no case for GATEWAY, so
    # non-interactive runs fail with "Invalid auth method selected." Forcing
    # selectedType="gemini-api-key" uses the USE_GEMINI path (which passes
    # validation since GEMINI_API_KEY is set) while still honoring
    # GOOGLE_GEMINI_BASE_URL for the base URL, keeping traffic on the bridge.
    settings.setdefault("security", {}).setdefault("auth", {})["selectedType"] = (
        "gemini-api-key"
    )
    if mcp_servers:
        mcp_servers_config: dict[str, Any] = {}
        for server in mcp_servers:
            config = server.model_dump(
                exclude={"name", "tools", "type"}, exclude_none=True
            )
            # For HTTP transport, Gemini CLI uses 'httpUrl' field. SSE servers
            # keep 'url' and need an explicit type, since Gemini CLI treats a
            # bare 'url' as streamable HTTP.
            if isinstance(server, MCPServerConfigHTTP):
                if server.type == "sse":
                    config["type"] = "sse"
                else:
                    config["httpUrl"] = config.pop("url")
            if server.tools != "all":
                config["includeTools"] = list(server.tools)
            if "cwd" in config and not isinstance(config["cwd"], str):
                config["cwd"] = str(config["cwd"])
            mcp_servers_config[server.name] = config
        settings.setdefault("mcpServers", {}).update(mcp_servers_config)
    return json.dumps(settings, indent=2)


def _clean_gemini_error(stdout: str, stderr: str) -> str:
    """Clean up Gemini CLI error output by removing noise.

    The Gemini CLI output can include embedded <think> tags (reasoning content
    preserved by the bridge) that clutter error messages. This function strips
    them out to make errors readable.
    """
    combined = f"{stderr}\n{stdout}"

    cleaned_lines = [
        line for line in combined.split("\n") if not line.strip().startswith("<think")
    ]

    cleaned = "\n".join(cleaned_lines).strip()

    max_len = 2000
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "... (truncated)"

    return cleaned if cleaned else "Unknown error (no output)"


async def _run_gemini_cli_centaur(
    options: CentaurOptions,
    gemini_cmd: list[str],
    agent_env: dict[str, str],
    state: AgentState,
) -> None:
    instructions = "Gemini CLI:\n\n - You may also use Gemini CLI via the 'gemini' command.\n - Use 'gemini --resume latest' if you need to resume a previous gemini session."

    # build .bashrc content - only export vars needed for the gemini alias,
    # not HOME which would break human_cli (PATH is needed for node)
    centaur_env = {k: v for k, v in agent_env.items() if k != "HOME"}
    agent_env_vars = [f"export {k}={shlex.quote(v)}" for k, v in centaur_env.items()]
    alias_cmd = shlex.join(gemini_cmd)
    alias_cmd = "alias gemini='" + alias_cmd.replace("'", "'\\''") + "'"
    bashrc = "\n".join(agent_env_vars + ["", alias_cmd])

    # run the human cli
    await run_centaur(options, instructions, bashrc, state)

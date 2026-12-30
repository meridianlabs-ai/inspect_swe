import json
import re
import shlex
from logging import getLogger
from pathlib import Path
from textwrap import dedent
from typing import Any, Collection, Literal, Sequence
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
from inspect_ai.util import SandboxEnvironment, store
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions

from inspect_swe._util._async import is_callable_coroutine
from inspect_swe._util.agentcontext import (
    ModelFilter,
    classify_filter,
    slug_map_classifier,
)
from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.centaur import CentaurOptions, run_centaur
from inspect_swe._util.identity import refuse_sandbox_identity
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
    owned_session_id,
    validate_resume_session_id,
)
from inspect_swe._util.trace import trace

from .agentbinary import ensure_opencode_setup

logger = getLogger(__name__)

# ---------------------------------------------------------------------------
# Agent-context classification (config-injected model slugs)
# ---------------------------------------------------------------------------
#
# OpenCode has its own subagent system (delegation through the `subagent`
# tool, `task` before 2.x, to `general`, `explore`, 1.x's `scout`, and any
# user-defined agent) plus internal utility
# calls (title generation, summarization, compaction) that all share the
# main thread's model unless configured otherwise. Probe P2 (agent-bridge-
# context plan, live-verified 2026-08-08) confirmed OpenCode's per-agent
# `model` config IS honored end to end: a project-level `opencode.json`
# defining a subagent's `model` produced bridged requests whose raw
# `current_bridge_request().model` carried that model's id -- distinct from
# the main thread's. Since `execute()` below already owns the *global*
# config OpenCode reads (`OPENCODE_CONFIG`), we inject the same overrides
# there directly rather than requiring a project-file dance.
#
# Caveats surfaced empirically (P2, plus this task's own live-verification
# run against the code below), baked into the constants/helpers that follow:
#
#   1. `small_model` alone does NOT redirect title generation (live, docker,
#      opencode-ai 1.18.15): with a `small_model` sentinel set, the title-gen
#      request still arrived under the *primary* slug. No error surfaced; it
#      is a silent no-op. The config schema also exposes `title`/`summary`/
#      `compaction` as named `AgentConfig` entries under `agent`
#      (https://opencode.ai/config.json), so routing them through the same
#      per-agent `model` override proven for `general` (caveat 2) is
#      plausible -- but UNVERIFIED, and not inert if wrong: on an install
#      where those names are NOT reserved, each entry would create a real,
#      prompt-less, mode-"all" agent the main agent could spawn, whose
#      requests would carry the small-model sentinel and classify "utility",
#      so `is_sub_agent()` would miss real delegation. Per-agent overrides
#      for the three utility agents (`title`, `summary`, `compaction`) are
#      therefore NOT injected; only `small_model` (OpenCode's documented
#      mechanism) is set, and utility traffic classifies "root" today --
#      honest under-attribution. Re-enabling needs a live run showing both
#      that `agent.title.model` etc. are honored and that those names are
#      reserved (not spawnable).
#   2. Built-in-subagent overridability: `general`, `explore`, and `scout`
#      are the three built-in subagents OpenCode 1.x ships
#      (https://opencode.ai/docs/agents/, opencode-ai 1.18.x). OpenCode 2.x
#      ships only `general` and `explore`. We set *only*
#      `model` on each so their built-in description/prompt/mode are left
#      alone. Per OpenCode's docs a config-defined agent with no `mode`
#      defaults to `"all"`, so on an install old enough to lack one of these
#      names the entry would create a spawnable prompt-less agent -- an edge
#      case, since `version="auto"` resolves to the latest release. On
#      OpenCode 2.4.4 the `scout` entry did not appear as a spawnable
#      subagent. Live-
#      verified (see #3): OpenCode reads `general`'s override and resolves
#      its `model`; it was the sentinel *value*'s catalog rejection, not the
#      override mechanism, that failed the first live run.
#   3. Sentinel catalog constraint (LIVE-VERIFIED, 2026-08-08, docker,
#      opencode-ai 1.18.15): the config *schema* types `AgentConfig.model`/
#      `small_model` as plain strings, but OpenCode's *runtime* resolves them
#      against a known catalog (models.dev). A synthetic id
#      (`anthropic/inspect-subagent`) on `agent.general.model` was REJECTED
#      and the failure is HARD: the `general` subagent's `task` call returned
#      `"Model not found: anthropic/inspect-subagent."` and the main agent
#      improvised without delegating. The rejected request never reaches the
#      bridge, so nothing on our side can observe it. A rejected
#      `small_model`, by contrast, degrades silently to the primary slug.
#      So unlike `claude_code` (whose CLI performs no such validation, see
#      `_claude_code/model.py`), sentinels here must be real catalog ids, and
#      `_SENTINEL_MODELS` holds ONLY providers whose subagent candidate has
#      been live-verified as accepted (anthropic). Candidates drafted by the
#      same reasoning for other providers -- openai: `gpt-5-mini` /
#      `gpt-5-nano` / `gpt-4o-mini` (subagent) and `gpt-5-nano` /
#      `gpt-4o-mini` / `gpt-3.5-turbo` (small model); google:
#      `gemini-2.5-flash` / `gemini-2.5-flash-lite` / `gemini-2.0-flash`
#      (subagent) and `gemini-2.5-flash-lite` / `gemini-2.0-flash` /
#      `gemini-1.5-flash` (small model) -- were never exercised live and are
#      deliberately not in the table: an `opencode_model` under any provider
#      not in `_SENTINEL_MODELS` skips sentinel injection entirely (logged
#      once) and classifies all traffic "root", rather than risk hard-failing
#      built-in delegation that works fine without us. To re-enable a
#      provider, either live-verify its subagent candidate or validate
#      candidates at runtime against the installed OpenCode's catalog --
#      neither is done here.
#   4. Primary-collision guard: since sentinels are real catalog ids, a
#      caller's `opencode_model` can legitimately BE one (e.g.
#      `opencode_model="anthropic/claude-haiku-4-5-20251001"`) -- that would
#      put the same bare slug in both `slug_map_classifier`'s `root_slugs`
#      and `kind_by_slug`, and root wins (checked first), silently swallowing
#      subagent classification. `_select_sentinel` therefore skips any
#      candidate that collides with the primary (and, for the small-model
#      role, with the chosen subagent sentinel). The subagent role has a
#      SINGLE candidate -- the verified id -- because falling back to an
#      unverified alternate would trade under-attribution for the hard
#      failure in caveat 3 (as of 2026-09 models.dev lists no Claude 3.x ids
#      at all). On collision that role's override is omitted (logged): its
#      traffic carries the primary slug (OpenCode's behavior for an
#      unconfigured agent) and classifies "root" -- the same honest
#      degradation as an unverified provider, NOT "unknown" and not a
#      misclassification. The small-model role keeps alternates since its
#      rejection is silent. Should a caller of `build_opencode_filter` pass
#      a colliding sentinel anyway, the shared `slug_map_classifier` drops
#      the `kind_by_slug` entry (logged, never raised) so that slug
#      classifies "root" -- it IS the root slug on the wire.
#
# Regardless of provider, the OpenCode provider clients put only the bare
# model id (no `provider/` prefix) in the wire request's `model` field --
# confirmed against probe P2 traffic, where a project config's
# `anthropic/claude-haiku-4-5-20251001` subagent model arrived at
# `current_bridge_request().model` as `claude-haiku-4-5-20251001` -- so
# classification uses the bare forms, never the `provider/`-prefixed config
# values. Routing matches what each role got before injection. Built-in
# sub-agents inherited the primary slug, so the subagent sentinel follows a
# caller `model_aliases` entry on the bare primary slug
# (`subagent_model_aliases`); with no such entry the bridge's fallback `model`
# serves it (`resolve_inspect_model`), as it does the primary. With no
# `small_model` set, OpenCode picks a small model from the provider's catalog
# (the `claude-haiku` family for anthropic) rather than the primary, so
# that traffic went to the fallback `model` and the small-model sentinel
# still does. A caller alias on a sentinel slug itself is the caller's choice and
# wins.

_SENTINEL_MODELS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # provider_id -> (subagent_candidates, small_model_candidates): ORDERED
    # preference lists of bare (no `provider/` prefix) REAL catalog ids;
    # `_select_sentinel` picks the first that doesn't collide with the
    # primary / already-chosen sentinel (caveat 4). ONLY providers whose
    # subagent candidate is live-verified belong here (caveat 3).
    "anthropic": (
        # single candidate: the id live-verified as an accepted
        # `agent.*.model` override -- a rejected alternate would hard-fail
        # delegation, so on collision the override is omitted instead
        ("claude-haiku-4-5-20251001",),
        # `small_model` rejection is silent, so alternates are safe here.
        # None of these appear in the 2026-09 models.dev catalog, and
        # `small_model` was already observed as a no-op for title-gen
        # (caveat 1) -- retained as OpenCode's documented mechanism.
        (
            "claude-3-5-haiku-20241022",
            "claude-3-haiku-20240307",
            "claude-3-opus-20240229",
        ),
    ),
}

OPENCODE_BUILTIN_SUBAGENTS: tuple[str, ...] = ("general", "explore", "scout")
"""Built-in OpenCode subagents (opencode.ai/docs/agents/; `scout` is 1.x
only), routed to the
subagent sentinel so their traffic is slug-distinguishable from the main
thread even when invoked without a `model:` override of their own.
Live-verified (2026-08-08, `general`): the per-agent override IS honored."""

_warned_unverified_providers: set[str] = set()
"""Dedupe key for the "no live-verified sentinel models" warning below --
logged once per distinct provider id (mirrors `classify_filter`'s `warned`
set), not once per `opencode()` call/request."""


def _bare_model_id(model_ref: str) -> str:
    """Strip a `provider/model` config value down to the bare model id.

    Mirrors what OpenCode's provider clients actually place in the wire
    request's `model` field (see module docstring) -- the form
    `current_bridge_request().model` carries, and so the form the
    classifier and `model_aliases` keys below must match against.
    """
    return model_ref.split("/", 1)[1] if "/" in model_ref else model_ref


def _select_sentinel(
    candidates: tuple[str, ...], excluded: Sequence[str]
) -> str | None:
    """First candidate bare id not in `excluded`, or `None` if all collide."""
    for candidate in candidates:
        if candidate not in excluded:
            return candidate
    return None


def build_opencode_config_overrides(
    provider_id: str, opencode_model: str
) -> tuple[dict[str, Any], str | None, str | None]:
    """`agent`/`small_model` config fragment routing traffic to sentinel slugs.

    Returns `(config_fragment, subagent_sentinel, small_model_sentinel)`
    where `config_fragment` is merged into the generated OpenCode config and
    the two sentinels are the `provider/`-prefixed config values (matching
    `opencode_model`'s provider, so they still resolve through the
    overridden `baseURL`).

    When `provider_id` isn't in `_SENTINEL_MODELS` (i.e. its sentinel
    candidates are not live-verified — currently everything but anthropic),
    returns an empty fragment and `(None, None)`: no sentinel injection is
    attempted (see caveat 3) and a warning is logged once per provider id.

    Otherwise, picks each sentinel from its provider's ordered candidate
    list, skipping any candidate whose bare id collides with `opencode_model`
    (and, for the small-model role, with the already-chosen subagent
    sentinel too) — see caveat 4. Either pick may independently come back
    `None` (with a logged warning) if every candidate for that role
    collides; that role's override is simply omitted from the config rather
    than risking a slug that silently reclassifies as "root".

    Only `OPENCODE_BUILTIN_SUBAGENTS` receive per-agent overrides; the
    utility agents (`title`, `summary`, `compaction`) are deliberately not
    injected (caveat 1).
    """
    sentinel_candidates = _SENTINEL_MODELS.get(provider_id)
    if sentinel_candidates is None:
        if provider_id not in _warned_unverified_providers:
            _warned_unverified_providers.add(provider_id)
            logger.warning(
                f"opencode(): no live-verified catalog sentinel models for "
                f"provider {provider_id!r}; skipping sentinel injection, so "
                f"subagent/utility traffic will not be slug-distinguishable "
                f"from root for this opencode_model."
            )
        return {}, None, None

    subagent_candidates, small_model_candidates = sentinel_candidates
    primary_bare = _bare_model_id(opencode_model)

    subagent_id = _select_sentinel(subagent_candidates, (primary_bare,))
    if subagent_id is None:
        logger.warning(
            f"opencode(): every candidate subagent sentinel model for "
            f"provider {provider_id!r} collides with opencode_model "
            f"{opencode_model!r}; subagent traffic will not be "
            f"slug-distinguishable from root."
        )

    small_model_excluded = (
        (primary_bare, subagent_id) if subagent_id is not None else (primary_bare,)
    )
    small_model_id = _select_sentinel(small_model_candidates, small_model_excluded)
    if small_model_id is None:
        logger.warning(
            f"opencode(): every candidate small-model sentinel for provider "
            f"{provider_id!r} collides with opencode_model {opencode_model!r} "
            f"or the chosen subagent sentinel; utility traffic will not be "
            f"slug-distinguishable from root."
        )

    subagent_sentinel = (
        f"{provider_id}/{subagent_id}" if subagent_id is not None else None
    )
    small_model_sentinel = (
        f"{provider_id}/{small_model_id}" if small_model_id is not None else None
    )

    # built-in subagents only -- the utility agents (`title`, `summary`,
    # `compaction`) are intentionally not routed through per-agent overrides
    # (caveat 1); `small_model` below is the sole utility-routing mechanism
    agent_overrides: dict[str, Any] = {}
    if subagent_sentinel is not None:
        agent_overrides.update(
            {name: {"model": subagent_sentinel} for name in OPENCODE_BUILTIN_SUBAGENTS}
        )

    config_fragment: dict[str, Any] = {}
    if small_model_sentinel is not None:
        config_fragment["small_model"] = small_model_sentinel
    if agent_overrides:
        config_fragment["agent"] = agent_overrides

    return config_fragment, subagent_sentinel, small_model_sentinel


def build_opencode_filter(
    filter: GenerateFilter | None,
    opencode_model: str,
    subagent_sentinel: str | None,
    small_model_sentinel: str | None,
) -> ModelFilter:
    """OpenCode bridge filter: agent-context classification by requested slug.

    The root slug is `opencode_model` with its `provider/` prefix stripped
    (the form the bridge actually sees); the subagent/small-model sentinels
    (when not `None` — see `build_opencode_config_overrides`) are matched by
    their bare ids regardless of which provider prefix they were given.
    A sentinel that collides with the root slug (caveat 4) is resolved as
    root by `slug_map_classifier`, which drops the shadowed entry itself.
    """
    root_slug = _bare_model_id(opencode_model)
    kind_by_slug: dict[str, Literal["subagent", "utility"]] = {}
    if subagent_sentinel is not None:
        kind_by_slug[_bare_model_id(subagent_sentinel)] = "subagent"
    if small_model_sentinel is not None:
        kind_by_slug[_bare_model_id(small_model_sentinel)] = "utility"

    return classify_filter(filter, slug_map_classifier({root_slug}, kind_by_slug))


def subagent_model_aliases(
    model_aliases: dict[str, str | Model] | None,
    opencode_model: str,
    subagent_sentinel: str | None,
) -> dict[str, str | Model] | None:
    """Route the subagent sentinel wherever a caller alias routes the primary.

    Before sentinel injection, built-in sub-agents inherited the primary
    slug, and with it any caller `model_aliases` entry for that slug. Copies
    such an entry (keyed by the bare primary id, the form on the wire) to the
    sentinel's bare id, unless the caller already aliases the sentinel.
    Returns `model_aliases` unchanged when there is nothing to copy.
    """
    primary = _bare_model_id(opencode_model)
    if subagent_sentinel is None or not model_aliases or primary not in model_aliases:
        return model_aliases
    aliases = dict(model_aliases)
    aliases.setdefault(_bare_model_id(subagent_sentinel), model_aliases[primary])
    return aliases


def build_opencode_config(
    provider_id: str,
    provider_base_url: str,
    agent_context_config: dict[str, Any],
    skills_enabled: bool,
    mcp_servers: Sequence[MCPServerConfig],
    bridged_tools: Sequence[BridgedToolsSpec] = (),
) -> dict[str, Any]:
    """Assemble the full OpenCode global config JSON (pure, no I/O).

    Extracted from `execute()` verbatim (no behavior change) so the
    assembled shape is unit-testable without a sandbox — in particular that
    `agent_context_config` (the `agent`/`small_model` sentinel overrides
    from `build_opencode_config_overrides`) actually lands in the written
    config. Without this, a future refactor of `execute()` could drop that
    spread and silently kill agent-context classification while every
    other test stayed green (nothing else observes the written config).
    """
    config: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            provider_id: {"options": {"baseURL": provider_base_url}},
        },
        **agent_context_config,
    }
    if skills_enabled:
        config["permission"] = {"skill": {"*": "allow"}}
    if mcp_servers:
        # OpenCode 2.x serves MCP tools through Code Mode's `execute` tool, so
        # the model proposes only `execute` and the bridge denies every call
        # it makes to a server that requires a proposal. Keep those direct.
        direct_mcp_servers = {
            spec.name for spec in bridged_tools if spec.require_proposal
        }
        config["mcp"] = resolve_mcp_servers(mcp_servers, direct_mcp_servers)
    return config


@agent
def opencode(
    name: str = "OpenCode",
    description: str = dedent("""
       Open-source autonomous coding agent for the terminal, capable
       of writing, testing, debugging, and iterating on code across
       multiple languages.
    """),
    system_prompt: str | None = None,
    skills: Sequence[str | Path | Skill] | None = None,
    mcp_servers: Sequence[MCPServerConfig] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    mcp_ready_timeout: float = DEFAULT_MCP_READY_TIMEOUT,
    centaur: bool | CentaurOptions = False,
    attempts: int | AgentAttempts = 1,
    model: str | None = None,
    model_aliases: dict[str, str | Model] | None = None,
    opencode_model: str = "anthropic/claude-sonnet-4-6",
    filter: GenerateFilter | None = None,
    retry_refusals: int | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    user: str | None = None,
    sandbox: str | None = None,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    debug: bool | None = None,
    session_title: str | None = "Inspect eval",
    resume_session_id: str | None = None,
) -> Agent:
    """OpenCode agent.

    Agent that uses [OpenCode](https://github.com/anomalyco/opencode)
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
        centaur: Run in 'centaur' mode, which makes OpenCode available to an Inspect `human_cli()` agent rather than running it unattended.
        attempts: Configure agent to make multiple attempts
        model: Model name to use for inspect bridge (defaults to main model for task)
        model_aliases: Optional mapping of model names to Model instances or model name strings.
            Allows using custom Model implementations (e.g., wrapped Agents) instead of standard models.
            When a model name in the mapping is referenced, the corresponding Model/string is used.
        opencode_model: OpenCode model identifier to pass to the CLI in the form
            `provider/model` (default: `"anthropic/claude-sonnet-4-6"`). The actual model
            calls still go through the Inspect bridge; this just selects which provider
            client OpenCode uses to format the request.
        filter: Filter for intercepting bridged model requests
        retry_refusals: Should refusals be retried? (pass number of times to retry)
        cwd: Working directory to run opencode within
        env: Environment variables to set for opencode
        user: User to execute opencode with
        sandbox: Optional sandbox environment name
        version: Version of opencode to use. One of:
            - "auto": Use any available version in sandbox, otherwise download latest
            - "sandbox": Use sandbox version (raises RuntimeError if not available)
            - "stable"/"latest": Download and use the latest version
            - "x.x.x": Download and use a specific version
            The prompt is delivered on stdin, which needs opencode >= 1.14.42;
            earlier versions prepend a newline to piped input (only reachable
            with an older opencode pre-installed in the sandbox).
        debug: Trace all debug output.
        session_title: Session title passed to `opencode run --title`. Any
            non-default title makes opencode skip its automatic
            title-generation model call -- an extra bridged request per
            session whose result a headless run never uses -- so the default
            fixed title suppresses that call. Pass `None` to restore
            opencode's title generation. An empty string makes opencode use
            the first 50 characters of the prompt as the title (also without
            a model call).
        resume_session_id: Native session ID to resume in headless mode only if
            the active Inspect store has no session ID for this agent instance.
            For OpenCode, use the `ses_` ID.
    """
    resume_session_id = validate_resume_session_id(
        resume_session_id,
        headless=centaur is False,
        normalize=_normalize_session_id,
    )

    # resolve centaur
    if centaur is True:
        centaur = CentaurOptions()

    # resolve skills
    resolved_skills = read_skills(skills) if skills is not None else None

    # resolve attempts
    attempts = AgentAttempts(attempts) if isinstance(attempts, int) else attempts

    # determine which provider client opencode will use, so we know which
    # provider entry's baseURL to override in the config (the bridge intercepts
    # the request regardless of which provider protocol opencode picks).
    provider_id = (
        opencode_model.split("/", 1)[0] if "/" in opencode_model else "anthropic"
    )

    # agent-context config overrides (subagent/small-model sentinel slugs —
    # see module docstring above)
    agent_context_config, subagent_sentinel, small_model_sentinel = (
        build_opencode_config_overrides(provider_id, opencode_model)
    )
    opencode_filter = build_opencode_filter(
        filter, opencode_model, subagent_sentinel, small_model_sentinel
    )
    bridge_aliases = subagent_model_aliases(
        model_aliases, opencode_model, subagent_sentinel
    )

    # resolve plain Tools into specs once, so bad input fails at construction
    bridged_tools_specs = resolve_bridged_tools(bridged_tools)
    session_key = f"opencode_session_id_{uuid4().hex}"
    instructions_key = f"{session_key}_has_instructions"

    async def execute(state: AgentState) -> AgentState:
        refuse_sandbox_identity("opencode()", sandbox)
        if centaur is False:
            check_agent_launch_limits()

        # determine port (shared across all agent types in the sandbox)
        port = next_bridge_port(sandbox_env(sandbox))

        bridge_model = f"inspect/{model}" if model is not None else "inspect"

        async with sandbox_agent_bridge(
            state,
            model=bridge_model,
            # the subagent sentinel follows a caller alias on the primary
            # slug; otherwise the bridge's fallback `model` serves the
            # sentinels like any unaliased slug (`resolve_inspect_model`), and
            # resolves `inspect/<role>` names that `get_model(model)` would not
            model_aliases=bridge_aliases,
            filter=opencode_filter,
            sandbox=sandbox,
            retry_refusals=retry_refusals,
            port=port,
            bridged_tools=bridged_tools_specs,
            # granted unconditionally to preserve today's behaviour; a grant is
            # inert unless the CLI declares a native web tool
            web_search=True,
        ) as bridge:
            # resolve sandbox
            sbox = sandbox_env(sandbox)

            # resolve working directory (home dir if sandbox default is '/')
            agent_cwd = await resolve_agent_cwd(sbox, user, cwd)

            sandbox_home = join_path(
                agent_cwd,
                await resolve_sandbox_home(sbox, user, (env or {}).get("HOME")),
            )
            storage_env = {"HOME": sandbox_home} | {
                key: value
                for key, value in (env or {}).items()
                if key in ("XDG_DATA_HOME", "OPENCODE_DB")
            }
            if data_home := storage_env.get("XDG_DATA_HOME"):
                storage_env["XDG_DATA_HOME"] = join_path(agent_cwd, data_home)
            opencode_config_dir = f"{sandbox_home}/.config/opencode"
            instructions_dir = f"{opencode_config_dir}/inspect-instructions"

            prompt = ""
            session_id: str | None = None
            if centaur is False:
                prompt, has_assistant_response = build_user_prompt(state.messages)
                session_id = owned_session_id(
                    session_key, has_assistant_response, resume_session_id
                )
                if has_assistant_response or session_id is not None:
                    await _require_session(
                        sbox, session_id, storage_env, agent_cwd, user
                    )

            # install opencode and its runtime dependencies in sandbox
            opencode_binary, dependency_bin_dirs = await ensure_opencode_setup(
                sbox, version, user
            )

            # combine static mcp configs with bridged tools' mcp servers
            all_mcp_servers = list(mcp_servers or []) + list(bridge.mcp_server_configs)

            # write opencode config to redirect provider baseURL to the bridge
            # and (optionally) configure mcp servers.
            #
            # The bridge's model-proxy server registers OpenAI-compatible
            # routes (/v1/responses, /v1/chat/completions), the Anthropic
            # Messages route (/v1/messages), and Gemini routes
            # (/v1beta/models/*, /models/*). The AI SDK provider clients
            # append the API-relative path (e.g. "/messages",
            # "/chat/completions") to the configured baseURL, so we must
            # include "/v1" in the baseURL we hand to opencode.
            bridge_url = f"http://localhost:{bridge.port}"
            provider_base_url = f"{bridge_url}/v1"
            opencode_config = build_opencode_config(
                provider_id,
                provider_base_url,
                agent_context_config,
                resolved_skills is not None,
                all_mcp_servers,
                bridged_tools_specs or [],
            )

            launch_id = uuid4().hex
            launch_config = f"{opencode_config_dir}/inspect-bridge-{launch_id}"
            launch_env = dict(env or {})
            config_home = launch_env.get("XDG_CONFIG_HOME") or f"{sandbox_home}/.config"
            if resolved_skills:
                if centaur is False and not (
                    launch_env.get("OPENCODE_CONFIG")
                    and launch_env.get("OPENCODE_CONFIG_CONTENT")
                ):
                    # Explicit skills.paths override the global skill directory.
                    # Keep supplied skills at their original priority, while
                    # letting OpenCode load the profile's own JSONC and paths.
                    profile = launch_env.get("OPENCODE_CONFIG_DIR") or join_path(
                        config_home, "opencode"
                    )
                    await install_skills(
                        resolved_skills, sbox, user, f"{launch_config}/skills"
                    )
                    await _link_profile(
                        sbox, join_path(agent_cwd, profile), launch_config, user
                    )
                    launch_env["OPENCODE_CONFIG_DIR"] = launch_config
                else:
                    # The bridge occupies the global config when the caller
                    # supplies both file and inline settings.
                    skills_dir = f"{launch_config}/inspect-skills"
                    await install_skills(resolved_skills, sbox, user, skills_dir)
                    opencode_config["skills"] = {"paths": [skills_dir]}
            instruction_file: str | None = None
            if session_id is not None:
                instruction_file = await _session_instructions(
                    sbox,
                    instructions_dir,
                    session_id,
                    user,
                    required=store().get(session_key) == session_id
                    and store().get(instructions_key, False),
                )
            elif centaur is False:
                # The bridge can put OpenCode's own instructions back into state.messages.
                system_messages = system_texts(state.messages, system_prompt)
                if system_messages:
                    instruction_file = f"{instructions_dir}/{launch_id}.md"
                    await sbox.write_file(
                        instruction_file, "\n\n".join(system_messages), user=user
                    )
            if instruction_file is not None:
                opencode_config["instructions"] = [instruction_file]
            # Let OpenCode merge the caller's file (which can contain JSONC)
            # with the bridge settings and the saved session instructions.
            if centaur is False and launch_env.get("OPENCODE_CONFIG"):
                # Prefer the inline overlay so the bridge doesn't displace
                # the caller's global settings and instructions.
                if not launch_env.get("OPENCODE_CONFIG_CONTENT"):
                    launch_env["OPENCODE_CONFIG_CONTENT"] = json.dumps(opencode_config)
                elif not launch_env.get("OPENCODE_CONFIG_DIR"):
                    # Keep the caller's skills visible when the bridge has to
                    # replace OpenCode's global configuration directory.
                    skills = opencode_config.setdefault("skills", {"paths": []})
                    # OpenCode prefers the last path for a given skill name.
                    skills["paths"].insert(0, join_path(config_home, "opencode/skills"))
                    await sbox.write_file(
                        f"{launch_config}/opencode.json",
                        json.dumps(opencode_config),
                        user=user,
                    )
                    launch_env["OPENCODE_CONFIG_DIR"] = launch_config
                else:
                    raise ValueError(
                        "OpenCode needs one of OPENCODE_CONFIG, OPENCODE_CONFIG_DIR "
                        "or OPENCODE_CONFIG_CONTENT unset for the bridge configuration."
                    )
            else:
                path = f"{launch_config}.json"
                await sbox.write_file(path, json.dumps(opencode_config), user=user)
                if not launch_env.get("OPENCODE_CONFIG"):
                    launch_env["OPENCODE_CONFIG"] = path

            # base command
            cmd = [
                opencode_binary,
                "run",
                "--model",
                opencode_model,
                "--format",
                "json",
            ]

            # A non-default session title makes opencode skip its automatic
            # title-generation step (`ensureTitle` returns early). That avoids
            # an extra bridged model call per session whose result a headless
            # run never uses. Applied in both centaur and non-centaur modes;
            # `session_title=None` restores opencode's title generation.
            if session_title is not None:
                # A single `--title=<value>` argument (rather than two separate
                # argv entries) keeps a dash-prefixed title (e.g. "--continue")
                # from being parsed by opencode's CLI parser as another option
                # instead of a literal value.
                cmd.append(f"--title={session_title}")

            # setup agent env (add dependencies to PATH so opencode can find them)
            path = ":".join(
                [*dependency_bin_dirs, "/usr/local/bin", "/usr/bin", "/bin"]
            )
            agent_env = (
                {
                    # belt-and-braces: set per-provider base URL env vars in addition
                    # to the config file. Different opencode provider clients honor
                    # different env conventions; the config file is authoritative
                    # but env vars don't hurt. The bridge mounts API-specific routes
                    # under /v1, so anthropic/openai callers that append "/messages"
                    # or "/chat/completions" land on the right handler.
                    "ANTHROPIC_BASE_URL": f"{bridge_url}/v1",
                    "OPENAI_BASE_URL": f"{bridge_url}/v1",
                    "ANTHROPIC_API_KEY": "sk-none",
                    "OPENAI_API_KEY": "sk-none",
                    "PATH": path,
                }
                | launch_env
                | storage_env
            )

            if centaur is False:
                cmd.append("--dangerously-skip-permissions")
                # A running OpenCode service keeps its own bridge environment.
                probe_key = f"opencode_standalone:{sandbox}:{opencode_binary}"
                standalone = store().get(probe_key)
                if standalone is None:
                    help_result = await sbox.exec(
                        [opencode_binary, "run", "--help"],
                        cwd=agent_cwd,
                        env=agent_env,
                        user=user,
                    )
                    standalone = (
                        help_result.success and "--standalone" in help_result.stdout
                    )
                    if help_result.success:
                        store().set(probe_key, standalone)
                if standalone:
                    cmd.append("--standalone")

            # Compute bridged HTTP configs once at the outer scope so both the
            # centaur and non-centaur paths gate on the same set. OpenCode's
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
                await _run_opencode_centaur(
                    options=centaur,
                    opencode_cmd=cmd,
                    agent_env=agent_env,
                    state=state,
                )
            else:
                debug_output: list[str] = []
                agent_prompt = prompt
                attempt_count = 0

                while True:
                    agent_cmd = cmd.copy()

                    if session_id is not None:
                        agent_cmd.extend(["--session", session_id])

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

                    # Deliver the prompt on stdin rather than as a positional
                    # argument. `opencode run` quote-wraps a positional message
                    # that contains spaces and backslash-escapes the double
                    # quotes inside it (packages/opencode/src/cli/cmd/run.ts),
                    # so a prompt passed as an argument reaches the model -- and
                    # crosses the agent bridge -- as `"..."` with `\"` inside
                    # rather than as the task input. The bridge anchors
                    # main-thread tracking on the task input, and for prompts
                    # containing `"` that mismatch let opencode's session-title
                    # generation call displace the agent's answer as the sample
                    # output. Piped stdin is used verbatim (`resolveRunInput`,
                    # opencode >= 1.14.42; earlier versions prepend "\n" to it,
                    # which only costs exact-match anchoring for prompts under
                    # the bridge's 20-char containment floor), and also
                    # sidesteps argv length limits for long prompts.
                    # exec_remote closes stdin after writing `input`, giving
                    # opencode the EOF it needs.
                    if session_id is not None:
                        await _require_session(
                            sbox, session_id, storage_env, agent_cwd, user
                        )
                        if instruction_file is not None:
                            current_file = await _session_instructions(
                                sbox, instructions_dir, session_id, user, required=True
                            )
                            if current_file != instruction_file:
                                raise RuntimeError(
                                    f"Cannot resume OpenCode: instructions for {session_id} changed during setup."
                                )
                    check_agent_launch_limits()
                    result = await sbox.exec_remote(
                        cmd=agent_cmd,
                        options=ExecRemoteAwaitableOptions(
                            input=agent_prompt,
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
                        cli_error_msg = _clean_opencode_error(
                            result.stdout, result.stderr
                        )
                        raise RuntimeError(
                            f"Error executing opencode agent {result.returncode}: {cli_error_msg}"
                        )

                    reported_session_id = _session_id_from_output(result.stdout)
                    check_reported_session_id(
                        "OpenCode", session_id, reported_session_id
                    )
                    if session_id is None:
                        if reported_session_id is None:
                            raise RuntimeError(
                                "OpenCode did not report its native session ID."
                            )
                        session_id = reported_session_id
                        if instruction_file is not None:
                            # Preserve the configured path across attachment by ID.
                            link = await sbox.exec(
                                [
                                    "ln",
                                    "-s",
                                    Path(instruction_file).name,
                                    f"{instructions_dir}/{session_id}",
                                ],
                                user=user,
                            )
                            if not link.success:
                                raise RuntimeError(
                                    f"Cannot save instructions for OpenCode session {session_id}."
                                )
                    store().set(session_key, session_id)
                    store().set(instructions_key, instruction_file is not None)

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
                    debug_output.insert(0, "OpenCode Debug Output:")
                    trace("\n".join(debug_output))

        return bridge.state

    return agent_with(execute, name=name, description=description)


_SESSION_ID = re.compile(r"ses_[A-Za-z0-9]+")


def _normalize_session_id(value: str) -> str:
    if not _SESSION_ID.fullmatch(value):
        raise ValueError
    return value


def _session_id_from_output(stdout: str) -> str | None:
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            session_id = event.get("sessionID")
            if isinstance(session_id, str) and _SESSION_ID.fullmatch(session_id):
                return session_id
    return None


# OpenCode can create a session when --session names a missing ID.
_CHECK_SESSION = dedent("""\
    import os
    import sqlite3
    import sys
    from pathlib import Path

    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    db = os.environ.get("OPENCODE_DB") or "opencode.db"
    path = (data_home / "opencode" / db).absolute()
    if db == ":memory:" or not path.is_file():
        sys.exit(3)
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
        v2 = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_v2'"
        ).fetchone()
        query = "SELECT 1 FROM session_v2 WHERE id = ?" if v2 else (
            "SELECT 1 FROM session WHERE id = ?"
        )
        if conn.execute(query, (sys.argv[1],)).fetchone() is None:
            sys.exit(3)
    """)


async def _link_profile(
    sbox: SandboxEnvironment, profile: str, directory: str, user: str | None
) -> None:
    script = dedent("""\
        shopt -s nullglob dotglob
        for file in "$1"/*; do
            case ${file##*/} in skills|inspect-bridge-*) continue ;; esac
            ln -s -- "$file" "$2/"
        done
        for skill in "$1"/skills/*; do
            if [[ ! -e "$2/skills/${skill##*/}" ]]; then
                ln -s -- "$skill" "$2/skills/"
            fi
        done
        """)
    result = await sbox.exec(
        ["bash", "-ec", script, "link-profile", profile, directory], user=user
    )
    if not result.success:
        raise RuntimeError(f"Cannot link OpenCode profile {profile}: {result.stderr}")


async def _require_session(
    sbox: SandboxEnvironment,
    session_id: str | None,
    storage_env: dict[str, str],
    cwd: str,
    user: str | None,
) -> None:
    if not session_id:
        raise missing_session_error("OpenCode")
    result = await sbox.exec(
        ["python3", "-I", "-c", _CHECK_SESSION, session_id],
        cwd=cwd,
        env=storage_env,
        user=user,
    )
    if result.returncode == 3:
        raise missing_session_error("OpenCode", session_id)
    if not result.success:
        raise RuntimeError(
            f"Cannot resume OpenCode: unable to check session {session_id} using "
            f"the sandbox's python3 and sqlite3: {result.stderr.strip()}"
        )


async def _session_instructions(
    sbox: SandboxEnvironment,
    directory: str,
    session_id: str,
    user: str | None,
    *,
    required: bool,
) -> str | None:
    result = await sbox.exec(["readlink", f"{directory}/{session_id}"], user=user)
    if result.success:
        name = result.stdout.rstrip("\n")
        if re.fullmatch(r"[a-f0-9]{32}\.md", name):
            path = f"{directory}/{name}"
            if (await sbox.exec(["test", "-f", path], user=user)).success:
                return path
    elif not required:
        return None
    raise RuntimeError(
        f"Cannot resume OpenCode: instructions for {session_id} are missing."
    )


def resolve_mcp_servers(
    mcp_servers: Sequence[MCPServerConfig],
    direct_mcp_servers: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """Build OpenCode `mcp` config block from MCP server configs.

    OpenCode expects entries keyed by server name with either:
      - {"type": "local", "command": [...], "environment": {...}}
      - {"type": "remote", "url": "...", "headers": {...}}

    Servers named in `direct_mcp_servers` get `"codemode": false`, so
    OpenCode 2.x offers their tools as direct tools rather than inside Code
    Mode's `execute` tool. OpenCode 1.x has no Code Mode and accepts the key.
    """
    out: dict[str, dict[str, Any]] = {}
    for server in mcp_servers:
        config = server.model_dump(exclude={"name", "tools", "type"}, exclude_none=True)
        entry: dict[str, Any] = {"enabled": True}
        if isinstance(server, MCPServerConfigHTTP):
            entry["type"] = "remote"
            if "url" in config:
                entry["url"] = config.pop("url")
            if "headers" in config:
                entry["headers"] = config.pop("headers")
        else:
            entry["type"] = "local"
            # opencode expects the command as a single array including args
            command = config.pop("command", None)
            args = config.pop("args", None)
            if command is None:
                raise ValueError(f"Local MCP server {server.name!r} has no command")
            cmd_list = [command] if isinstance(command, str) else list(command)
            if args:
                cmd_list = cmd_list + list(args)
            entry["command"] = cmd_list
            env_block = config.pop("env", None)
            if env_block:
                entry["environment"] = env_block
        if server.name in direct_mcp_servers:
            entry["codemode"] = False
        out[server.name] = entry
    return out


def _clean_opencode_error(stdout: str, stderr: str) -> str:
    """Trim OpenCode CLI output to a manageable size for error messages."""
    combined = f"{stdout}\n{stderr}".strip()
    max_len = 2000
    if len(combined) > max_len:
        combined = combined[:max_len] + "... (truncated)"
    return combined if combined else "Unknown error (no output)"


async def _run_opencode_centaur(
    options: CentaurOptions,
    opencode_cmd: list[str],
    agent_env: dict[str, str],
    state: AgentState,
) -> None:
    instructions = (
        "OpenCode:\n\n"
        " - You may also use OpenCode via the 'opencode' command.\n"
        " - Use 'opencode run --continue' if you need to resume a previous opencode session."
    )

    # build .bashrc content - only export vars needed for the opencode alias,
    # not HOME which would break human_cli (PATH is needed for node)
    centaur_env = {k: v for k, v in agent_env.items() if k != "HOME"}
    agent_env_vars = [f'export {k}="{v}"' for k, v in centaur_env.items()]
    alias_cmd = shlex.join(opencode_cmd)
    alias_cmd = "alias opencode='" + alias_cmd.replace("'", "'\\''") + "'"
    bashrc = "\n".join(agent_env_vars + ["", alias_cmd])

    await run_centaur(options, instructions, bashrc, state)

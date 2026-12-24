"""Codex CLI agent via the ``codex-acp`` ACP adapter."""

import logging
import shlex
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

from inspect_ai.agent import (
    AgentBridgeContext,
    AgentState,
    SandboxAgentBridge,
    agent,
    sandbox_agent_bridge,
)
from inspect_ai.model import ChatMessage, GenerateFilter, Model, get_model
from inspect_ai.tool import Skill, ToolInfo, install_skills, read_skills
from inspect_ai.util import (
    ExecRemoteProcess,
    ExecRemoteStreamingOptions,
    SandboxEnvironment,
)
from inspect_ai.util import sandbox as sandbox_env
from typing_extensions import Unpack

from inspect_swe._codex_cli._events.detection import agent_message_recipients
from inspect_swe._codex_cli.config import (
    GUARDIAN_MODEL_SLUG,
    CodexAutoReview,
    CodexDeprecatedArgs,
    CodexWebSearch,
    codex_config_options,
    resolve_codex_auto_review,
    resolve_codex_auto_review_model_aliases,
    resolve_codex_deprecated_args,
    resolve_codex_web_search,
)
from inspect_swe._util.agentcontext import (
    ModelFilter,
    classify_filter,
    slug_map_classifier,
)
from inspect_swe._util.path import join_path
from inspect_swe._util.sandbox import next_bridge_port, sandbox_exec
from inspect_swe._util.toml import to_toml
from inspect_swe.acp import ACPAgent
from inspect_swe.acp.agent import ACPAgentParams

from .agentbinary import ensure_codex_acp_setup

logger = logging.getLogger(__name__)


def _config_override_line(key: str, value: str) -> str:
    try:
        if len(tomllib.loads(f"value = {value}")) == 1:
            return f"{key} = {value}"
    except tomllib.TOMLDecodeError:
        pass
    return to_toml({key: value})


def build_codex_acp_filter(
    filter: GenerateFilter | None, default_model: str
) -> ModelFilter:
    """Codex CLI (ACP) bridge filter: agent-context classification by requested slug.

    ``codex-acp`` has no JSONL/event stream for a `CodexConsumer` to parse,
    so there's no spawn_agent thread tracking or compaction-marker detection
    available here -- just the two stateless checks from
    `CodexConsumer.classify` (see `_codex_cli/_events/consumer.py`): the
    guardian slug, and under Multi-Agent V2 an inbound `agent_message`
    addressed to a path other than "/root", which only a sub-agent's
    request carries. Under V1 there is NO sub-agent detection: Codex's
    `spawn_agent` takes no per-agent model, so a spawned sub-agent requests
    the same ``default_model`` as the root thread and classifies "root". A
    filter gated on `is_root_agent()` therefore also steers V1 codex-acp
    sub-agents; the native `codex_cli` tracks spawned threads from model
    outputs the bridge hands its event sink.
    """
    by_slug = slug_map_classifier({default_model}, {GUARDIAN_MODEL_SLUG: "utility"})

    def classify(
        model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> AgentBridgeContext:
        context = by_slug(model, messages, tools)
        paths = agent_message_recipients(messages) - {"/root"}
        if context.kind != "utility" and paths:
            # the agent's path is its id, as for the native codex_cli
            return AgentBridgeContext(
                "subagent", subagent_id=paths.pop() if len(paths) == 1 else None
            )
        return context

    return classify_filter(filter, classify)


class CodexACPAgentParams(ACPAgentParams, CodexDeprecatedArgs, total=False):
    pass


class CodexCli(ACPAgent):
    """Codex CLI agent via the ``codex-acp`` ACP adapter.

    Subclasses :class:`ACPAgent` to provide Codex-specific setup
    (bridge, env vars, AGENTS.md, skills).
    """

    def __init__(
        self,
        *,
        web_search: CodexWebSearch = "live",
        goals: bool = True,
        auto_review: bool | CodexAutoReview = False,
        skills: list[str | Path | Skill] | None = None,
        home_dir: str | None = None,
        config_overrides: dict[str, str] | None = None,
        **kwargs: Unpack[CodexACPAgentParams],
    ) -> None:
        deprecated_args = cast(dict[str, Any], kwargs)
        self._disallowed_tools = resolve_codex_deprecated_args(
            {"disallowed_tools": deprecated_args.pop("disallowed_tools", None)}
        )
        self._web_search = resolve_codex_web_search(web_search, self._disallowed_tools)
        self._goals = goals
        self._auto_review = resolve_codex_auto_review(auto_review)
        self._resolved_skills = read_skills(skills) if skills else None
        self._home_dir = home_dir
        self._config_overrides = config_overrides or {}
        super().__init__(**cast(ACPAgentParams, kwargs))

    @asynccontextmanager
    async def _start_agent(
        self, state: AgentState
    ) -> AsyncIterator[tuple[ExecRemoteProcess, SandboxAgentBridge]]:
        sbox = sandbox_env(self.sandbox)
        model = get_model(self.model)
        default_model = model.canonical_name()

        # Use a unique port per agent invocation across all agent types to
        # avoid conflicts with codex-core's internal services and sibling
        # bridged agents in the same sandbox.
        port = next_bridge_port(sbox)

        async with sandbox_agent_bridge(
            state,
            # Serve every name outside model_aliases with this agent's own
            # Model instance (and its config, base URL and model args) rather
            # than the eval's model.
            model_resolver=lambda _name: model,
            model_aliases=resolve_codex_auto_review_model_aliases(
                self._auto_review, self.model_map
            ),
            filter=build_codex_acp_filter(self.filter, default_model),
            retry_refusals=self.retry_refusals,
            bridged_tools=self.bridged_tools or None,
            web_search=self._web_search != "disabled",
            port=port,
        ) as bridge:
            # Install node and codex-acp in the sandbox.
            acp_binary, node_binary = await ensure_codex_acp_setup(sbox, self.user)
            node_dir = str(Path(node_binary).parent)

            # Resolve CODEX_HOME (mirrors the non-ACP codex_cli agent).
            if self._home_dir is None:
                working_dir = await sandbox_exec(
                    sbox, "pwd", user=self.user, cwd=self.cwd
                )
                codex_home = join_path(working_dir, ".codex")
            else:
                codex_home = await sandbox_exec(
                    sbox,
                    f'eval echo "{self._home_dir}"',
                    user=self.user,
                    cwd=self.cwd,
                )
            await sandbox_exec(
                sbox, cmd=f"mkdir -p -- {shlex.quote(codex_home)}", user=self.user
            )

            # Write system prompt to AGENTS.md (Codex convention).
            resolved_prompt = self._resolve_system_prompt(state)
            if resolved_prompt:
                agents_md_path = self._agents_md_path(codex_home)
                await sbox.write_file(agents_md_path, resolved_prompt)

            # Install skills.
            if self._resolved_skills:
                skills_dir = join_path(codex_home, "skills")
                await install_skills(self._resolved_skills, sbox, self.user, skills_dir)

            # Write config.toml with model provider pointing at the bridge.
            # Use the canonical model name so the bridge can resolve it
            # via model_aliases (consistent with how claude-agent-acp passes
            # ANTHROPIC_MODEL).
            bridge_url = f"http://127.0.0.1:{bridge.port}/v1"
            config_toml_path = await self._config_toml_path(sbox, codex_home)
            toml_config: dict[str, Any] = {
                "model": default_model,
                "preferred_auth_method": "apikey",
                # overridden below by codex_config_options() when auto_review is enabled
                "approval_policy": "never",
                "sandbox_mode": "danger-full-access",
                "model_provider": "openai-proxy",
                "model_providers.openai-proxy": {
                    "name": "OpenAI Proxy",
                    "base_url": bridge_url,
                    "env_key": "OPENAI_API_KEY",
                    "wire_api": "responses",
                    "stream_idle_timeout_ms": 3_600_000,
                },
            }
            options = codex_config_options(
                self._web_search, self._goals, self._auto_review
            )
            override_lines = []
            for key, value in self._config_overrides.items():
                if key not in options:
                    toml_config.pop(key, None)
                    override_lines.append(_config_override_line(key, value))
            toml_config.update(options)
            await sbox.write_file(
                config_toml_path, "\n".join([*override_lines, to_toml(toml_config)])
            )

            # Environment variables (same as the non-ACP codex agent).
            agent_env = {
                "CODEX_HOME": codex_home,
                "OPENAI_API_KEY": "api-key",
                "OPENAI_BASE_URL": bridge_url,
                "RUST_LOG": "warning",
                "NO_BROWSER": "1",
                "PATH": f"{node_dir}:/usr/local/bin:/usr/bin:/bin",
            } | self.env

            # Start ACP adapter process.
            logger.info("Starting codex-acp adapter...")
            proc = await sbox.exec_remote(
                cmd=[acp_binary],
                options=ExecRemoteStreamingOptions(
                    stdin_open=True,
                    cwd=self.cwd,
                    env=agent_env,
                    user=self.user,
                ),
            )

            yield proc, bridge

    def _agents_md_path(self, codex_home: str) -> str:
        """Determine where to write AGENTS.md."""
        if self._home_dir is not None:
            return join_path(codex_home, "AGENTS.md")
        elif self.cwd is not None:
            return join_path(self.cwd, "AGENTS.md")
        return "AGENTS.md"

    async def _config_toml_path(
        self,
        sbox: SandboxEnvironment,
        codex_home: str,
    ) -> str:
        """Determine where to write config.toml."""
        if self._home_dir is not None:
            return join_path(codex_home, "config.toml")
        directory = ".codex" if self.cwd is None else join_path(self.cwd, ".codex")
        await sandbox_exec(
            sbox, cmd=f"mkdir -p -- {shlex.quote(directory)}", user=self.user
        )
        return join_path(directory, "config.toml")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@agent(name="Codex CLI")
def interactive_codex_cli(
    *,
    # Codex-specific
    web_search: CodexWebSearch = "live",
    goals: bool = True,
    auto_review: bool | CodexAutoReview = False,
    skills: list[str | Path | Skill] | None = None,
    home_dir: str | None = None,
    config_overrides: dict[str, str] | None = None,
    # Forwarded to ACPAgent
    **kwargs: Unpack[CodexACPAgentParams],
) -> ACPAgent:
    """Codex CLI agent via ACP.

    Uses the ``codex-acp`` adapter in a sandbox.  Supports
    multi-turn sessions and mid-turn interrupts.

    Args:
        web_search: Web search mode. Use ``"live"`` for live web search, ``"cached"`` for cached web search, or ``"disabled"`` to disable web search.
        goals: Enable Codex goal tools.
        auto_review: Enable Codex automated approval review (guardian): Codex runs
            with its own ``workspace-write`` sandbox and ``on-request`` approvals,
            with escalations adjudicated by a guardian model. Pass
            :class:`CodexAutoReview` to customize the guardian policy and model.
            Note: guardian adjudication depends on the codex-core embedded in the
            ``codex-acp`` adapter honoring ``approvals_reviewer`` (Codex CLI >=
            0.137.0 behavior); unlike `codex_cli()`, this cannot be version-checked
            here. If the embedded core instead surfaces an escalation as an ACP
            permission request, it is auto-approved.
        skills: Additional skills to make available.
        home_dir: Override for ``CODEX_HOME`` directory in the sandbox.
        config_overrides: Extra Codex config.toml key-value pairs.
        **kwargs: See :class:`ACPAgentParams` for all base options.
    """
    return CodexCli(
        web_search=web_search,
        goals=goals,
        auto_review=auto_review,
        skills=skills,
        home_dir=home_dir,
        config_overrides=config_overrides,
        **kwargs,
    )

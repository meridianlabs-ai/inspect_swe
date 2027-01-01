"""Base class for ACP-based agents running in sandboxes.

Subclasses implement ``_start_agent()`` to provide agent-specific
setup and return the running ``ExecRemoteProcess`` plus bridge handle.
"""

import logging
from abc import abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import anyio
import anyio.lowlevel
from acp import PROTOCOL_VERSION
from acp.client.connection import ClientSideConnection
from acp.schema import HttpMcpServer
from inspect_ai.agent import Agent, AgentState, BridgedToolsSpec, SandboxAgentBridge
from inspect_ai.log._samples import sample_active
from inspect_ai.model import ChatMessageSystem, GenerateFilter, Model, get_model
from inspect_ai.tool import MCPServerConfig, MCPServerConfigHTTP, Tool
from inspect_ai.util import ExecRemoteProcess
from inspect_ai.util import sandbox as sandbox_env
from typing_extensions import TypedDict, Unpack

from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.identity import refuse_sandbox_identity
from inspect_swe._util.mcp_ready import (
    DEFAULT_MCP_READY_TIMEOUT,
    wait_for_mcp_endpoints,
)
from inspect_swe._util.sandbox import resolve_agent_cwd

from .client import ACPError, acp_connection, format_acp_failure

logger = logging.getLogger(__name__)


def bridge_mcp_to_acp(configs: list[MCPServerConfigHTTP]) -> list[HttpMcpServer]:
    """Convert bridge ``MCPServerConfigHTTP`` objects to ACP ``HttpMcpServer``."""
    result: list[HttpMcpServer] = []
    for cfg in configs:
        result.append(
            HttpMcpServer(
                type="http",
                name=cfg.name,
                url=cfg.url,
                headers=[],
            )
        )
        logger.info("Bridge MCP -> ACP: %s @ %s", cfg.name, cfg.url)
    return result


class ACPAgentParams(TypedDict, total=False):
    """Keyword arguments accepted by :class:`ACPAgent`.

    Attributes:
        model: Model name or instance (defaults to the task's main model).
        filter: Filter for intercepting bridged model API requests.
        bridged_tools: Host-side Inspect tools exposed to the agent via MCP
            (plain Tools are grouped into one MCP server named ``tools``).
        mcp_servers: Additional MCP servers (HTTP configs are converted
            to ACP format for ``new_session``).
        system_prompt: Appended to the agent's default system prompt.
        retry_refusals: Number of times to retry on model refusals.
        model_map: Canonical model name -> Model or model name overrides.
        cwd: Working directory inside the sandbox. Defaults to the sandbox's
            working directory, or to the user's home directory if that is
            `/`. Skills and Codex's `AGENTS.md` and `.codex` directory are
            also written here (Codex's go to `home_dir` if that is set).
        env: Extra environment variables for the agent process.
        user: User to execute the agent as in the sandbox.
        sandbox: Sandbox environment name.
        mcp_ready_timeout: Seconds to wait for bridged MCP endpoints to serve
            tools before the agent launch errors.
    """

    model: str | Model | None
    filter: GenerateFilter | None
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None
    mcp_servers: list[MCPServerConfig] | None
    system_prompt: str | None
    retry_refusals: int | None
    model_map: dict[str, str | Model] | None
    cwd: str | None
    env: dict[str, str] | None
    user: str | None
    sandbox: str | None
    mcp_ready_timeout: float


class ACPAgent(Agent):
    """Base class for ACP-based agents running in sandboxes.

    Manages the ACP lifecycle (connection, session, MCP announcement,
    cleanup).  Subclasses implement :meth:`_start_agent` for
    agent-specific setup.

    Sets up the ACP lifecycle, exposes ``.conn`` and ``.session_id``,
    signals ``.ready``, then blocks until the task is cancelled.  The
    caller drives all prompts via ``conn.prompt()`` / ``conn.cancel()``.

    ``.ready`` is set while a session is usable, and can be awaited before
    the agent is called.  A new event replaces it when the session ends, so
    read it from the agent for each run.  It is not set if the agent fails to
    start: run the agent and the code that waits in one task group, so that
    the agent's error cancels the wait.
    """

    def __init__(self, **kwargs: Unpack[ACPAgentParams]) -> None:
        if sample_active() is None:
            raise RuntimeError(
                f"{type(self).__name__} must be created within an active sample "
                f"(e.g. inside a solver's solve() function), not at task "
                f"definition time. Each sample needs its own ACP agent instance "
                f"to avoid sharing connection state across samples."
            )

        self.conn: ClientSideConnection | None = None
        self.session_id: str | None = None

        self.model: str | Model = kwargs.get("model") or get_model()
        self.filter = kwargs.get("filter")
        self.bridged_tools: list[BridgedToolsSpec] = (
            resolve_bridged_tools(kwargs.get("bridged_tools")) or []
        )
        self.mcp_servers: list[MCPServerConfig] = kwargs.get("mcp_servers") or []
        self.system_prompt = kwargs.get("system_prompt")
        self.retry_refusals = kwargs.get("retry_refusals")
        # "" until the first __call__ resolves the default inside the sandbox;
        # later calls keep the resolved directory
        self.cwd: str = kwargs.get("cwd") or ""
        self.env: dict[str, str] = kwargs.get("env") or {}
        self.user = kwargs.get("user")
        self.sandbox = kwargs.get("sandbox")
        mcp_ready_timeout = kwargs.get("mcp_ready_timeout")
        self.mcp_ready_timeout = (
            DEFAULT_MCP_READY_TIMEOUT
            if mcp_ready_timeout is None
            else mcp_ready_timeout
        )

        self.model_map: dict[str, str | Model] = self._build_model_map()
        model_map_override = kwargs.get("model_map")
        if model_map_override:
            self.model_map.update(model_map_override)

        self.ready = anyio.Event()  # signals conn/session_id are usable

    def _build_model_map(self) -> dict[str, str | Model]:
        """Map canonical model name -> Model instance. Subclasses can override to add entries."""
        model = get_model(self.model)
        return {model.canonical_name(): model}

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    @asynccontextmanager
    async def _start_agent(
        self,
        state: AgentState,
    ) -> AsyncIterator[tuple[ExecRemoteProcess, SandboxAgentBridge]]:
        """Launch the ACP adapter process.  Yield ``(proc, bridge)``.

        *proc* is the ``ExecRemoteProcess`` with ``stdin_open=True``.
        *bridge* tracks conversation history and provides
        ``mcp_server_configs`` for bridged tools.

        The base class handles the ACP lifecycle (connection, initialize,
        new_session, close) around whatever this method yields.
        """
        yield  # type: ignore[misc]

    def _resolve_system_prompt(self, state: AgentState) -> str | None:
        """Merge system messages from *state* with ``self.system_prompt``."""
        parts = [m.text for m in state.messages if isinstance(m, ChatMessageSystem)]
        if self.system_prompt is not None:
            parts.append(self.system_prompt)
        return "\n\n".join(parts) if parts else None

    async def _wait_for_active_session(
        self,
        feeder: Any,
        error_info: Any,
    ) -> None:
        """Wait for the ACP adapter to exit and preserve stderr on failure."""
        try:
            await feeder
        except RuntimeError as ex:
            message = format_acp_failure(
                phase="active_session",
                error_info=error_info,
                acp_error=ex,
            )
            raise ACPError(message) from ex
        if error_info.exit_code != 0:
            raise ACPError(
                format_acp_failure(
                    phase="active_session",
                    error_info=error_info,
                    acp_error=(
                        "ACP adapter process exited with an error while session was still active."
                    ),
                )
            )

    # ------------------------------------------------------------------
    # Agent protocol
    # ------------------------------------------------------------------

    async def __call__(
        self, state: AgentState, *args: Any, **kwargs: Any
    ) -> AgentState:
        refuse_sandbox_identity(f"ACP agent {type(self).__name__}", self.sandbox)
        # Callers may already be waiting on an unset event, so keep it. It is
        # set here only if another run of this agent hasn't been torn down yet.
        if self.ready.is_set():
            self.ready = anyio.Event()
        try:
            self.cwd = await resolve_agent_cwd(
                sandbox_env(self.sandbox), self.user, self.cwd or None
            )
            async with self._start_agent(state) as (proc, bridge):
                try:
                    all_configs: list[MCPServerConfigHTTP] = [
                        c
                        for c in self.mcp_servers
                        if isinstance(c, MCPServerConfigHTTP)
                    ]
                    all_configs.extend(bridge.mcp_server_configs)
                    acp_mcp_servers = bridge_mcp_to_acp(all_configs)

                    # Wait for the BRIDGE proxy MCP endpoints to be ready
                    # before starting the ACP session. Some agents (e.g.
                    # gemini CLI) connect to MCP servers synchronously during
                    # new_session and will silently skip tools if the proxy
                    # isn't ready yet. Static caller-provided servers are not
                    # probed: they may require auth headers the probe does not
                    # carry, and their availability is the caller's contract.
                    bridged_http_configs = [
                        c
                        for c in bridge.mcp_server_configs
                        if isinstance(c, MCPServerConfigHTTP)
                    ]
                    if bridged_http_configs:
                        await wait_for_mcp_endpoints(
                            bridged_http_configs,
                            bridge,
                            sandbox=self.sandbox,
                            timeout=self.mcp_ready_timeout,
                            required=True,
                        )

                    async with acp_connection(proc) as (conn, feeder, error_info):
                        logger.info("ACP: initializing...")
                        await conn.initialize(protocol_version=PROTOCOL_VERSION)

                        logger.info(
                            "ACP: creating session (cwd=%s, mcp_servers=%d)",
                            self.cwd,
                            len(acp_mcp_servers),
                        )

                        session = await conn.new_session(
                            cwd=self.cwd,
                            mcp_servers=acp_mcp_servers or None,  # type: ignore[arg-type]
                        )

                        self.conn = conn
                        self.session_id = session.session_id

                        ready = self.ready
                        try:
                            ready.set()
                            # Let woken callers see the session even if the
                            # adapter has already exited.
                            await anyio.lowlevel.checkpoint()
                            # Block until either the caller cancels the task or
                            # the ACP adapter process exits.
                            await self._wait_for_active_session(feeder, error_info)
                        finally:
                            self.conn = None
                            self.session_id = None
                            # Callers that wait before the next run must not
                            # see this run's event. Keep an event that a newer
                            # run has already put in its place.
                            if self.ready is ready:
                                self.ready = anyio.Event()
                finally:
                    state.messages = bridge.state.messages
                    state.output = bridge.state.output
        except anyio.get_cancelled_exc_class():
            # Return partial state instead of propagating -- cleanup
            # already happened in the finally blocks above.
            logger.info("ACPAgent: cancelled, returning partial state")

        return state

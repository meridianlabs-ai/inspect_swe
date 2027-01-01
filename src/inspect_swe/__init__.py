from inspect_ai.agent import (
    AgentBridgeContext,
    current_agent_bridge_context,
    is_root_agent,
    is_sub_agent,
)

from ._antigravity.antigravity import antigravity
from ._claude_code.claude_code import claude_code
from ._codex_cli.codex_cli import codex_cli
from ._codex_cli.config import CodexAutoReview
from ._deepseek_harness.deepseek_harness import deepseek_harness
from ._freehand.freehand import freehand
from ._gemini_cli.gemini_cli import gemini_cli
from ._grok_build.grok_build import grok_build
from ._kimi_code.kimi_code import kimi_code
from ._mini_swe_agent.mini_swe_agent import mini_swe_agent
from ._opencode.opencode import opencode
from ._pi.pi import pi
from ._tools.download import (
    AgentBinary,
    cached_agent_binaries,
    download_agent_binary,
    resolve_agent_version,
)
from ._util.agentbinary import AgentBinaryInstall, AgentBinaryOrigin
from ._util.agentwheel import download_wheels_tarball
from ._util.centaur import CentaurOptions
from ._util.sandbox import SandboxPlatform
from .acp import ACPAgent, ACPAgentParams, acp_connection, bridge_mcp_to_acp
from .acp._agents.claude_code import interactive_claude_code
from .acp._agents.codex_cli import interactive_codex_cli
from .acp._agents.gemini_cli import interactive_gemini_cli

try:
    from ._version import __version__
except ImportError:
    __version__ = "unknown"


__all__ = [
    "ACPAgent",
    "ACPAgentParams",
    "acp_connection",
    "bridge_mcp_to_acp",
    "antigravity",
    "claude_code",
    "codex_cli",
    "deepseek_harness",
    "freehand",
    "gemini_cli",
    "grok_build",
    "kimi_code",
    "mini_swe_agent",
    "opencode",
    "pi",
    "interactive_claude_code",
    "interactive_codex_cli",
    "interactive_gemini_cli",
    "download_agent_binary",
    "cached_agent_binaries",
    "resolve_agent_version",
    "AgentBinary",
    "AgentBinaryInstall",
    "AgentBinaryOrigin",
    "SandboxPlatform",
    "CentaurOptions",
    "CodexAutoReview",
    "AgentBridgeContext",
    "current_agent_bridge_context",
    "is_root_agent",
    "is_sub_agent",
    "__version__",
    "download_wheels_tarball",
]

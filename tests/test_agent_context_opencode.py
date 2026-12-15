"""Tests for OpenCode's agent-context classification via config-injected slugs.

OpenCode has no live consumer/event stream to drive attribution (unlike
codex_cli/claude_code), so — per probe P2 (agent-bridge-context plan,
live-verified 2026-08-08, per-agent `model` config IS honored) —
`opencode()` injects sentinel model slugs into the generated global
config (`build_opencode_config_overrides`) and classifies purely by the
requested slug (`build_opencode_filter`, backed by the shared
`slug_map_classifier`). See the module docstring in
`inspect_swe._opencode.opencode` for the full sentinel-choice rationale,
including this task's own live-verification run: a first attempt using a
non-catalog synthetic sentinel (`anthropic/inspect-subagent`) was REJECTED
by OpenCode's runtime ("Model not found") even though the config *schema*
places no catalog constraint on the field, so the shipped sentinels
(`_SENTINEL_MODELS`) are real, distinct, same-provider catalog ids, and only
LIVE-VERIFIED providers are injected at all (currently anthropic; openai and
google take the no-injection path) — and a follow-up spec review (caveat 4):
since sentinels are fixed real model ids, a caller's
`opencode_model` can legitimately collide with one, so
`build_opencode_config_overrides` selects around collisions with the
primary (and, for the small-model role, the chosen subagent sentinel too),
omitting a role's override rather than falling back to an unverified id.
"""

import importlib
from typing import Any
from unittest.mock import AsyncMock

import pytest
from inspect_ai import Task, eval
from inspect_ai.agent import (
    AgentBridgeContext,
    AgentState,
    BridgedToolsSpec,
    current_agent_bridge_context,
)
from inspect_ai.agent._bridge.context import bridged_request_scope
from inspect_ai.agent._bridge.util import resolve_inspect_model
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.tool._mcp._config import MCPServerConfigHTTP
from inspect_swe import opencode
from inspect_swe._opencode.opencode import (
    _SENTINEL_MODELS,
    OPENCODE_BUILTIN_SUBAGENTS,
    _bare_model_id,
    _select_sentinel,
    build_opencode_config,
    build_opencode_config_overrides,
    build_opencode_filter,
)
from inspect_swe._util.agentcontext import ModelFilter

from tests.conftest import skip_if_github_rate_limited, skip_if_no_docker

# the package re-exports the `opencode` agent *function* under the same name
# as the module, so reach the module itself for monkeypatching/logger access
opencode_module = importlib.import_module("inspect_swe._opencode.opencode")

_ANTHROPIC_PRIMARY = "anthropic/claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# _bare_model_id
# ---------------------------------------------------------------------------


def test_bare_model_id_strips_provider_prefix() -> None:
    assert _bare_model_id("anthropic/claude-sonnet-4-6") == "claude-sonnet-4-6"


def test_bare_model_id_passes_through_unprefixed() -> None:
    assert _bare_model_id("claude-sonnet-4-6") == "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# _select_sentinel
# ---------------------------------------------------------------------------


def test_select_sentinel_picks_first_non_excluded_candidate() -> None:
    assert _select_sentinel(("a", "b", "c"), ("a",)) == "b"


def test_select_sentinel_returns_none_when_all_excluded() -> None:
    assert _select_sentinel(("a", "b", "c"), ("a", "b", "c")) is None


def test_select_sentinel_no_exclusions_picks_first() -> None:
    assert _select_sentinel(("a", "b", "c"), ()) == "a"


# ---------------------------------------------------------------------------
# build_opencode_config_overrides — config-generation (no collision)
# ---------------------------------------------------------------------------


def test_config_overrides_set_small_model_to_distinct_sentinel() -> None:
    config, _subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert small_model_sentinel is not None
    assert config["small_model"] == small_model_sentinel
    assert small_model_sentinel.startswith("anthropic/")


def test_config_overrides_route_builtin_subagents_to_subagent_sentinel() -> None:
    config, subagent_sentinel, _small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert subagent_sentinel is not None
    for name in OPENCODE_BUILTIN_SUBAGENTS:
        # only `model` is set on built-ins — no prompt/description/mode
        assert config["agent"][name] == {"model": subagent_sentinel}


def test_config_overrides_agent_map_is_exactly_the_builtin_subagents() -> None:
    """Caveat 1: only the three built-in subagents get a per-agent override.

    In particular the utility agents (title/summary/compaction) get NONE:
    unverified, and on an install where those names aren't reserved each
    entry would create a spawnable agent whose traffic stamps "utility" —
    so `is_sub_agent()` would miss real delegation. `small_model` is the
    only utility-routing mechanism set. Literal names, so a drift in
    `OPENCODE_BUILTIN_SUBAGENTS` itself is caught too.
    """
    config, _subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert small_model_sentinel is not None
    assert config["small_model"] == small_model_sentinel
    assert set(config["agent"]) == {"general", "explore", "scout"}


def test_config_overrides_use_configured_provider_id(monkeypatch: Any) -> None:
    """Sentinels are prefixed with whichever provider `opencode_model` names.

    So the sentinel requests still resolve through the provider entry whose
    baseURL was overridden to the bridge. Only anthropic is live-verified,
    so a second provider is monkeypatched in to exercise the prefixing.
    """
    monkeypatch.setitem(
        _SENTINEL_MODELS,
        "openai",
        (("gpt-5-mini", "gpt-5-nano"), ("gpt-5-nano", "gpt-4o-mini")),
    )
    config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "openai", "openai/gpt-5"
    )
    assert subagent_sentinel is not None and small_model_sentinel is not None
    assert subagent_sentinel.startswith("openai/")
    assert small_model_sentinel.startswith("openai/")
    assert config["agent"]["general"]["model"].startswith("openai/")


def test_config_overrides_subagent_and_small_sentinels_are_distinct() -> None:
    _config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert subagent_sentinel != small_model_sentinel


def test_config_overrides_default_picks_are_the_live_verified_pair() -> None:
    """Regression guard for the live-verified rejection.

    A first attempt used a non-catalog synthetic id
    (`anthropic/inspect-subagent`) and OpenCode's runtime rejected it
    ("Model not found") even though nothing in the config schema forbids
    it. The shipped anthropic defaults must never regress to a fabricated
    id — the subagent pick is the id live-verified as accepted; the
    small-model pick is the id the live run set (observed as a silent
    no-op for title-gen, caveat 1).
    """
    _config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert subagent_sentinel == "anthropic/claude-haiku-4-5-20251001"
    assert small_model_sentinel == "anthropic/claude-3-5-haiku-20241022"


def test_config_overrides_unrecognized_provider_skips_injection() -> None:
    """No sentinel table entry -> no injection attempt (avoids guessing a

    catalog id and risking the same "Model not found" failure mode).
    """
    config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "some-unrecognized-provider", "some-unrecognized-provider/some-model"
    )
    assert config == {}
    assert subagent_sentinel is None
    assert small_model_sentinel is None


@pytest.mark.parametrize(
    "provider_id,opencode_model",
    [("openai", "openai/gpt-5"), ("google", "google/gemini-2.5-pro")],
)
def test_config_overrides_unverified_providers_skip_injection(
    provider_id: str, opencode_model: str
) -> None:
    """Caveat 3: openai/google candidates exist but are NOT live-verified.

    A catalog-rejected `agent.*.model` hard-fails the sub-agent's Task call
    ("Model not found") and the rejected request never reaches the bridge,
    so an unverified guess could silently break built-in delegation that
    works fine unaided. These providers take the no-injection path.
    """
    config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        provider_id, opencode_model
    )
    assert config == {}
    assert subagent_sentinel is None
    assert small_model_sentinel is None


def test_config_overrides_warn_once_per_unverified_provider(
    monkeypatch: Any, caplog: Any
) -> None:
    monkeypatch.setattr(opencode_module, "_warned_unverified_providers", set())
    with caplog.at_level("WARNING", logger=opencode_module.logger.name):
        build_opencode_config_overrides("openai", "openai/gpt-5")
        build_opencode_config_overrides("openai", "openai/gpt-5")
        build_opencode_config_overrides("google", "google/gemini-2.5-pro")
    messages = [r.getMessage() for r in caplog.records]
    assert sum("'openai'" in m for m in messages) == 1
    assert sum("'google'" in m for m in messages) == 1


# ---------------------------------------------------------------------------
# build_opencode_config_overrides — primary-collision guard (caveat 4)
# ---------------------------------------------------------------------------


def test_config_overrides_primary_equals_subagent_sentinel_omits_override() -> None:
    """`opencode_model` == the (single, verified) subagent sentinel -> omit.

    The exact scenario spec review flagged: a caller configures
    `opencode_model="anthropic/claude-haiku-4-5-20251001"`, our subagent
    sentinel. Falling back to an unverified alternate would risk the hard
    "Model not found" failure (caveat 3; models.dev lists no Claude 3.x
    ids), so the built-in subagent overrides are omitted entirely and that
    traffic classifies "root". The small-model role is unaffected.
    """
    config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", "anthropic/claude-haiku-4-5-20251001"
    )
    assert subagent_sentinel is None
    for name in OPENCODE_BUILTIN_SUBAGENTS:
        assert name not in config.get("agent", {})
    assert "agent" not in config
    assert small_model_sentinel is not None
    assert config["small_model"] == small_model_sentinel
    assert small_model_sentinel != "anthropic/claude-haiku-4-5-20251001"


def test_subagent_role_has_a_single_verified_candidate() -> None:
    """Caveat 4: no unverified alternates for the hard-failing role."""
    subagent_candidates, _small_model_candidates = _SENTINEL_MODELS["anthropic"]
    assert subagent_candidates == ("claude-haiku-4-5-20251001",)


def test_config_overrides_primary_equals_default_small_model_sentinel_falls_back() -> (
    None
):
    """Mirror case for the small-model role."""
    config, _subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", "anthropic/claude-3-5-haiku-20241022"
    )
    assert small_model_sentinel is not None
    assert small_model_sentinel != "anthropic/claude-3-5-haiku-20241022"
    assert config["small_model"] == small_model_sentinel


def test_config_overrides_small_model_avoids_chosen_subagent_sentinel(
    monkeypatch: Any,
) -> None:
    """Small-model selection also excludes whatever subagent sentinel was chosen.

    The real anthropic lists don't share an id, so a small-model list whose
    first candidate IS the subagent sentinel is monkeypatched in; the pick
    must skip to the next candidate.
    """
    monkeypatch.setitem(
        _SENTINEL_MODELS,
        "anthropic",
        (
            ("claude-haiku-4-5-20251001",),
            ("claude-haiku-4-5-20251001", "claude-3-5-haiku-20241022"),
        ),
    )
    config, subagent_sentinel, small_model_sentinel = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert subagent_sentinel == "anthropic/claude-haiku-4-5-20251001"
    assert small_model_sentinel == "anthropic/claude-3-5-haiku-20241022"
    assert config["agent"]["general"]["model"] != config["small_model"]


# ---------------------------------------------------------------------------
# build_opencode_config — full-dict snapshot
# ---------------------------------------------------------------------------
#
# Guards the actual config written to the sandbox (execute() calls this
# function verbatim -- see opencode.py). Without a test observing the
# ASSEMBLED dict, a future refactor could drop the `agent_context_config`
# spread and silently kill agent-context classification while every other
# test (which only exercises the builder functions in isolation) stayed
# green.


def test_build_opencode_config_full_snapshot() -> None:
    agent_context_config, _subagent_sentinel, _small_model_sentinel = (
        build_opencode_config_overrides("anthropic", _ANTHROPIC_PRIMARY)
    )
    mcp_servers = [
        MCPServerConfigHTTP(
            type="http", name="test-server", url="http://example.com/mcp"
        )
    ]

    config = build_opencode_config(
        "anthropic",
        "http://localhost:3001/v1",
        agent_context_config,
        True,  # skills_enabled
        mcp_servers,
    )

    assert config == {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "anthropic": {"options": {"baseURL": "http://localhost:3001/v1"}},
        },
        "small_model": "anthropic/claude-3-5-haiku-20241022",
        "agent": {
            "general": {"model": "anthropic/claude-haiku-4-5-20251001"},
            "explore": {"model": "anthropic/claude-haiku-4-5-20251001"},
            "scout": {"model": "anthropic/claude-haiku-4-5-20251001"},
        },
        "permission": {"skill": {"*": "allow"}},
        "mcp": {
            "test-server": {
                "enabled": True,
                "type": "remote",
                "url": "http://example.com/mcp",
            }
        },
    }


def test_build_opencode_config_without_skills_or_mcp_omits_those_keys() -> None:
    config = build_opencode_config(
        "anthropic", "http://localhost:3001/v1", {}, False, []
    )
    assert config == {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "anthropic": {"options": {"baseURL": "http://localhost:3001/v1"}},
        },
    }
    assert "permission" not in config
    assert "mcp" not in config
    assert "agent" not in config
    assert "small_model" not in config


def test_build_opencode_config_keeps_proposal_requiring_bridged_tools_direct() -> None:
    """Only bridged servers that require a proposal turn Code Mode off."""
    servers = [
        MCPServerConfigHTTP(type="http", name=name, url=f"http://example.com/{name}")
        for name in ("proposed", "exempt", "user")
    ]
    bridged_tools = [
        BridgedToolsSpec(name="proposed", tools=[]),
        BridgedToolsSpec(name="exempt", tools=[], require_proposal=False),
    ]

    mcp = build_opencode_config(
        "anthropic", "http://localhost:3001/v1", {}, False, servers, bridged_tools
    )["mcp"]

    assert mcp["proposed"]["codemode"] is False
    assert "codemode" not in mcp["exempt"]
    assert "codemode" not in mcp["user"]


# ---------------------------------------------------------------------------
# build_opencode_filter — classifier wiring
# ---------------------------------------------------------------------------

_SUBAGENT_SENTINEL = "anthropic/claude-haiku-4-5-20251001"
_SMALL_MODEL_SENTINEL = "anthropic/claude-3-5-haiku-20241022"


async def _invoke(wrapped: ModelFilter, slug: str | None) -> AgentBridgeContext | None:
    with bridged_request_scope(slug):
        await wrapped(
            get_model("mockllm/model"),
            [ChatMessageUser(content="hi")],
            [],
            None,
            GenerateConfig(),
        )
        return current_agent_bridge_context()


def _filter(
    user_filter: Any = None,
    opencode_model: str = _ANTHROPIC_PRIMARY,
    subagent_sentinel: str | None = _SUBAGENT_SENTINEL,
    small_model_sentinel: str | None = _SMALL_MODEL_SENTINEL,
) -> ModelFilter:
    return build_opencode_filter(
        user_filter, opencode_model, subagent_sentinel, small_model_sentinel
    )


async def test_opencode_filter_stamps_root_for_primary_slug() -> None:
    wrapped = _filter()
    assert await _invoke(wrapped, "claude-sonnet-4-6") == AgentBridgeContext("root")


async def test_opencode_filter_stamps_subagent_for_sentinel_slug() -> None:
    wrapped = _filter()
    assert await _invoke(wrapped, "claude-haiku-4-5-20251001") == AgentBridgeContext(
        "subagent"
    )


async def test_opencode_filter_stamps_utility_for_small_model_sentinel_slug() -> None:
    wrapped = _filter()
    assert await _invoke(wrapped, "claude-3-5-haiku-20241022") == AgentBridgeContext(
        "utility"
    )


async def test_opencode_filter_stamps_unknown_for_unrecognized_slug() -> None:
    wrapped = _filter()
    assert await _invoke(wrapped, "some-unrecognized-slug") == AgentBridgeContext(
        "unknown"
    )


async def test_opencode_filter_stamps_unknown_with_no_bridge_request_info() -> None:
    wrapped = _filter()
    assert await _invoke(wrapped, None) == AgentBridgeContext("unknown")


async def test_opencode_filter_root_slug_matches_bare_id_not_provider_prefixed() -> (
    None
):
    """Root slug must be checked bare — OpenCode never sends the provider prefix."""
    wrapped = _filter()
    assert await _invoke(wrapped, "anthropic/claude-sonnet-4-6") != AgentBridgeContext(
        "root"
    )


async def test_opencode_filter_tracks_configured_opencode_model() -> None:
    """The root slug tracks whatever `opencode_model` was configured, not a fixed default."""
    wrapped = _filter(
        opencode_model="openai/gpt-5", subagent_sentinel=None, small_model_sentinel=None
    )
    assert await _invoke(wrapped, "gpt-5") == AgentBridgeContext("root")


async def test_opencode_filter_delegates_to_user_filter() -> None:
    seen: dict[str, Any] = {}

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> None:
        seen["ctx"] = current_agent_bridge_context()
        return None

    wrapped = _filter(user_filter)
    result = await _invoke(wrapped, "claude-haiku-4-5-20251001")
    assert result == AgentBridgeContext("subagent")
    assert seen["ctx"] == AgentBridgeContext("subagent")


async def test_opencode_filter_without_sentinels_falls_back_to_root_or_unknown() -> (
    None
):
    """Unrecognized-provider case: no subagent/utility classification is possible.

    `kind_by_slug` is empty, so anything other than the primary slug is
    "unknown" (never misclassified as subagent/utility).
    """
    wrapped = build_opencode_filter(None, "some-provider/some-model", None, None)
    assert await _invoke(wrapped, "some-model") == AgentBridgeContext("root")
    assert await _invoke(wrapped, "some-other-model") == AgentBridgeContext("unknown")


# ---------------------------------------------------------------------------
# build_opencode_filter — sentinel colliding with the root slug (caveat 4)
# ---------------------------------------------------------------------------
#
# `build_opencode_config_overrides` never hands `build_opencode_filter` a
# sentinel equal to the primary (it selects around exactly this), but
# `build_opencode_filter` is independently importable/callable. It passes
# the maps straight through, so a collision is resolved by the shared
# `slug_map_classifier`: it warns once at construction and drops the
# shadowed `kind_by_slug` entry, so the request classifies "root" (matching
# the actual wire slug) rather than "subagent"/"utility".

_AGENTCONTEXT_LOGGER = "inspect_swe._util.agentcontext"


async def test_opencode_filter_sentinel_colliding_with_root_classifies_root(
    caplog: Any,
) -> None:
    with caplog.at_level("WARNING", logger=_AGENTCONTEXT_LOGGER):
        wrapped = build_opencode_filter(
            None,
            _ANTHROPIC_PRIMARY,
            subagent_sentinel=_ANTHROPIC_PRIMARY,  # collides with opencode_model
            small_model_sentinel=_SMALL_MODEL_SENTINEL,
        )
    warnings = [
        r for r in caplog.records if r.name == _AGENTCONTEXT_LOGGER and r.levelno >= 30
    ]
    assert len(warnings) == 1
    assert "claude-sonnet-4-6" in warnings[0].getMessage()

    assert await _invoke(wrapped, "claude-sonnet-4-6") == AgentBridgeContext("root")
    # the small-model sentinel, uninvolved in the collision, still works
    assert await _invoke(wrapped, "claude-3-5-haiku-20241022") == AgentBridgeContext(
        "utility"
    )


async def test_opencode_filter_small_model_sentinel_colliding_with_root_classifies_root(
    caplog: Any,
) -> None:
    """Mirror case for the small-model sentinel."""
    with caplog.at_level("WARNING", logger=_AGENTCONTEXT_LOGGER):
        wrapped = build_opencode_filter(
            None,
            _ANTHROPIC_PRIMARY,
            subagent_sentinel=_SUBAGENT_SENTINEL,
            small_model_sentinel=_ANTHROPIC_PRIMARY,  # collides with opencode_model
        )
    warnings = [
        r for r in caplog.records if r.name == _AGENTCONTEXT_LOGGER and r.levelno >= 30
    ]
    assert len(warnings) == 1

    assert await _invoke(wrapped, "claude-sonnet-4-6") == AgentBridgeContext("root")
    assert await _invoke(wrapped, "claude-haiku-4-5-20251001") == AgentBridgeContext(
        "subagent"
    )


# ---------------------------------------------------------------------------
# sentinel routing follows a caller alias on the primary slug
# ---------------------------------------------------------------------------


class _BridgeCaptured(Exception):
    pass


async def _bridge_aliases(
    monkeypatch: Any, **opencode_args: Any
) -> dict[str, str | Model] | None:
    """The `model_aliases` opencode() hands sandbox_agent_bridge."""
    captured: dict[str, Any] = {}

    def fake_bridge(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _BridgeCaptured()

    monkeypatch.setattr(opencode_module, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(opencode_module, "sandbox_env", lambda *_: AsyncMock())
    agent = opencode_module.opencode(**opencode_args)
    with pytest.raises(_BridgeCaptured):
        await agent(AgentState(messages=[]))
    aliases: dict[str, str | Model] | None = captured["model_aliases"]
    return aliases


async def test_subagent_sentinel_follows_caller_alias_on_primary(
    monkeypatch: Any,
) -> None:
    aliases = await _bridge_aliases(
        monkeypatch,
        model="mockllm/fallback",
        model_aliases={"claude-sonnet-4-6": "mockllm/primary-override"},
    )
    assert aliases is not None
    _, subagent, small = build_opencode_config_overrides(
        "anthropic", _ANTHROPIC_PRIMARY
    )
    assert subagent is not None and small is not None

    def resolve(sentinel: str) -> str:
        return resolve_inspect_model(
            _bare_model_id(sentinel), aliases, "inspect/mockllm/fallback"
        ).name

    # built-in sub-agents inherited the primary slug (and its alias) before
    # injection; small-model traffic went to OpenCode's catalog small model,
    # which the fallback served
    assert resolve(subagent) == "primary-override"
    assert resolve(small) == "fallback"


async def test_caller_alias_on_sentinel_wins(monkeypatch: Any) -> None:
    aliases = await _bridge_aliases(
        monkeypatch,
        model_aliases={
            "claude-sonnet-4-6": "mockllm/primary-override",
            "claude-haiku-4-5-20251001": "mockllm/sub-override",
        },
    )
    assert aliases is not None
    assert aliases["claude-haiku-4-5-20251001"] == "mockllm/sub-override"


async def test_no_caller_alias_on_primary_passes_aliases_through(
    monkeypatch: Any,
) -> None:
    other: dict[str, str | Model] = {"something-else": "mockllm/x"}
    assert await _bridge_aliases(monkeypatch, model_aliases=other) == other
    assert await _bridge_aliases(monkeypatch) is None


class _DelegateOnce:
    """Bridge filter that has the root agent delegate once to `general`.

    Records the agent-context kind of every request so the test can confirm
    both the primary and the subagent sentinel reached the bridge.
    """

    def __init__(self) -> None:
        self.kinds: list[str] = []

    async def __call__(
        self,
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | None:
        context = current_agent_bridge_context()
        assert context is not None
        kind = context.kind
        self.kinds.append(kind)
        if kind == "root" and self.kinds.count("root") == 1:
            # OpenCode 2.x replaced the `task` tool with `subagent`.
            request = {
                "description": "Say hello",
                "prompt": "Reply with the word hello.",
            }
            if any(tool.name == "subagent" for tool in tools):
                tool_name, arguments = "subagent", {**request, "agent": "general"}
            else:
                tool_name, arguments = "task", {**request, "subagent_type": "general"}
            return ModelOutput.for_tool_call(
                model=str(model), tool_name=tool_name, tool_arguments=arguments
            )
        return ModelOutput.from_content(str(model), "hello")


@skip_if_no_docker
@pytest.mark.slow
def test_default_models_are_accepted_by_current_opencode() -> None:
    """Current OpenCode accepts the default `opencode_model` and sentinel.

    OpenCode rejects model ids missing from (or deprecated in) its bundled
    models.dev catalog before any request reaches the bridge, so this runs
    the latest release end to end on a mock model.
    """
    capture = _DelegateOnce()
    task = Task(
        dataset=[Sample(input="Delegate a greeting to the general agent.")],
        solver=opencode(filter=capture),
        sandbox="docker",
    )
    log = eval(task, model="mockllm/model", limit=1, time_limit=300)[0]

    skip_if_github_rate_limited(log.error.message if log.error else None)
    assert log.status == "success", log.error
    assert "subagent" in capture.kinds, capture.kinds

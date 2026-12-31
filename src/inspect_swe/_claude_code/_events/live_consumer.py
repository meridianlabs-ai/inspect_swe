"""Real-time consumer of Claude Code JSONL output.

Three responsibilities, all driven from the same `LiveConsumer` instance:

1. **`ModelEventSink`** — installed on the agent bridge so the bridge hands
   us every `ModelEvent` for routing instead of emitting it to the transcript
   itself. Each generate is attributed to an agent span by the same
   decision `classify` (3) made over the request in the bridge filter, before
   the user's filter could rewrite it; `on_start`, which inspect_ai calls once
   per generate and runs the generate under (so a live sentinel follows the
   same span as the log), returns that span, and `on_pending` forwards each
   event to the transcript. An inspect_ai without `on_start` never calls it,
   and we place each event in `on_pending` instead.

   **Attribution mechanism (substring match against pending sub-agents)**:

   Claude Code 2.1.x makes sub-agents opaque in JSONL — sub-agent model
   calls have no `parent_tool_use_id`, no separate `session_id`, and no
   `isSidechain` marker. So we cannot use JSONL alone to drive span
   open/close for sub-agents.

   When a bridge call's output contains Task/Agent tool_calls (i.e. the
   parent agent is spawning sub-agents), `on_complete` does two things,
   synchronously, *before* the bridge response is sent back to Claude
   Code:

     1. Open an agent `SpanBeginEvent` for each Task/Agent tool_use, with
        `parent_id` = the parent call's span_id and span_id =
        `agent-{tool_use_id}`.
     2. Register the sub-agent in `_pending_subagents` (mapping
        `tool_use_id → prompt`).

   When sub-agent's first bridge call arrives, `_attribute` scans the
   text of its opening user messages (everything before its first
   assistant turn) for any pending sub-agent prompt as a substring. A
   single hit identifies the sub-agent and we look up its already-open
   span. Zero hits → main-agent call (outer span). Multiple hits (rare;
   concurrent sub-agents with substring-overlapping prompts) → outer span
   as defensive default. The whole opening is scanned, not just the first
   user message: Claude Code 2.1.311 leads a sub-agent's conversation with
   `<system-reminder>` text and the Task prompt can arrive in a later part.

   Two structural signals keep other threads out of sub-agent spans
   whatever their text quotes: an unflagged main-thread slug (see `classify`),
   and Claude Code's billing header (`x-anthropic-billing-header`, sent as
   the first system block), which carries `cc_is_subagent=true` on nearly
   every sub-agent request. Once that flag has been seen on a request that
   isn't under a main-thread slug, a request whose header
   lacks it is not a sub-agent's (the main thread, or a side call such as
   the auto-mode permission classifier, whose input quotes the transcript).
   The header's `cc_version=<version>.<3 hex>` suffix is *not* used to tell
   threads apart: it is a hash of three characters of the thread's first
   prompt, so parallel sub-agents with similar prompts share it.

   Doing both open + register in `on_complete` (rather than from JSONL)
   eliminates a race: the sub-agent's bridge call arrives at the bridge
   server ~1–2 seconds before our stdout reader processes the parent's
   `assistant` JSONL line, so a JSONL-driven span open would miss every
   first call.

   This works for every sub-agent call (not just the first) because
   Claude Code re-sends the sub-agent's full conversation history on
   each request, with the original Task prompt always in its opening.
   `_pending_subagents` and the open span are cleared when the sub-agent's
   own work ends: on the matching `tool_result` for a foreground Task, or
   on the `task_notification` system event for one launched in the
   background (whose `tool_result` only says it was launched, and arrives
   before the sub-agent has made its first request).

2. **JSONL consumer** — `process_jsonl_line` reads each line printed by
   Claude Code's `--output-format stream-json` and emits agent
   `SpanEndEvent` (on `tool_result` for a foreground Task/Agent, on
   `task_notification` for a background one), and emits
   `CompactionEvent` for `compact_boundary` system events. Span
   *opening* is no longer driven from JSONL — see callback (1) above.

3. **`AgentContextClassifier`** — `classify()` is installed on the bridge
   filter (via `agentcontext.classify_filter`, see `claude_code.py`) so
   every bridged request is stamped with a real `AgentBridgeContext`
   ("root"/"subagent"/"utility"/"unknown") before generation. It reuses the
   same `_pending_subagents` map and `_match_pending_prompt` substring
   match that (1) uses for span attribution, plus two structural signals
   read from the requested model slug (`current_bridge_request().model`):
   the synthetic subagent slug and small-fast/haiku slug that
   `ClaudeCodeModels` (see `model.py`) resolves distinctly from the primary
   presented slug. See `classify`'s docstring for the full truth table.
"""

import re
from dataclasses import dataclass
from logging import getLogger
from typing import Any

from inspect_ai.agent import AgentBridgeContext, current_bridge_request
from inspect_ai.event import CompactionEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import Model, ModelOutput
from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
)
from inspect_ai.model._model import ModelEventSink
from inspect_ai.model._model_output import StopReason
from inspect_ai.tool import ToolInfo
from inspect_ai.util._span import current_span_id

from ..._util.model_event_sink import (
    Decision,
    in_filter_generation,
    mark_started,
    remember_decision,
    remembered_decision,
    started,
)
from ..model import ClaudeCodeModels
from .toolview import tool_view

logger = getLogger(__name__)


# Minimum prompt length to consider for substring matching. Short prompts
# could accidentally appear in unrelated content; this guards against false
# positives while still catching every plausible Task prompt (which are
# typically full sentences).
_MIN_PROMPT_LENGTH = 16

# Number of requests `classify` attributes to a sub-agent via the pending-
# prompt match while carrying something other than the subagent slug, before
# warning that subagent traffic may not be carrying that slug at all (see
# `_check_subagent_slug_drift`). One such request can be the documented race
# where Claude Code hasn't yet propagated `CLAUDE_CODE_SUBAGENT_MODEL` to a
# sub-agent's very first call; a second one is drift.
_SUBAGENT_SLUG_DRIFT_WARN_THRESHOLD = 2

# Claude Code's billing header, sent as a system text block on every request
# (the bridge keeps it as a system message). Sub-agent requests add
# `cc_is_subagent=true`; main-thread and side requests (e.g. the auto-mode
# permission classifier) don't.
_BILLING_HEADER = re.compile(r"^x-anthropic-billing-header:(.*)$", re.MULTILINE)
_SUBAGENT_FLAG = re.compile(r"(?:^|;)\s*cc_is_subagent=true\s*(?:;|$)")

# Text of the tool_result Claude Code returns when a Task/Agent call was
# launched in the background. Read only for lines without a structured
# `tool_use_result` status, which decides whenever it is present.
_ASYNC_LAUNCH_TEXT = "Async agent launched"


@dataclass
class _OpenAgent:
    """An agent span currently open (Task tool_use seen, no tool_result yet)."""

    span_id: str
    subagent_type: str | None = None
    """The Task call's `subagent_type` argument, when given."""


class LiveConsumer(ModelEventSink):
    """Sink + JSONL consumer.

    The bridge calls `on_start` once per generate (on an inspect_ai with it)
    and `on_pending` / `on_complete` for every `ModelEvent`.
    The runner loop calls `process_jsonl_line` for every JSONL line printed
    by Claude Code.
    """

    def __init__(self, models: ClaudeCodeModels) -> None:
        # resolved presented identities (presented/subagent/haiku slugs) used
        # by classify() to tell subagent/utility traffic apart from
        # main-thread traffic by requested slug alone. No circular-import
        # hazard: model.py depends only on inspect_ai.model, not on this
        # package's _events subpackage.
        self._models = models

        # tool_use_id → _OpenAgent for currently-open agent spans (Task/Agent
        # tool_use blocks we've SpanBegin'd, not yet SpanEnd'd).
        self._open_agents: dict[str, _OpenAgent] = {}

        # tool_use_id → Task prompt for sub-agents currently RUNNING. Populated
        # in `on_complete` when a parent's output contains Task/Agent tool_calls
        # (synchronously, before the response is sent back to Claude Code, so
        # the entry is ready before any sub-agent can make a bridge call).
        # Cleared when the sub-agent's work ends (`_end_subagent`): on the
        # matching tool_result, or on `task_notification` for a Task whose
        # tool_result only reported a background launch.
        self._pending_subagents: dict[str, str] = {}

        # tool_use_id → Task prompt for sub-agents that have ended. One can
        # still send requests afterwards (a background Task on a Claude Code
        # that reports no launch, or one continued later), so its requests
        # can match a later pending Task with the same prompt; these only
        # veto a sub-agent id, never attribute one.
        self._detached_prompts: dict[str, str] = {}

        # Whether a request outside the main-thread slugs has carried
        # `cc_is_subagent=true` in its billing header. Until then a header without the flag proves nothing (a
        # Claude Code version might not send the flag at all); after it, such
        # a request is not a sub-agent's. Kept across `reset()`: it describes
        # the Claude Code build, not one attempt.
        self._subagent_flag_seen = False

        # Track which event objects we've already _event()'d so on_complete
        # knows whether to emit _event_updated (yes if we emitted) vs swallow
        # (no if we didn't — shouldn't happen with current logic but defensive).
        self._emitted_events: set[int] = set()

        # Stop reason of the most recent completed ModelEvent. Used by the
        # runner loop to distinguish an Anthropic refusal (content_filter)
        # from a genuine scaffold crash when Claude Code exits non-zero.
        self._last_stop_reason: StopReason | None = None

        # Drift canary (see `classify`'s "structural" branch 1): the
        # synthetic subagent slug shape ("<presented>-subagent") was never
        # live-verified against a real CC build the way the catalog-name
        # slugs in probe P1 were. These track whether reality matches the
        # assumption, so a rejected/ignored slug surfaces as a warning
        # instead of silently degrading to prompt-match-only attribution.
        # Only requests the prompt match attributes to a sub-agent while they
        # carry some other slug are counted: those are the requests that
        # should have carried the subagent slug and didn't.
        self._subagent_slug_seen = False
        self._subagent_requests_missing_slug = 0
        self._subagent_slug_drift_warned = False

        # Drift canary for the billing-header flag (`_check_subagent_flag_drift`):
        # whether we already warned that a subagent-slug request lacked
        # `cc_is_subagent=true` after the flag had been seen. Kept across
        # `reset()` like the slug canary.
        self._subagent_flag_drift_warned = False

    @property
    def last_stop_reason(self) -> StopReason | None:
        """Stop reason of the last completed model event this attempt."""
        return self._last_stop_reason

    @property
    def outer_span_id(self) -> str | None:
        """Span for main-agent attribution, resolved at emission time.

        Must not be captured once at construction: with checkpointing
        active, the enclosing checkpoint span rotates at each fire and a
        frozen id would pin every event to the first checkpoint.
        """
        return current_span_id()

    def reset(self) -> None:
        """Close any open spans and clear per-attempt state.

        Called between Claude Code subprocess restarts (retry attempts) and
        in a `finally` after the retry loop. Emits `SpanEndEvent` for every
        still-open agent span (innermost first) so the transcript stays
        balanced even if Claude Code crashed before its tool_result blocks
        were written.

        Deliberately does NOT clear the subagent-slug drift canary fields
        (`_subagent_slug_seen`, `_subagent_slug_drift_warned`,
        `_subagent_requests_missing_slug`), `_subagent_flag_seen` or
        `_subagent_flag_drift_warned` -- they track this consumer
        instance's lifetime, not any single attempt, so a slug sighting (or a
        warning already issued, or a slug-less sub-agent request already
        counted) from before a retry still carries over to later attempts.
        Clearing `_pending_subagents` does mean nothing can prompt-match (and
        so nothing can count) until the next attempt spawns a sub-agent.
        """
        for tool_use_id in reversed(list(self._open_agents.keys())):
            agent = self._open_agents.pop(tool_use_id)
            transcript()._event(SpanEndEvent(id=agent.span_id))
        self._pending_subagents.clear()
        self._detached_prompts.clear()
        self._emitted_events.clear()
        self._last_stop_reason = None

    # ------------------------------------------------------------------
    # ModelEventSink callbacks (called from the bridge)
    # ------------------------------------------------------------------

    def on_start(self, input: list[ChatMessage]) -> str | None:
        mark_started(self)
        return self._start(input)

    def on_pending(self, event: ModelEvent) -> None:
        # an inspect_ai without on_start leaves the placement to us here
        if not started(self):
            event.span_id = self._start(event.input)
        self._emitted_events.add(id(event))
        transcript()._event(event)

    def on_complete(self, event: ModelEvent) -> None:
        # Record the terminal stop reason (guard against empty choices, where
        # ModelOutput.stop_reason raises). This fires for sub-agent calls too,
        # but the runner only consults it on a non-zero exit.
        if event.output and event.output.choices:
            self._last_stop_reason = event.output.stop_reason

        msg = event.output.message if event.output else None
        if msg is not None and msg.tool_calls:
            # Attach custom rendering for Claude Code's built-in tools.
            # inspect_ai's `tool_call_view` only handles tools registered as
            # ToolDefs; Claude Code's built-in tools (Write, Task, Agent,
            # ExitPlanMode, …) aren't, so we fill in our own views here
            # before `_event_updated` lets the viewer render the call.
            for tc in msg.tool_calls:
                if tc.view is None:
                    custom = tool_view(tc.function, tc.arguments or {})
                    if custom is not None:
                        tc.view = custom

            # If this call's response launched any Task/Agent sub-agents,
            # open their spans and register pending entries NOW —
            # synchronously, before the bridge response is sent back to
            # Claude Code. By the time any sub-agent makes its first bridge
            # call, both `_open_agents` and `_pending_subagents` are ready.
            # A user filter's own generation reaches Claude Code only if the
            # filter returns it, which `on_filter_output` tracks.
            if not in_filter_generation(self):
                self._register_tasks(msg, event.span_id or self.outer_span_id)

        if id(event) in self._emitted_events:
            self._emitted_events.discard(id(event))
            transcript()._event_updated(event)

    def on_filter_output(
        self, messages: list[ChatMessage], output: ModelOutput
    ) -> None:
        """Track Task delegations in an output the user's filter returned itself.

        Such an output never produces a `ModelEvent`, so `on_complete` never
        sees it; without this, a Task it launches is invisible and its
        requests could take the id of a later Task with the same prompt.
        Called by `classify_filter` before the output reaches Claude Code.
        """
        msg = output.message if output.choices else None
        if msg is not None and msg.tool_calls:
            # the filter may have edited `messages` in place: prefer the
            # decision `classify` made before it ran
            decided = remembered_decision(self)
            self._register_tasks(
                msg,
                decided.span_id if decided is not None else self._attribute(messages),
            )

    def _register_tasks(
        self, msg: ChatMessageAssistant, parent_span_id: str | None
    ) -> None:
        """Open a span and a pending entry for each Task/Agent tool call."""
        for tc in msg.tool_calls or []:
            if tc.function not in ("Task", "Agent"):
                continue
            args = tc.arguments or {}
            prompt = args.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                continue
            if tc.id in self._open_agents:
                # idempotent — defensive against retries
                continue
            agent_span_id = f"agent-{tc.id}"
            subagent_type = args.get("subagent_type")
            self._open_agents[tc.id] = _OpenAgent(
                span_id=agent_span_id,
                subagent_type=str(subagent_type) if subagent_type else None,
            )
            self._pending_subagents[tc.id] = prompt
            span_name = args.get("subagent_type") or args.get("name") or "agent"
            description = args.get("description") or ""
            transcript()._event(
                SpanBeginEvent(
                    id=agent_span_id,
                    parent_id=parent_span_id,
                    type="agent",
                    name=str(span_name),
                    metadata={"description": description} if description else None,
                )
            )

    # ------------------------------------------------------------------
    # JSONL consumer
    # ------------------------------------------------------------------

    def process_jsonl_line(self, raw: dict[str, Any]) -> None:
        """Process one raw JSONL event from Claude Code.

        Called from the runner loop as each JSONL line arrives.

        Note: sub-agent span *opening* is no longer driven from JSONL —
        it happens in `on_complete` (synchronous with the parent's bridge
        call, ahead of the race with stdout-buffered JSONL arrival). We
        only consume `user` (tool_result → span close for a foreground
        Task) and `system` (`task_notification` → span close for a
        background Task; compaction) events here.
        """
        event_type = raw.get("type")
        if event_type == "user":
            self._handle_user(raw)
        elif event_type == "system":
            self._handle_system(raw)

    # ------------------------------------------------------------------
    # Attribution
    # ------------------------------------------------------------------

    def _start(self, input_messages: list[ChatMessage]) -> str | None:
        """The span a generate runs under: the one `classify` chose, if it ran.

        `classify` ran over the request as it reached the bridge; a filter may
        since have rewritten the messages the generate sees, so they are only
        attributed afresh when no filter-time decision exists for this request.
        """
        decided = remembered_decision(self)
        return (
            decided.span_id if decided is not None else self._attribute(input_messages)
        )

    def _attribute(self, input_messages: list[ChatMessage]) -> str | None:
        """Resolve the span_id for an incoming bridge call.

        An unflagged request under a main-thread slug is the root's regardless
        of prompt content (same reasoning as `classify` step 3), so it lands
        on the outer span, as does one whose billing header says it is not a
        sub-agent's (`_header_rules_out_subagent`; never under the subagent
        slug, which wins over the header as `classify` step 1 does).
        Otherwise the request's owner (`_owner`, shared with `classify`'s
        identity) picks the sub-agent's span, falling back to the outer span
        whenever there's no unambiguous owner.
        """
        request = current_bridge_request()
        slug = request.model if request is not None else None
        if self._is_root_slug(slug):
            if not self.read_subagent_flag(input_messages):
                return self.outer_span_id
        elif self._header_rules_out_subagent(input_messages, slug):
            return self.outer_span_id
        tool_use_id = self._owner(input_messages)
        if tool_use_id is not None:
            agent = self._open_agents.get(tool_use_id)
            if agent is not None:
                return agent.span_id
        return self.outer_span_id

    def _match_pending_prompt(self, input_messages: list[ChatMessage]) -> str | None:
        """Resolve the pending sub-agent whose prompt matches this call, if any.

        Substring-matches the text of the request's opening user messages
        (`_opening_user_text`) against currently-pending sub-agent prompts
        (see class docstring for why substring matching, rather than JSONL,
        drives sub-agent attribution). Returns the matched sub-agent's
        tool_use_id, or `None` when there are no pending sub-agents, no
        opening user text, or the match is ambiguous (zero or multiple hits)
        — callers treat all of those the same way (fall back to the outer
        span / a non-subagent verdict).
        """
        if not self._pending_subagents:
            return None

        user_text = self._opening_user_text(input_messages)
        if not user_text:
            return None

        matches = [
            tool_use_id
            for tool_use_id, prompt in self._pending_subagents.items()
            if len(prompt) >= _MIN_PROMPT_LENGTH and prompt in user_text
        ]
        return matches[0] if len(matches) == 1 else None

    def _owner(self, input_messages: list[ChatMessage]) -> str | None:
        """The running Task this request belongs to, when it can be told.

        The unique pending-prompt match, unless the request also carries the
        prompt of a Task that has ended (its tool_result, or for a background
        launch its `task_notification`, arrived): a sub-agent resumed or
        continued after that sends the same text, so the request could be
        either. Both span placement and the
        filter-time identity use this, so neither credits the pending Task
        with a request that may be the detached one's.
        """
        tool_use_id = self._match_pending_prompt(input_messages)
        if tool_use_id is None:
            return None
        user_text = self._opening_user_text(input_messages) or ""
        if any(
            len(prompt) >= _MIN_PROMPT_LENGTH and prompt in user_text
            for prompt in self._detached_prompts.values()
        ):
            return None
        # A fork can inherit one Task's opening and carry another's prompt later.
        if len(self._pending_subagents) > 1 and self.read_subagent_flag(input_messages):
            return self._match_pending_prompt(
                [m for m in input_messages if isinstance(m, ChatMessageUser)]
            )
        return tool_use_id

    # ------------------------------------------------------------------
    # filter-time classification (AgentContextClassifier)
    # ------------------------------------------------------------------

    def classify(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> AgentBridgeContext:
        """Filter-time agent classification, run before generation.

        Two structural signals come from the requested model slug (probe P1
        of the agent-bridge-context plan, live-verified against CC 2.1.220):
        a subagent using its configured role carries `CLAUDE_CODE_SUBAGENT_MODEL`'s
        value as its raw requested slug; main-thread requests carry
        `ANTHROPIC_MODEL`'s value (`presented`), or `ANTHROPIC_DEFAULT_OPUS_MODEL`
        / `ANTHROPIC_DEFAULT_SONNET_MODEL`'s value (`opus`/`sonnet`) when
        Claude Code's own tier swap is in effect -- those are configured tiers
        of the main thread, not delegation. Small-fast/utility traffic
        was never observed headless, but the wiring says it would carry
        `ANTHROPIC_SMALL_FAST_MODEL`'s value (`haiku`) — that signal only
        fires when the caller configured a distinct `haiku_model` (otherwise
        `haiku` inherits `presented`, indistinguishable from main-thread
        traffic, so the check requires `haiku != presented`). A third,
        inferred signal — the same pending-subagent prompt substring match
        `_attribute` uses for span attribution — covers requests that bypass
        the slug signal (e.g. a race where Claude Code hasn't yet propagated
        the subagent env var, or any other slug drift).

        Truth table (checked in this order):

        1. opening billing header carries `cc_is_subagent=true` or slug == subagent
           slug → "subagent". Since Claude Code 2.1.251, agents such as
           Explore and Plan can request the main model.
        2. slug == small-fast slug, and that slug is not also a main-thread
           slug → "utility" (structural)
        3. slug in {presented, opus, sonnet} → "root" (even with sub-agents open).
           Checked BEFORE the prompt match below: the root thread's first
           user message is its task prompt, and a Task prompt is often a
           verbatim excerpt of it, so a content match alone would stamp the
           root thread "subagent" for the whole delegation window -- the
           harmful direction for an `is_root_agent()` gate.
        4. pending-subagent prompt match → "subagent" (inferred; only
           reached for an unrecognized or missing slug, i.e. it covers
           slug-bypass drift rather than overriding a structural answer),
           unless the billing header rules a sub-agent out
           (`_header_rules_out_subagent`: the flag has been seen on other
           requests but this one lacks it -- e.g. the auto-mode permission
           classifier, whose input quotes the transcript and so the prompt).
           Here a flagged header that isn't the opening block counts too.
        5. otherwise (unrecognized slug, or no request info available) →
           "root" if no sub-agents are currently pending, else "unknown"
           (honest admission: an unmatched call could be main-thread or an
           unattributed sub-agent call; we can't tell)

        A "subagent" answer carries the sub-agent's identity when the prompt
        match picks exactly one pending Task: `subagent_id` is that Task's
        tool_use id and `subagent_type` its `subagent_type` argument. With
        no unique match (parallel Tasks whose prompts can't be told apart,
        or a request whose opening user messages don't carry the Task prompt)
        both are None -- the slug says "a sub-agent", not which one. Nor
        does a request that may be a detached Task's (`_owner`); it is placed
        on the outer span rather than in the pending Task's.

        The span `_attribute` gives the request is recorded for `on_start`,
        so the generate is placed by this same decision even when the user's
        filter returns a rewritten `GenerateInput`.
        """
        request = current_bridge_request()
        slug = request.model if request is not None else None

        flagged = self.read_subagent_flag(messages)
        if flagged or slug == self._models.subagent:
            context = self._subagent_context(messages)
        elif slug == self._models.haiku and not self._is_root_slug(slug):
            context = AgentBridgeContext("utility")
        elif self._is_root_slug(slug):
            context = AgentBridgeContext("root")
        elif self._billing_subagent_flag(messages):
            context = self._subagent_context(messages)
        elif (
            not self._header_rules_out_subagent(messages, slug)
            and self._match_pending_prompt(messages) is not None
        ):
            context = self._subagent_context(messages)
        else:
            context = AgentBridgeContext(
                "root" if not self._pending_subagents else "unknown"
            )

        if not flagged or slug == self._models.subagent:
            self._check_subagent_slug_drift(slug, context)
        self._check_subagent_flag_drift(slug, messages)
        # the generate this request leads to is placed by the same decision,
        # even if the user's filter rewrites its messages (see `_start`)
        remember_decision(self, Decision(self._attribute(messages)))
        return context

    def _subagent_context(self, messages: list[ChatMessage]) -> AgentBridgeContext:
        """The "subagent" context, identified by the request's owner (`_owner`).

        No identity without a unique owner: parallel Tasks whose prompts can't
        be told apart, or a request that may be a detached Task's.
        """
        tool_use_id = self._owner(messages)
        if tool_use_id is None:
            return AgentBridgeContext("subagent")
        agent = self._open_agents.get(tool_use_id)
        return AgentBridgeContext(
            "subagent",
            subagent_id=tool_use_id,
            subagent_type=agent.subagent_type if agent is not None else None,
        )

    def _is_root_slug(self, slug: str | None) -> bool:
        """Whether `slug` is one Claude Code uses for main-thread traffic.

        `presented` plus the opus/sonnet tiers (env.py exports them as
        ANTHROPIC_DEFAULT_OPUS_MODEL / ANTHROPIC_DEFAULT_SONNET_MODEL).
        """
        return slug is not None and slug in (
            self._models.presented,
            self._models.opus,
            self._models.sonnet,
        )

    def _check_subagent_slug_drift(
        self, slug: str | None, context: AgentBridgeContext
    ) -> None:
        """Warn (once, per consumer instance) if reality contradicts probe P1.

        The synthetic subagent slug (`models.subagent`, a non-catalog shape
        like "claude-sonnet-4-5-subagent" — see `model.py`) was never
        live-verified the way P1's real catalog-name slugs were: if some CC
        version rejects or ignores a non-catalog `CLAUDE_CODE_SUBAGENT_MODEL`
        value, subagent requests would silently stop carrying it, and
        `classify`/`_attribute` would quietly fall back to prompt-match-only
        attribution. That's a real degradation worth surfacing, not a bug to
        crash on.

        Fed from `classify` with the slug it resolved and the verdict it
        reached. Any sighting of the subagent slug records that reality
        matches P1 and suppresses the canary for good. Otherwise the only
        event counted is the direct evidence of drift: a request `classify`
        attributed to a sub-agent by the pending-prompt match alone
        (step 4). Flagged sub-agents can choose their own model. Main-thread,
        small-fast and unmatched unknown-slug requests are not evidence
        either way, so a Task run in
        the background while the main thread keeps working, or a refused
        request re-run through the filter once per retry attempt, cannot
        trip it. A Task that dies inside Claude Code before any sub-agent
        request reaches the bridge is cleared from `_pending_subagents` when
        its tool_result (or `task_notification`) arrives, so nothing can
        match its prompt afterwards.

        `_SUBAGENT_SLUG_DRIFT_WARN_THRESHOLD` tolerates the documented race
        where the subagent env var hasn't propagated to a sub-agent's very
        first call; the next such request warns.
        """
        if slug == self._models.subagent:
            self._subagent_slug_seen = True
            return
        if (
            context.kind != "subagent"
            or self._subagent_slug_seen
            or self._subagent_slug_drift_warned
        ):
            return

        self._subagent_requests_missing_slug += 1
        if self._subagent_requests_missing_slug >= _SUBAGENT_SLUG_DRIFT_WARN_THRESHOLD:
            self._subagent_slug_drift_warned = True
            logger.warning(
                f"{self._subagent_requests_missing_slug} claude code subagent "
                "requests were attributed by prompt match without carrying the "
                f"expected subagent model slug {self._models.subagent!r} — "
                "subagent attribution is running on prompt-match fallback; CC "
                "version drift or slug rejection likely"
            )

    def _billing_subagent_flag(self, input_messages: list[ChatMessage]) -> bool | None:
        """Whether the request's billing header marks it a sub-agent's.

        `None` when the request carries no billing header (older Claude Code,
        or a filter removed it). Seeing the flag records that this Claude
        Code sends it (`_subagent_flag_seen`).
        """
        for msg in input_messages:
            if not isinstance(msg, ChatMessageSystem):
                continue
            header = _BILLING_HEADER.search(msg.text)
            if header is None:
                continue
            flagged = _SUBAGENT_FLAG.search(header.group(1)) is not None
            if flagged:
                self._subagent_flag_seen = True
            return flagged
        return None

    @staticmethod
    def read_subagent_flag(input_messages: list[ChatMessage]) -> bool:
        """Check the opening billing header without changing later prompt matching."""
        if not input_messages or not isinstance(input_messages[0], ChatMessageSystem):
            return False
        header = _BILLING_HEADER.match(input_messages[0].text)
        return bool(header and _SUBAGENT_FLAG.search(header.group(1)))

    def _header_rules_out_subagent(
        self, input_messages: list[ChatMessage], slug: str | None
    ) -> bool:
        """Whether the billing header says this request is not a sub-agent's.

        True only when the header is present without `cc_is_subagent=true`
        and an earlier request outside the main-thread slugs carried that
        flag: before any sighting, a
        missing flag may just mean this Claude Code doesn't send it. Never
        under the subagent slug: that slug alone suffices, so the
        filter-time label and the span agree. The header is read first
        whatever the slug, so a flagged subagent-slug request still records
        that this Claude Code sends the flag.
        """
        flag = self._billing_subagent_flag(input_messages)
        return (
            flag is False and self._subagent_flag_seen and slug != self._models.subagent
        )

    def _check_subagent_flag_drift(
        self, slug: str | None, messages: list[ChatMessage]
    ) -> None:
        """Warn (once, per consumer instance) if the header flag goes missing.

        After `cc_is_subagent=true` has been seen, a header without it rules
        a request out of sub-agent spans (`_header_rules_out_subagent`). A
        request under the subagent slug whose header lacks the flag is the
        direct evidence that this no longer holds: it is still placed by its
        slug, but a sub-agent request with an unrecognized slug and no flag
        would now be kept out of its span silently. The mirror image of
        `_check_subagent_slug_drift`.
        """
        if (
            slug != self._models.subagent
            or self._subagent_flag_drift_warned
            or not self._subagent_flag_seen
            or self._billing_subagent_flag(messages) is not False
        ):
            return
        self._subagent_flag_drift_warned = True
        logger.warning(
            "a claude code request carrying the subagent model slug "
            f"{self._models.subagent!r} has a billing header without "
            "cc_is_subagent=true, which earlier subagent requests carried -- "
            "requests without the flag are kept out of subagent spans; CC "
            "version drift likely"
        )

    @staticmethod
    def _opening_user_text(input_messages: list[ChatMessage]) -> str | None:
        """Text of the user messages before the first assistant turn.

        A sub-agent's opening carries its Task prompt, but not necessarily
        as the first user message's only text: Claude Code 2.1.311 sends
        `<system-reminder>` text first, sometimes as a message of its own.
        System messages (hoisted header and prompt blocks) are skipped.
        """
        texts: list[str] = []
        for msg in input_messages:
            if isinstance(msg, ChatMessageAssistant):
                break
            if isinstance(msg, ChatMessageUser):
                texts.append(msg.text)
        return "\n".join(texts) if texts else None

    # ------------------------------------------------------------------
    # JSONL event handlers
    # ------------------------------------------------------------------

    def _handle_user(self, raw: dict[str, Any]) -> None:
        """End the sub-agents whose Task/Agent tool_result reports them done.

        A tool_result that only reports a background launch leaves the
        sub-agent running (`_handle_system` ends it on `task_notification`).
        """
        message = raw.get("message", {})
        content = message.get("content", [])
        if not isinstance(content, list):
            return

        tool_results = [
            block
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "tool_result"
            and block.get("tool_use_id")
        ]
        for block in tool_results:
            tool_use_id = block["tool_use_id"]
            if (
                tool_use_id not in self._open_agents
                and tool_use_id not in self._pending_subagents
            ):
                continue  # not a Task/Agent tool_result
            if self._launched_in_background(raw, block, len(tool_results)):
                continue
            self._end_subagent(tool_use_id)

    @staticmethod
    def _launched_in_background(
        raw: dict[str, Any], block: dict[str, Any], tool_result_count: int
    ) -> bool:
        """Whether a Task/Agent tool_result only reports a background launch.

        Claude Code 2.1.311 describes the result in the line's structured
        `tool_use_result`: `status: "async_launched"` and `isAsync: true` for a
        background launch, `status: "completed"` for a foreground sub-agent
        that finished. It describes the line's only tool_result, so it is read
        only then, and when it carries a status it decides: a finished
        sub-agent's answer may itself start with the launch text.

        The result text is the fallback, for lines with no structured status:
        a line with several tool_results, or a Claude Code build that doesn't
        send the structured result.
        """
        structured = raw.get("tool_use_result", raw.get("toolUseResult"))
        if tool_result_count == 1 and isinstance(structured, dict):
            status = structured.get("status")
            is_async = structured.get("isAsync")
            if isinstance(status, str) or isinstance(is_async, bool):
                return status == "async_launched" or is_async is True
        result = block.get("content")
        if isinstance(result, list):
            result = "\n".join(
                str(part.get("text", ""))
                for part in result
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return isinstance(result, str) and result.lstrip().startswith(
            _ASYNC_LAUNCH_TEXT
        )

    def _end_subagent(self, tool_use_id: str) -> None:
        """Close a sub-agent's span and retire its pending entry (idempotent)."""
        prompt = self._pending_subagents.pop(tool_use_id, None)
        if prompt is not None:
            self._detached_prompts[tool_use_id] = prompt
        agent = self._open_agents.pop(tool_use_id, None)
        if agent is not None:
            transcript()._event(SpanEndEvent(id=agent.span_id))

    def _handle_system(self, raw: dict[str, Any]) -> None:
        """Handle system events: background sub-agent ends and compaction.

        `task_notification` reports that a Task/Agent sub-agent finished
        (completed, failed or stopped); for one launched in the background
        it is the first sign its work is over. `task_started` is ignored:
        registration happens in `on_complete` (synchronous with the parent's
        bridge call, ahead of any race).
        """
        subtype = raw.get("subtype")
        if subtype == "compact_boundary":
            self._handle_compact_boundary(raw)
        elif subtype == "task_notification":
            tool_use_id = raw.get("tool_use_id")
            if isinstance(tool_use_id, str) and tool_use_id:
                self._end_subagent(tool_use_id)

    def _handle_compact_boundary(self, raw: dict[str, Any]) -> None:
        parent_tool_use_id = raw.get("parent_tool_use_id")
        if parent_tool_use_id:
            parent_agent = self._open_agents.get(parent_tool_use_id)
            span_id = parent_agent.span_id if parent_agent else self.outer_span_id
        else:
            span_id = self.outer_span_id

        # stream-json uses snake_case; camelCase session-file keys are a fallback
        compact_meta = raw.get("compact_metadata") or raw.get("compactMetadata") or {}
        transcript()._event(
            CompactionEvent(
                source="claude_code",
                tokens_before=compact_meta.get(
                    "pre_tokens", compact_meta.get("preTokens")
                ),
                span_id=span_id,
                metadata={
                    "trigger": compact_meta.get("trigger", "auto"),
                    "content": raw.get("content") or "Conversation compacted",
                },
            )
        )

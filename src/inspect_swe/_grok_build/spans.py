"""Keep Grok Build's title call out of the agent's transcript span.

The timeline takes the system prompt of a span's first tool-calling model call as
the prompt of that span's main thread, and shows calls with another prompt and no
tool calls as utility calls. The title call answers with a tool call and is made at
the same time as the agent's first one. In the agent's span it could come first,
and the agent's final answer would then be shown as a utility call.
"""

from uuid import uuid4

from inspect_ai.agent import current_bridge_request
from inspect_ai.event import SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessage
from inspect_ai.util._span import current_span_id

from .._util.model_event_sink import (
    Decision,
    mark_started,
    remember_decision,
    remembered_decision,
    started,
)

TITLE_SPAN_NAME = "session title"


class TitleSpans:
    """`ModelEventSink` that records each title call in a span of its own."""

    def __init__(self) -> None:
        # each open span, with the bridge request it was opened for
        self._open: dict[str, object] = {}

    async def __aenter__(self) -> "TitleSpans":
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.reset()

    def reset(self) -> None:
        """Close the spans of calls that never completed.

        Called when a run of the CLI ends, so that none stays open into the
        scoring and the next attempt.
        """
        for span_id in reversed(list(self._open)):
            self._close(span_id)

    def mark_title(self) -> None:
        """Called by the bridge filter when the current request is a title call."""
        # only title calls have a decision; the span is opened by the generate
        remember_decision(self, Decision(span_id=None))

    def on_start(self, input: list[ChatMessage]) -> str | None:
        mark_started(self)
        return self._start()

    def on_pending(self, event: ModelEvent) -> None:
        # an inspect_ai without on_start leaves the placement to us here, once per
        # attempt of the generate
        if not started(self):
            event.span_id = self._start() or event.span_id
        transcript()._event(event)

    def on_complete(self, event: ModelEvent) -> None:
        transcript()._event_updated(event)
        # a failed attempt may be retried in the same span
        if event.span_id in self._open and event.error is None:
            self._close(event.span_id)

    def _start(self) -> str | None:
        if remembered_decision(self) is None:
            return None
        request = current_bridge_request()
        for open_id, opened_for in self._open.items():
            if opened_for is request:
                return open_id
        span_id = uuid4().hex
        self._open[span_id] = request
        transcript()._event(
            SpanBeginEvent(
                id=span_id,
                parent_id=current_span_id(),
                # The timeline folds any other type into the agent's own span. It
                # marks this one as utility, not as a sub-agent.
                type="agent",
                name=TITLE_SPAN_NAME,
            )
        )
        return span_id

    def _close(self, span_id: str) -> None:
        del self._open[span_id]
        transcript()._event(SpanEndEvent(id=span_id))

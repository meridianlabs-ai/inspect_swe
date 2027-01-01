"""Attribute Grok Build's model calls, and keep its internal ones off the main thread."""

from collections.abc import Callable
from typing import Any

from inspect_ai.agent import AgentBridgeContext
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    GenerateFilter,
    GenerateInput,
    Model,
    ModelOutput,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from .._util.agentcontext import ModelFilter, classify_filter
from .spans import TitleSpans

# Captured from Grok Build 2.0.31. Both internal calls are a standalone
# system/user pair. tests/test_grok_build_cli.py checks the latest release for drift.
TITLE_SYSTEM_PREFIX = "You are tasked with generating the session title."
TITLE_TOOL = "session_title"
COMPACTION_SYSTEM_PREFIX = (
    "You are an intelligent assistant, tasked with summarizing the following "
    "conversation."
)

_HIDDEN_CONTENT = "inspect_swe_grok_build_content"


def grok_classifier(
    model: Model | None, messages: list[ChatMessage], tools: list[ToolInfo]
) -> AgentBridgeContext:
    """Classify the title and compaction calls as utility, the agent loop as root.

    Matches the whole request shape rather than text in the conversation, so
    a task that quotes either prompt stays root. The agent loop always offers
    tools, and with delegation disabled nothing else does except the title call. A
    request with neither tools nor a known shape is reported as unknown.

    When an approval policy rejects the title call's `session_title`, the bridge
    asks again with the rejected call and its result appended, so those may follow.
    """
    if (
        len(messages) >= 2
        and isinstance(messages[0], ChatMessageSystem)
        and isinstance(messages[1], ChatMessageUser)
    ):
        system = messages[0].text
        if (
            [tool.name for tool in tools] == [TITLE_TOOL]
            and system.startswith(TITLE_SYSTEM_PREFIX)
            and all(
                isinstance(message, (ChatMessageAssistant, ChatMessageTool))
                for message in messages[2:]
            )
        ):
            return AgentBridgeContext("utility")
        if (
            not tools
            and system.startswith(COMPACTION_SYSTEM_PREFIX)
            and len(messages) == 2
        ):
            return AgentBridgeContext("utility")
    return AgentBridgeContext("root" if tools else "unknown")


def grok_filter(
    user_filter: GenerateFilter | None,
    on_main_request: Callable[[], None] = lambda: None,
    title_spans: TitleSpans | None = None,
) -> ModelFilter:
    """Bridge filter: classification, plus main-thread tracking.

    The bridge picks the conversation that becomes `state.messages` by looking for
    the task prompt at the start of each request. Grok Build's own requests start
    with a context message instead, while its title and compaction calls quote the
    prompt in their first user message, so either could be taken for the agent's
    answer. For those calls the message list the bridge tracks gets a placeholder,
    and the model (and the recorded `ModelEvent`) gets the real text.

    `on_main_request` is called before each request of the agent loop, and
    `title_spans` is told of each title call.
    """
    classified = classify_filter(user_filter, grok_classifier, sink=title_spans)

    async def filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        # a refusal or rejection retry runs the filter again on the list edited below
        request = [_unhide(message) for message in messages]
        kind = grok_classifier(model, request, tools).kind
        if kind != "utility":
            # this list goes to the model, so it must never hold a placeholder
            messages[:] = request
            if kind == "root":
                on_main_request()
            return await classified(model, messages, tools, tool_choice, config)

        # of the internal calls, only the title call has tools
        if title_spans is not None and tools:
            title_spans.mark_title()
        messages[:] = [
            _hide(message) if isinstance(message, ChatMessageUser) else message
            for message in request
        ]
        result = await classified(model, request, tools, tool_choice, config)
        if result is not None:
            return result
        return GenerateInput(
            input=request, tools=tools, tool_choice=tool_choice, config=config
        )

    return filter


def is_internal_conversation(messages: list[ChatMessage]) -> bool:
    """Whether the bridge is tracking one of the CLI's internal calls.

    It adopts the first response it sees, so this holds until the agent's own.
    """
    return any(_HIDDEN_CONTENT in (message.metadata or {}) for message in messages)


def _hide(message: ChatMessageUser) -> ChatMessageUser:
    return ChatMessageUser(
        content="[Grok Build internal request]",
        # as JSON, so that it survives a message list that is saved and loaded
        metadata={_HIDDEN_CONTENT: message.model_dump(mode="json")},
    )


def _unhide(message: ChatMessage) -> ChatMessage:
    hidden: Any = (message.metadata or {}).get(_HIDDEN_CONTENT)
    return message if hidden is None else ChatMessageUser.model_validate(hidden)

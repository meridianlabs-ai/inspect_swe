"""The token-sum helper shared by the session-log converters."""

from inspect_ai.event import Event, ModelEvent
from inspect_ai.model._generate_config import GenerateConfig
from inspect_ai.model._model_output import ModelOutput, ModelUsage


def _model_event(total_tokens: int) -> ModelEvent:
    return ModelEvent(
        model="m",
        input=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=ModelOutput(model="m", usage=ModelUsage(total_tokens=total_tokens)),
    )


def test_token_sum_is_importable_under_both_names() -> None:
    # Released inspect_scout imports the helper from the Claude Code
    # extraction module as sum_scout_tokens.
    from inspect_swe._claude_code._events.extraction import sum_scout_tokens
    from inspect_swe._codex_cli._events import sum_model_tokens

    events: list[Event] = [_model_event(10), _model_event(5)]
    assert sum_scout_tokens(events) == 15
    assert sum_model_tokens(events) == 15

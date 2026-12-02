r"""Assistant text mini-swe-agent sends back through the bridge comes back intact.

On the Responses API path the bridge hands mini-swe-agent each assistant
message as Chat Completions text, with the message's internal state appended
as a content-internal marker. mini-swe-agent replays that text on the next
call, and the bridge parses the marker back out. inspect_ai before 0.3.293
left a trailing `\n<>` on the text. UKGovernmentBEIS/inspect_ai#5553 fixed
it, which is why the inspect-ai floor is 0.3.293.
"""

from inspect_ai.model import (
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    messages_from_openai,
    messages_to_openai,
)


async def test_replayed_assistant_text_has_no_marker_residue() -> None:
    message = ChatMessageAssistant(
        content=[
            ContentReasoning(reasoning="thinking", signature="rs_1", redacted=True),
            ContentText(text="I'll list the files.", internal={"id": "msg_1"}),
        ],
        model="gpt-6-luna",
    )

    replayed = await messages_from_openai(
        await messages_to_openai([message]), model="gpt-6-luna"
    )

    assert replayed[0].text == "I'll list the files."

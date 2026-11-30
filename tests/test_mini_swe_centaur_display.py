"""What centaur mode's `mini` prints for bridge-encoded assistant messages.

On the Responses API path the bridge hands mini-swe-agent assistant content
that carries the model's reasoning as a `<think>` block (with an encrypted
blob when redacted) and Inspect's content-internal marker. Both must reach
the trajectory unchanged, since the bridge decodes them on the next call,
but the human in centaur mode should only see readable text.
"""

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from inspect_swe._mini_swe_agent.mini_swe_agent import _centaur_bashrc
from inspect_swe._mini_swe_agent.resumable_agent import CentaurAgent, readable_content
from inspect_swe._mini_swe_agent.setup import RESUMABLE_AGENT_PATH
from minisweagent.agents import interactive

RESUMABLE_AGENT_DIR = RESUMABLE_AGENT_PATH.rsplit("/", 1)[0]

# Shortened from a live gpt-6-luna centaur run through the bridge.
BLOB = "gAAAAABrDNWKJzQ3cavMTFwQ5cB8MijnUoowX9fq-r61zxkCdtlZDbS8vQRNFTbSGD8Bc"
MARKER_B64 = "eyJtZXNzYWdlX2lkIjogIm1zZ18wY2RlIn0="
CONTENT = (
    '<think signature="rs_0cde1839dbd5" redacted="true">\n'
    "<summary>**Considering command execution**\n\n"
    "I'll calculate using the shell.</summary>\n"
    f"{BLOB}\n"
    "</think>\n"
    "I'll compute the multiplication in the shell, then submit the result.\n"
    f"<<content-internal>{MARKER_B64}</content-internal>>\n"
)


def test_readable_content_keeps_summary_and_text_only() -> None:
    shown = readable_content(CONTENT)
    assert BLOB not in shown
    assert "signature" not in shown
    assert "content-internal" not in shown
    assert "I'll calculate using the shell." in shown
    assert shown.endswith(
        "I'll compute the multiplication in the shell, then submit the result."
    )


def test_readable_content_single_wrapped_marker() -> None:
    # inspect_ai main also writes the marker with one pair of angle brackets.
    text = f"Done.\n<content-internal>{MARKER_B64}</content-internal>\n"
    assert readable_content(text) == "Done."


def test_readable_content_shows_unredacted_reasoning() -> None:
    text = "<think>\nThe product is 391.\n</think>\nIt is 391."
    assert readable_content(text) == "The product is 391.\nIt is 391."


def test_readable_content_redacted_without_summary_shows_nothing_of_it() -> None:
    text = f'<think redacted="true">\n{BLOB}\n</think>\nIt is 391.'
    assert readable_content(text) == "It is 391."


def test_readable_content_leaves_plain_text_alone() -> None:
    text = "  <returncode>0</returncode>\n391\n"
    assert readable_content(text) == text


class _Stub:
    pass


def test_centaur_agent_prints_readable_but_stores_original() -> None:
    agent = CentaurAgent(  # type: ignore[no-untyped-call]
        _Stub(),
        _Stub(),
        system_template="",
        instance_template="",
    )
    message: dict[str, Any] = {"role": "assistant", "content": CONTENT}

    with interactive.console.capture() as capture:
        agent.add_messages(message)
    printed = capture.get()

    assert BLOB not in printed
    assert "content-internal" not in printed
    assert "then submit the result." in printed
    # The trajectory keeps everything the bridge needs to round-trip.
    assert agent.messages == [{"role": "assistant", "content": CONTENT}]


def test_readable_content_quoted_think_in_summary_keeps_blob_hidden() -> None:
    # Summary text is not escaped, so it can quote a whole <think> block.
    text = (
        '<think signature="rs_1" redacted="true">\n'
        "<summary>Models wrap reasoning in <think>…</think> tags.</summary>\n"
        f"{BLOB}\n"
        "</think>\n"
        "Done."
    )
    shown = readable_content(text)
    assert BLOB not in shown
    assert shown.startswith("Models wrap reasoning in")
    assert shown.endswith("Done.")


def test_centaur_agent_prints_commands_exactly() -> None:
    # The human approves the command as printed, so it must match what runs.
    command = "cat <<'X' > f\n<think>a</think>\n\n\n\nb\nX"
    agent = CentaurAgent(  # type: ignore[no-untyped-call]
        _Stub(),
        _Stub(),
        system_template="",
        instance_template="",
    )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": CONTENT,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({"command": command}),
                },
            }
        ],
    }

    with interactive.console.capture() as capture:
        agent.add_messages(message)

    assert command in capture.get()
    assert BLOB not in capture.get()


def test_centaur_agent_prints_tool_output_exactly() -> None:
    output = "<think>literal file contents</think>\n\n\n\nend"
    agent = CentaurAgent(  # type: ignore[no-untyped-call]
        _Stub(),
        _Stub(),
        system_template="",
        instance_template="",
    )
    with interactive.console.capture() as capture:
        agent.add_messages({"role": "user", "content": output})
    assert output in capture.get()


def test_centaur_alias_keeps_existing_pythonpath(tmp_path: Path) -> None:
    bashrc = _centaur_bashrc(
        mini_cmd=[
            "python3",
            "-c",
            "import os; print(os.environ['PYTHONPATH'])",
        ],
        agent_env={"PYTHONPATH": "/caller/lib"},
    )
    script = tmp_path / "run.sh"
    script.write_text(f"shopt -s expand_aliases\n{bashrc}\nmini\n")
    result = subprocess.run(
        ["bash", "--norc", str(script)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == f"{RESUMABLE_AGENT_DIR}:/caller/lib"


def test_readable_content_unbalanced_tags_in_summary_keep_blob_hidden() -> None:
    # A summary can mention just one tag; the encrypted blob must stay hidden.
    for quoted in ("<think>", "</think>"):
        text = (
            '<think signature="rs_1" redacted="true">\n'
            f"<summary>The model emits {quoted} here.</summary>\n"
            f"{BLOB}\n"
            "</think>\n"
            "Done."
        )
        shown = readable_content(text)
        assert BLOB not in shown, quoted
        assert shown == f"The model emits {quoted} here.\nDone.", quoted


def test_readable_content_keeps_literal_content_internal_text() -> None:
    # Only markers that decode as Inspect state are hidden; prose stays.
    text = "Inspect writes <content-internal>example</content-internal> markers."
    assert readable_content(text) == text


def test_centaur_agent_prints_text_based_actions_exactly() -> None:
    # With mini's text-based model class the command lives in the content.
    content = (
        f'<think redacted="true">\n{BLOB}\n</think>\n'
        "```mswea_bash_command\ncat <<'X' > f\na\n\n\n\nb\nX\n```"
    )
    agent = CentaurAgent(  # type: ignore[no-untyped-call]
        _Stub(),
        _Stub(),
        system_template="",
        instance_template="",
    )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "extra": {"actions": [{"command": "cat <<'X' > f\na\n\n\n\nb\nX"}]},
    }
    with interactive.console.capture() as capture:
        agent.add_messages(message)
    assert "a\n\n\n\nb" in capture.get()


def test_readable_content_unredacted_reasoning_mentioning_summary_tag() -> None:
    text = (
        "<think>\n<summary>Plan</summary>\n"
        "Wrap it in <details><summary>Title</summary> and run the tests.\n"
        "</think>\nDone."
    )
    shown = readable_content(text)
    assert "Wrap it in <details><summary>Title</summary> and run the tests." in shown


def test_readable_content_summary_only_unredacted_block() -> None:
    text = "<think>\n<summary>Checked the file.</summary>\n\n</think>\nDone."
    assert readable_content(text) == "Checked the file.\nDone."


def test_readable_content_quoted_think_survives_in_summary() -> None:
    text = (
        '<think signature="rs_1" redacted="true">\n'
        "<summary>Models wrap reasoning in <think>x</think> tags.</summary>\n"
        f"{BLOB}\n"
        "</think>\n"
        "Done."
    )
    assert "Models wrap reasoning in <think>x</think> tags." in readable_content(text)


def test_readable_content_deeply_nested_marker_stays_literal() -> None:
    nested = base64.b64encode(("[" * 100_000 + "]" * 100_000).encode()).decode()
    text = f"Quote: <content-internal>{nested}</content-internal>"
    assert readable_content(text) == text


def test_readable_content_keeps_blank_lines_in_prose() -> None:
    text = f"Example:\n\n\n\nx = 1\n<content-internal>{MARKER_B64}</content-internal>"
    assert readable_content(text) == "Example:\n\n\n\nx = 1"


def test_centaur_agent_prints_raw_if_mini_renames_the_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(vars(interactive), "get_content_string")
    monkeypatch.setattr(
        interactive.InteractiveAgent,
        "add_messages",
        lambda self, *messages: list(messages),
    )
    agent = CentaurAgent(  # type: ignore[no-untyped-call]
        _Stub(),
        _Stub(),
        system_template="",
        instance_template="",
    )
    message = {"role": "assistant", "content": CONTENT}
    assert agent.add_messages(message) == [message]


def test_readable_content_marker_deeper_than_inspect_accepts_stays_literal() -> None:
    # inspect_ai's decode_internal rejects state nested deeper than 100.
    nested = base64.b64encode(("[" * 150 + "]" * 150).encode()).decode()
    text = f"Quote: <content-internal>{nested}</content-internal>"
    assert readable_content(text) == text

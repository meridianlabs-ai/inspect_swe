from typing import Literal

import pytest

from tests.conftest import (
    run_example,
    skip_if_no_anthropic,
    skip_if_no_docker,
    skip_if_no_google,
    skip_if_no_openai,
)


@skip_if_no_anthropic
@skip_if_no_docker
def test_claude_code_skills() -> None:
    check_skills("claude_code", "anthropic/claude-sonnet-5-5")


@skip_if_no_openai
@skip_if_no_docker
def test_codex_cli_skills() -> None:
    # gpt-5.5: supports tool_search (gpt-5.4+), so Codex gets its full native
    # tool set. Earlier models (e.g. gpt-5.1-codex) fall back to Codex's generic
    # prompt — see resolve_codex_model_slug / test_codex_model_catalog.
    check_skills("codex_cli", "openai/gpt-5.5")


@skip_if_no_google
@skip_if_no_docker
def test_gemini_cli_skills() -> None:
    check_skills("gemini_cli", "google/gemini-3.1-pro-preview")


@skip_if_no_anthropic
@skip_if_no_docker
def test_opencode_skills() -> None:
    check_skills("opencode", "anthropic/claude-sonnet-5-5")


@skip_if_no_anthropic
@skip_if_no_docker
def test_deepseek_harness_skills() -> None:
    check_skills("deepseek_harness", "anthropic/claude-sonnet-5-5")


@pytest.mark.slow
@skip_if_no_anthropic
@skip_if_no_docker
def test_grok_build_skills() -> None:
    check_skills("grok_build", "anthropic/claude-sonnet-5-5")


def check_skills(
    agent: Literal[
        "claude_code",
        "codex_cli",
        "deepseek_harness",
        "gemini_cli",
        "grok_build",
        "opencode",
    ],
    model: str,
) -> None:
    log = run_example("skills", agent, model)[0]
    assert log.samples

    # Find all assistant messages and tool outputs to check content
    all_content = []
    sample = log.samples[0]
    messages = sample.messages
    for msg in messages:
        if hasattr(msg, "content"):
            if isinstance(msg.content, str):
                all_content.append(msg.content)
            elif isinstance(msg.content, list):
                for item in msg.content:
                    if hasattr(item, "text"):
                        all_content.append(item.text)

    combined_output = " ".join(all_content)

    # Verify the model read the asset (ALPHA-BRAVO-CHARLIE should appear)
    assert "ALPHA-BRAVO-CHARLIE" in combined_output, (
        "Agent did not read the asset file. "
        f"Expected 'ALPHA-BRAVO-CHARLIE' in output but got: {combined_output[:500]}..."
    )

    # Verify the model ran the script (DELTA-ECHO-FOXTROT should appear)
    assert "DELTA-ECHO-FOXTROT" in combined_output, (
        "Agent did not run the script. "
        f"Expected 'DELTA-ECHO-FOXTROT' in output but got: {combined_output[:500]}..."
    )

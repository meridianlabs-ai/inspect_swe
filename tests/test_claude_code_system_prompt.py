import os
import subprocess
from pathlib import Path

import anyio
import pytest
from inspect_ai.agent import AgentState
from inspect_ai.model import ChatMessage, ChatMessageSystem, ChatMessageUser
from inspect_swe import claude_code
from inspect_swe._claude_code import claude_code as claude_code_module
from inspect_swe._claude_code.claude_code import (
    _system_prompt_files,
    run_claude_code_centaur,
)
from inspect_swe._util.centaur import CentaurOptions
from inspect_swe._util.messages import system_texts


def test_system_prompt_appends_to_default() -> None:
    assert _system_prompt_files(
        ["Task prompt", "Agent prompt"], None, is_resume=False
    ) == {"--append-system-prompt-file": "Task prompt\n\nAgent prompt"}


def test_system_prompt_can_replace_default() -> None:
    assert _system_prompt_files([], "Replacement prompt", is_resume=False) == {
        "--system-prompt-file": "Replacement prompt"
    }


def test_task_prompt_is_appended_to_replacement() -> None:
    assert _system_prompt_files(
        ["Task prompt"], "Replacement prompt", is_resume=False
    ) == {
        "--system-prompt-file": "Replacement prompt",
        "--append-system-prompt-file": "Task prompt",
    }


def test_empty_system_prompts_add_no_cli_flags() -> None:
    assert _system_prompt_files([], None, is_resume=False) == {}


def test_resume_reapplies_replacement_without_appended_messages() -> None:
    assert _system_prompt_files(
        ["Round-tripped prompt"], "Replacement prompt", is_resume=True
    ) == {"--system-prompt-file": "Replacement prompt"}


def test_append_and_replace_system_prompts_are_mutually_exclusive() -> None:
    with pytest.raises(
        ValueError,
        match="system_prompt and replace_system_prompt cannot both be specified",
    ):
        claude_code(
            system_prompt="Additional prompt",
            replace_system_prompt="Replacement prompt",
        )


def test_system_texts_takes_task_messages_then_caller_prompt() -> None:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content="Task prompt"),
        ChatMessageUser(content="Do the thing"),
    ]

    assert system_texts(messages, "Agent prompt") == ["Task prompt", "Agent prompt"]


def test_system_texts_without_caller_prompt_keeps_only_task_messages() -> None:
    assert system_texts([ChatMessageSystem(content="Task prompt")], None) == [
        "Task prompt"
    ]


def test_centaur_claude_resume_resends_the_appended_and_replacement_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`claude --resume` in the Centaur shell re-sends both prompt arguments.

    Regression: routing `--resume` to a command without
    `--append-system-prompt-file` left resumed sessions with only Claude Code's own
    prompt on releases that do not keep appended text across a resume.
    """
    captured: dict[str, str] = {}

    async def fake_run_centaur(
        options: CentaurOptions, instructions: str, bashrc: str, state: AgentState
    ) -> None:
        captured["bashrc"] = bashrc

    monkeypatch.setattr(claude_code_module, "run_centaur", fake_run_centaur)

    capture_file = tmp_path / "claude-args"
    claude_binary = tmp_path / "claude"
    claude_binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CLAUDE_CAPTURE"\n')
    claude_binary.chmod(0o755)

    anyio.run(
        lambda: run_claude_code_centaur(
            options=CentaurOptions(),
            claude_cmd=[
                str(claude_binary),
                "--model",
                "sonnet",
                "--system-prompt-file",
                "/home/u/.claude/replace.md",
                "--append-system-prompt-file",
                "/home/u/.claude/append.md",
            ],
            agent_env={},
            state=AgentState(messages=[]),
        )
    )

    bashrc = tmp_path / "bashrc"
    bashrc.write_text(captured["bashrc"])
    shell = tmp_path / "run-claude"
    shell.write_text(
        f'shopt -s expand_aliases\nsource "{bashrc}"\nclaude --resume session-123\n'
    )
    subprocess.run(
        ["bash", str(shell)],
        check=True,
        env={
            "CLAUDE_CAPTURE": str(capture_file),
            "HOME": str(tmp_path / "home"),
            "PATH": os.environ["PATH"],
        },
    )

    assert capture_file.read_text().splitlines() == [
        "--model",
        "sonnet",
        "--system-prompt-file",
        "/home/u/.claude/replace.md",
        "--append-system-prompt-file",
        "/home/u/.claude/append.md",
        "--resume",
        "session-123",
    ]

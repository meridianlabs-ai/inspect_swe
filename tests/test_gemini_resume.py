import hashlib
import importlib
import json
import os
import shutil
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import anyio
import pytest
from inspect_ai.agent import AgentAttempts, AgentState
from inspect_ai.log._transcript import Transcript, init_transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.scorer import Score
from inspect_ai.tool import MCPServerConfigHTTP, MCPServerConfigStdio, Skill
from inspect_ai.util import (
    ExecCompleted,
    ExecOutput,
    ExecRemoteProcess,
    ExecRemoteStreamingOptions,
    ExecResult,
    ExecStderr,
    ExecStdout,
    LimitExceededError,
    SandboxEnvironment,
    Store,
    store,
    token_limit,
)
from inspect_ai.util._limit import record_model_usage
from inspect_ai.util._store import init_subtask_store
from inspect_swe import gemini_cli

adapter = importlib.import_module("inspect_swe._gemini_cli.gemini_cli")

WORKSPACE = "/workspace"
CALLER_HOME = "/home/user/gemini config"


class GeminiSandbox:
    def __init__(self) -> None:
        self.sandbox = AsyncMock(spec=SandboxEnvironment)
        self.files = {f"{WORKSPACE}/GEMINI.md": "Workspace rules"}
        self.writes: list[str] = []
        self.session_roots: dict[str, str] = {}
        self.launches: list[tuple[list[str], str, str]] = []
        self.sessions: set[tuple[str, str, str]] = set()
        self.mcp_server_configs: list[MCPServerConfigHTTP] = []

    async def exec(self, cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[:3] == ["sh", "-c", 'test "$1" -ef "$2"']:
            same = cmd[-2] == cmd[-1]
            return ExecResult(same, 0 if same else 1, "", "")
        if cmd[0] == "ln":
            self.session_roots[cmd[-1]] = cmd[-2]
            return ExecResult(True, 0, "", "")
        if cmd[0] == "/bin/node":
            root, sid, discover = cmd[-3:]
            if target := self.session_roots.get(f"{root}/.gemini/tmp"):
                root = str(PurePosixPath(target).parents[1])
            homes = {
                home
                for home, session, project in self.sessions
                if session == sid
                and project == kwargs["cwd"]
                and (str(PurePosixPath(home).parent) if discover == "1" else home)
                == root
            }
            return ExecResult(True, 0, json.dumps(sorted(homes)), "")
        return ExecResult(True, 0, "/home/user", "")

    async def read_file(self, file: str, **kwargs: Any) -> str:
        if file not in self.files:
            raise FileNotFoundError(file)
        return self.files[file]

    async def write_file(self, file: str, contents: str, **kwargs: Any) -> None:
        self.files[file] = contents
        self.writes.append(file)

    async def exec_remote(
        self,
        cmd: list[str],
        options: ExecRemoteStreamingOptions,
    ) -> AsyncIterator[ExecOutput]:
        assert options.env is not None and options.cwd is not None
        home = options.env["GEMINI_CLI_HOME"]
        sid = cmd[cmd.index("--resume") + 1] if "--resume" in cmd else str(uuid4())
        self.launches.append((cmd, home, sid))
        root = self.session_roots.get(f"{home}/.gemini/tmp", f"{home}/.gemini/tmp")
        self.sessions.add((str(PurePosixPath(root).parents[1]), sid, options.cwd))

        async def events() -> AsyncIterator[ExecOutput]:
            yield ExecStdout(data='{"type":"init",')
            yield ExecStdout(data=f'"session_id":"{sid}"}}\n')
            yield ExecCompleted(exit_code=0)

        return events()


@pytest.fixture
def gemini_sandbox(monkeypatch: pytest.MonkeyPatch) -> GeminiSandbox:
    init_transcript(Transcript())
    init_subtask_store(Store())
    stub = GeminiSandbox()
    sandbox = stub.sandbox
    sandbox.exec.side_effect = stub.exec
    sandbox.read_file.side_effect = stub.read_file
    sandbox.write_file.side_effect = stub.write_file
    sandbox.exec_remote.side_effect = stub.exec_remote

    @asynccontextmanager
    async def fake_bridge(
        state: AgentState, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            state=state, port=kwargs["port"], mcp_server_configs=stub.mcp_server_configs
        )

    monkeypatch.setattr(adapter, "sandbox_env", lambda _: sandbox)
    monkeypatch.setattr(adapter, "sandbox_agent_bridge", fake_bridge)
    monkeypatch.setattr(
        adapter,
        "ensure_gemini_runtime",
        AsyncMock(return_value=("linux-x64", "/bin/node")),
    )
    monkeypatch.setattr(
        adapter,
        "ensure_gemini_cli_setup",
        AsyncMock(return_value=("/bin/gemini", "/bin/node")),
    )
    return stub


def first_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Caller rules"),
            ChatMessageUser(content="First task"),
        ]
    )


def followup_turn() -> AgentState:
    return AgentState(
        messages=[
            ChatMessageSystem(content="Instructions observed by the bridge"),
            ChatMessageUser(content="First task"),
            ChatMessageAssistant(content="First answer"),
            ChatMessageUser(content="Second task"),
        ]
    )


async def test_gemini_settings_are_private_to_each_agent(
    gemini_sandbox: GeminiSandbox,
) -> None:
    for name in ("alice", "ben"):
        agent = gemini_cli(
            cwd=WORKSPACE,
            mcp_servers=[MCPServerConfigStdio(name=name, command="serve")],
        )
        await agent(first_turn())

    assert gemini_sandbox.launches[0][1] != gemini_sandbox.launches[1][1]
    for name, (cmd, home, _) in zip(
        ("alice", "ben"), gemini_sandbox.launches, strict=True
    ):
        assert cmd[cmd.index("--allowed-mcp-server-names") + 1] == name
        settings = json.loads(gemini_sandbox.files[f"{home}/.gemini/settings.json"])
        assert set(settings["mcpServers"]) == {name}
    assert "/home/user/.gemini/settings.json" not in gemini_sandbox.writes
    # A launch without skills needs no workspace comparison.
    assert not any(
        call.args[0][:3] == ["sh", "-c", 'test "$1" -ef "$2"']
        for call in gemini_sandbox.sandbox.exec.await_args_list
    )


@pytest.mark.parametrize("centaur", [False, True])
async def test_gemini_preserves_existing_profile(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch, centaur: bool
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    home = f"{WORKSPACE}/existing profile"
    settings = f"{home}/.gemini/settings.json"
    original = json.dumps(
        {
            "tools": {"exclude": ["run_shell_command"]},
            "privacy": {"usageStatisticsEnabled": True, "other": True},
            "security": {"auth": {"selectedType": "oauth-personal"}, "other": True},
            "hooks": {"BeforeAgent": []},
            "mcpServers": {
                "profile": {"command": "serve"},
                "bridge": {"command": "profile-command"},
            },
            "url": 'https://example.org/"/*literal*/',
        }
    )
    original = "// settings\n/* profile */ " + original + " // end"
    gemini_sandbox.files[settings] = original
    memory = f"{home}/.gemini/GEMINI.md"
    gemini_sandbox.files[memory] = "Profile instructions"
    agent = gemini_cli(
        cwd=WORKSPACE,
        env={"GEMINI_CLI_HOME": "existing profile"},
        centaur=centaur,
        mcp_servers=[MCPServerConfigStdio(name="bridge", command="serve")],
    )
    await agent(first_turn())
    await agent(followup_turn())
    assert gemini_sandbox.files[settings] == original
    assert gemini_sandbox.files[memory] == "Profile instructions"
    if centaur:
        first_call, second_call = run_centaur.await_args_list
        launch = first_call.kwargs["agent_env"]["GEMINI_CLI_HOME"]
        assert second_call.kwargs["agent_env"]["GEMINI_CLI_HOME"] == launch
    else:
        first, second = gemini_sandbox.launches
        assert first[1:] == second[1:]
        launch = first[1]
    assert (
        gemini_sandbox.session_roots[f"{launch}/.gemini/tmp"] == f"{home}/.gemini/tmp"
    )
    generated = json.loads(gemini_sandbox.files[f"{launch}/.gemini/settings.json"])
    assert generated["tools"]["exclude"] == ["run_shell_command"]
    assert generated["hooks"] == {"BeforeAgent": []}
    assert generated["privacy"] == {"usageStatisticsEnabled": False, "other": True}
    assert generated["security"] == {
        "auth": {"selectedType": "gemini-api-key"},
        "other": True,
    }
    assert set(generated["mcpServers"]) == {"bridge", "profile"}
    assert generated["mcpServers"]["bridge"]["command"] == "serve"
    assert generated["url"] == 'https://example.org/"/*literal*/'
    assert (
        gemini_sandbox.files[f"{launch}/.gemini/GEMINI.md"]
        == "Profile instructions\n\nCaller rules"
    )


@pytest.mark.parametrize(
    "names",
    [
        " AGENTS.md ",
        ["MISSING.md", "GEMINI.md", "AGENTS.md", "../other.md", "settings.json"],
    ],
)
async def test_gemini_stages_selected_context_files_once(
    gemini_sandbox: GeminiSandbox, names: str | list[str]
) -> None:
    profile = f"{CALLER_HOME}/.gemini"
    gemini_sandbox.files[f"{profile}/settings.json"] = json.dumps(
        {"context": {"fileName": names}}
    )
    source = f"{profile}/AGENTS.md"
    gemini_sandbox.files[source] = "Profile @./rules.md"
    gemini_sandbox.files[f"{profile}/GEMINI.md"] = "Profile memory"
    agent = gemini_cli(
        cwd=WORKSPACE, env={"GEMINI_CLI_HOME": CALLER_HOME}, user="agent"
    )
    await agent(first_turn())
    gemini_sandbox.files[source] = "Changed between turns"
    await agent(followup_turn())

    target = f"{gemini_sandbox.launches[0][1]}/.gemini"
    assert gemini_sandbox.files[f"{target}/AGENTS.md"] == "Profile @./rules.md"
    assert (
        gemini_sandbox.files[f"{target}/GEMINI.md"] == "Profile memory\n\nCaller rules"
    )
    assert gemini_sandbox.writes.count(f"{target}/GEMINI.md") == 1
    assert gemini_sandbox.writes.count(f"{target}/settings.json") == 2
    assert f"{target}/MISSING.md" not in gemini_sandbox.files
    settings = json.loads(gemini_sandbox.files[f"{target}/settings.json"])
    assert settings["context"]["fileName"] == (
        ["AGENTS.md", "GEMINI.md"] if isinstance(names, str) else names
    )
    sandbox = gemini_sandbox.sandbox
    sandbox.read_file.assert_any_await(source, user="agent")
    sandbox.write_file.assert_any_await(
        f"{target}/AGENTS.md", "Profile @./rules.md", user="agent"
    )
    assert all(".." not in call.args[0] for call in sandbox.read_file.await_args_list)


@pytest.mark.parametrize("invalid", ["{invalid}", "[]"])
async def test_gemini_names_invalid_profile_settings(
    gemini_sandbox: GeminiSandbox,
    invalid: str,
) -> None:
    path = f"{CALLER_HOME}/.gemini/settings.json"
    gemini_sandbox.files[path] = "// comment\n" + invalid
    with pytest.raises(RuntimeError, match="settings.json") as error:
        await gemini_cli(cwd=WORKSPACE, env={"HOME": CALLER_HOME})(first_turn())
    assert path in str(error.value)
    assert not gemini_sandbox.launches


async def test_gemini_keeps_instruction_tokens_literal(
    gemini_sandbox: GeminiSandbox,
) -> None:
    profile = f"{CALLER_HOME}/.gemini"
    gemini_sandbox.files[f"{profile}/GEMINI.md"] = "Read @./profile.md"
    agent = gemini_cli(
        cwd=WORKSPACE,
        env={"GEMINI_CLI_HOME": CALLER_HOME},
        system_prompt="Use @pytest.fixture and @./notes.md with `@alice`.",
    )
    state = first_turn()
    state.messages[0] = ChatMessageSystem(
        content="@Override for @scope/pkg and email a@b.com. `keep @inside`"
    )
    await agent(state)
    await agent(followup_turn())
    path = f"{profile}/inspect/.gemini/GEMINI.md"
    assert gemini_sandbox.files[path] == (
        "Read @./profile.md\n\n"
        "`@Override` for `@scope/pkg` and email a@b.com. `keep @inside`\n\n"
        "Use `@pytest.fixture` and `@./notes.md` with `@alice`."
    )
    assert gemini_sandbox.writes.count(path) == 1


@pytest.mark.parametrize(
    ("memory", "task", "package", "annotation"),
    [
        ("", "Never put the ` character in a file name.", "`@types/node`", "@Override"),
        (
            "Read @./rules.md and quote with `",
            "Build it.",
            "`@types/node`",
            "@Override",
        ),
        ("", "Shell prompt:\n```\n$ make test", "@types/node", "`@Override`"),
        ("", "Build it.", "@types/node", "@Override"),
    ],
    ids=["atpair", "memorypair", "atfence", "balanced"],
)
async def test_gemini_quotes_tokens_across_the_whole_instruction_file(
    gemini_sandbox: GeminiSandbox,
    memory: str,
    task: str,
    package: str,
    annotation: str,
) -> None:
    profile = f"{CALLER_HOME}/.gemini"
    if memory:
        gemini_sandbox.files[f"{profile}/GEMINI.md"] = memory
    state = first_turn()
    state.messages[0] = ChatMessageSystem(content=task)
    await gemini_cli(
        cwd=WORKSPACE,
        env={"GEMINI_CLI_HOME": CALLER_HOME},
        system_prompt="Install with `npm install @types/node`.\n\n```java\n@Override\nvoid start();\n```",
    )(state)
    prefix = f"{memory}\n\n" if memory else ""
    assert gemini_sandbox.files[f"{profile}/inspect/.gemini/GEMINI.md"] == (
        f"{prefix}{task}\n\nInstall with `npm install {package}`.\n\n"
        f"```java\n{annotation}\nvoid start();\n```"
    )


async def test_gemini_rechecks_code_spans_after_quoting(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE, system_prompt="`` @a/b` @./f.md`")(first_turn())
    [(_, home, _)] = gemini_sandbox.launches
    assert gemini_sandbox.files[f"{home}/.gemini/GEMINI.md"] == (
        "Caller rules\n\n`` `@a/b`` `@./f.md``"
    )


async def test_gemini_cli_home_wins_over_home(
    gemini_sandbox: GeminiSandbox,
) -> None:
    gemini_sandbox.files[f"{CALLER_HOME}/.gemini/GEMINI.md"] = "From GEMINI_CLI_HOME"
    gemini_sandbox.files["/other/.gemini/GEMINI.md"] = "From HOME"
    await gemini_cli(
        cwd=WORKSPACE, env={"HOME": "/other", "GEMINI_CLI_HOME": CALLER_HOME}
    )(first_turn())
    [(_, launch, _)] = gemini_sandbox.launches
    assert launch == f"{CALLER_HOME}/.gemini/inspect"
    assert gemini_sandbox.files[f"{launch}/.gemini/GEMINI.md"].startswith(
        "From GEMINI_CLI_HOME"
    )


async def test_gemini_stages_memory_named_only_by_the_workspace(
    gemini_sandbox: GeminiSandbox,
) -> None:
    path = f"{WORKSPACE}/.gemini/settings.json"
    workspace = '{"context":{"fileName":"TEAM.md"}} // user settings'
    gemini_sandbox.files[path] = workspace
    gemini_sandbox.files[f"{CALLER_HOME}/.gemini/TEAM.md"] = "Team memory"
    await gemini_cli(cwd=WORKSPACE, env={"HOME": CALLER_HOME}, user="agent")(
        first_turn()
    )
    [(_, launch, _)] = gemini_sandbox.launches
    assert gemini_sandbox.files[f"{launch}/.gemini/TEAM.md"] == "Team memory"
    assert gemini_sandbox.files[path] == workspace
    gemini_sandbox.sandbox.read_file.assert_any_await(path, user="agent")


@pytest.mark.parametrize("memory", ["", "Saved profile instructions"])
async def test_gemini_stages_only_profile_memory_for_an_external_journal(
    gemini_sandbox: GeminiSandbox, memory: str
) -> None:
    sid = str(uuid4())
    gemini_sandbox.sessions.add((CALLER_HOME, sid, WORKSPACE))
    profile = f"{CALLER_HOME}/.gemini"
    if memory:
        gemini_sandbox.files[f"{profile}/GEMINI.md"] = memory
    await gemini_cli(
        cwd=WORKSPACE,
        env={"GEMINI_CLI_HOME": CALLER_HOME},
        resume_session_id=sid,
        system_prompt="New agent rules",
    )(first_turn())
    assert gemini_sandbox.files[f"{profile}/inspect/.gemini/GEMINI.md"] == memory


async def test_gemini_refuses_failed_profile_links(
    gemini_sandbox: GeminiSandbox,
) -> None:
    async def fail_link(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[0] == "sh":
            return ExecResult(False, 1, "", "not writable")
        return await gemini_sandbox.exec(cmd, **kwargs)

    gemini_sandbox.sandbox.exec.side_effect = fail_link
    with pytest.raises(RuntimeError, match="Cannot link Gemini profile: not writable"):
        await gemini_cli(cwd=WORKSPACE, env={"HOME": CALLER_HOME})(first_turn())
    assert not gemini_sandbox.launches


async def test_gemini_empty_profile_stays_in_one_launch_home(
    gemini_sandbox: GeminiSandbox,
) -> None:
    env = {"GEMINI_CLI_HOME": CALLER_HOME}
    agent = gemini_cli(cwd=WORKSPACE, env=env, user="agent")
    await agent(first_turn())
    await agent(followup_turn())
    [(cmd, home, sid), (_, resumed, _)] = gemini_sandbox.launches
    await gemini_cli(cwd=WORKSPACE, env=env, user="agent", resume_session_id=sid)(
        first_turn()
    )
    assert home == resumed == gemini_sandbox.launches[-1][1]
    assert home != CALLER_HOME
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    assert f"{CALLER_HOME}/.gemini/settings.json" not in gemini_sandbox.writes
    sb = gemini_sandbox.sandbox
    for call in sb.exec.await_args_list:
        assert call.kwargs["user"] == "agent"
    assert sb.read_file.await_count
    for call in sb.read_file.await_args_list + sb.write_file.await_args_list:
        assert call.kwargs["user"] == "agent"
    for launch in sb.exec_remote.await_args_list:
        assert launch.kwargs["options"].user == "agent"
    commands = [
        call
        for call in sb.exec.await_args_list
        if call.args and call.args[0][0] in ("ln", "/bin/node", "sh", "mkdir")
    ]
    assert {call.args[0][0] for call in commands} == {"ln", "/bin/node", "sh", "mkdir"}
    lookups = [call.args[0][-3] for call in commands if call.args[0][0] == "/bin/node"]
    assert lookups == [CALLER_HOME, home, CALLER_HOME, home]
    for call in commands:
        if call.args[0][0] == "ln":
            assert "-sfnT" in call.args[0]


async def test_gemini_centaur_quotes_home_and_uses_text(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "run_centaur", run_centaur)
    await gemini_cli(cwd=WORKSPACE, centaur=True, env={"GEMINI_CLI_HOME": "a $home"})(
        first_turn()
    )
    [call] = run_centaur.await_args_list
    bashrc = call.args[2]
    assert "export GEMINI_CLI_HOME='/workspace/a $home/.gemini/inspect'" in bashrc
    assert "--output-format text" in bashrc
    assert "exec 0</dev/null" not in bashrc


async def test_gemini_relative_home_is_anchored_to_the_workspace(
    gemini_sandbox: GeminiSandbox,
) -> None:
    gemini_sandbox.files[f"{WORKSPACE}/relative/.gemini/settings.json"] = (
        '{"tools":{"exclude":["run_shell_command"]}}'
    )
    await gemini_cli(cwd=WORKSPACE, env={"HOME": "relative"})(first_turn())
    [launch] = gemini_sandbox.sandbox.exec_remote.await_args_list
    env = launch.kwargs["options"].env
    assert env["HOME"] == f"{WORKSPACE}/relative"
    assert env["GEMINI_CLI_HOME"].startswith(f"{WORKSPACE}/relative/.inspect-gemini/")
    assert not gemini_sandbox.session_roots
    settings = json.loads(
        gemini_sandbox.files[env["GEMINI_CLI_HOME"] + "/.gemini/settings.json"]
    )
    assert settings["tools"]["exclude"] == ["run_shell_command"]


async def test_gemini_empty_home_preserves_the_detected_home(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE, env={"HOME": ""})(first_turn())

    [launch] = gemini_sandbox.sandbox.exec_remote.await_args_list
    env = launch.kwargs["options"].env
    assert env["HOME"] == "/home/user"
    assert env["GEMINI_CLI_HOME"].startswith("/home/user/.inspect-gemini/")


async def test_gemini_resumes_the_owned_session_after_another_agent_runs(
    gemini_sandbox: GeminiSandbox,
) -> None:
    alice = gemini_cli(cwd=WORKSPACE)
    await alice(first_turn())
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    await alice(followup_turn())

    _, alice_home, alice_id = gemini_sandbox.launches[0]
    assert gemini_sandbox.launches[1][2] != alice_id
    gemini_sandbox.sandbox.read_file.assert_not_awaited()
    cmd, home, sid = gemini_sandbox.launches[-1]
    assert home == alice_home
    assert sid == alice_id
    assert cmd[-3:] == ["--resume", alice_id, "--prompt=Second task"]


async def test_gemini_starts_fresh_conversations_in_separate_homes(
    gemini_sandbox: GeminiSandbox,
) -> None:
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    agent = gemini_cli(cwd=WORKSPACE, skills=[skill])
    await agent(first_turn())
    other = first_turn()
    other.messages[0] = ChatMessageSystem(content="Other rules")
    await agent(other)
    [(_, home, sid), (_, other_home, other_id)] = gemini_sandbox.launches
    assert sid != other_id
    assert home != other_home
    assert f"{WORKSPACE}/.gemini/skills/example/SKILL.md" in gemini_sandbox.files
    assert all(
        cmd[2] == 'exec 0</dev/null; "$@"' for cmd, _, _ in gemini_sandbox.launches
    )
    for root, rules in [(home, "Caller rules"), (other_home, "Other rules")]:
        assert PurePosixPath(root).parent == PurePosixPath("/home/user/.inspect-gemini")
        assert f"{root}/.gemini/settings.json" in gemini_sandbox.files
        assert gemini_sandbox.files[f"{root}/.gemini/GEMINI.md"] == rules


@pytest.mark.parametrize("used_parent", [False, True])
async def test_gemini_isolates_one_agent_across_stores(
    gemini_sandbox: GeminiSandbox, used_parent: bool
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    if used_parent:
        await agent(first_turn())
    samples = [deepcopy(store()), deepcopy(store())]
    for sample in samples:
        init_subtask_store(sample)
        await agent(first_turn())
    homes = [home for _, home, _ in gemini_sandbox.launches]
    assert len(set(homes)) == len(homes)
    sessions = list(zip(samples, gemini_sandbox.launches[-2:], strict=True))
    for sample, (_, home, sid) in [*sessions, deepcopy(sessions[0])]:
        init_subtask_store(sample)
        await agent(followup_turn())
        assert gemini_sandbox.launches[-1][1:] == (home, sid)


async def test_gemini_applies_explicit_resume_in_each_store(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    _, home, sid = gemini_sandbox.launches[-1]
    agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
    await agent(first_turn())
    assert gemini_sandbox.launches[-1][1:] == (home, sid)
    parent = store()
    init_subtask_store(deepcopy(parent))
    await agent(first_turn())
    assert gemini_sandbox.launches[-1][2] != sid
    init_subtask_store(parent)
    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (home, sid)
    init_subtask_store(Store())
    await agent(first_turn())
    assert gemini_sandbox.launches[-1][1:] == (home, sid)


async def test_gemini_refuses_session_removed_during_setup(
    gemini_sandbox: GeminiSandbox,
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    await agent(first_turn())

    async def write_and_remove(file: str, contents: str, **kwargs: Any) -> None:
        await gemini_sandbox.write_file(file, contents, **kwargs)
        if file.endswith("/settings.json"):
            gemini_sandbox.sessions.clear()

    gemini_sandbox.sandbox.write_file.side_effect = write_and_remove
    with pytest.raises(
        RuntimeError, match="Cannot resume Gemini: session .* is missing"
    ):
        await agent(followup_turn())
    assert len(gemini_sandbox.launches) == 1


async def test_gemini_refuses_retry_if_journal_disappears_during_mcp_readiness(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_sandbox.mcp_server_configs = [
        MCPServerConfigHTTP(name="tools", type="http", url="http://localhost:3000")
    ]

    async def wait(*args: Any, **kwargs: Any) -> None:
        if gemini_sandbox.launches:
            gemini_sandbox.sessions.clear()

    monkeypatch.setattr(adapter, "wait_for_mcp_endpoints", wait)
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value=0)]))
    agent = gemini_cli(
        cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message="Retry")
    )
    with pytest.raises(
        RuntimeError, match="Cannot resume Gemini: session .* is missing"
    ):
        await agent(first_turn())
    assert len(gemini_sandbox.launches) == 1


async def test_gemini_retries_the_owned_session(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "score", AsyncMock(return_value=[Score(value="I")]))
    await gemini_cli(
        cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message="Retry")
    )(first_turn())

    [(_, home, sid), (retry, retry_home, retry_id)] = gemini_sandbox.launches
    assert (retry_home, retry_id) == (home, sid)
    assert retry[-3:] == ["--resume", sid, "--prompt=Retry"]


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("- Check the sum", "- Check the sum"),
        ("/src/calc.py is wrong", "User task\n/src/calc.py is wrong"),
        ("?Why", "User task\n?Why"),
        ("  /help", "User task\n  /help"),
        ("\ufeff/help", "User task\n\ufeff/help"),
        (" \ufeff ?Why", "User task\n \ufeff ?Why"),
        ("<session_context>foo", "User task\n<session_context>foo"),
        ("<hook_context>bar", "User task\n<hook_context>bar"),
        ("", "User task\n"),
    ],
)
async def test_gemini_keeps_tasks_in_resumed_history(
    gemini_sandbox: GeminiSandbox,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    expected: str,
) -> None:
    monkeypatch.setattr(
        adapter,
        "score",
        AsyncMock(side_effect=[[Score(value="C")], [Score(value="I")]]),
    )
    agent = gemini_cli(cwd=WORKSPACE, attempts=AgentAttempts(2, incorrect_message=task))
    for turn in (first_turn(), followup_turn()):
        turn.messages[-1] = ChatMessageUser(content=task)
        await agent(turn)
    assert [cmd[-1] for cmd, _, _ in gemini_sandbox.launches] == [
        f"--prompt={expected}"
    ] * 3


async def test_gemini_delivers_caller_rules_in_the_home_instruction_file(
    gemini_sandbox: GeminiSandbox,
) -> None:
    agent = gemini_cli(cwd=WORKSPACE, system_prompt="Additional rules")
    await agent(first_turn())
    await agent(followup_turn())

    [(first, home, _), (second, _, _)] = gemini_sandbox.launches
    assert (first[-1], second[-1]) == ("--prompt=First task", "--prompt=Second task")
    carrier = f"{home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Caller rules\n\nAdditional rules"
    assert gemini_sandbox.files[f"{WORKSPACE}/GEMINI.md"] == "Workspace rules"


async def test_gemini_attachment_is_owned_once_the_process_starts(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    [(_, _, sid)] = gemini_sandbox.launches
    agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
    process = MagicMock(spec=ExecRemoteProcess)
    process.__aiter__.side_effect = lambda: process
    process.__anext__.side_effect = [TimeoutError("sandbox poll timed out")]
    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = process

    with pytest.raises(TimeoutError):
        await agent(first_turn())

    owners = [
        key
        for key in store().keys()
        if key.startswith("gemini_cli_session_id_") and store().get(key) == sid
    ]
    assert len(owners) == 2


@pytest.mark.parametrize(
    "resume, report", [(False, True), (False, False), (True, True)]
)
async def test_gemini_poll_timeout_kills_process_and_keeps_reported_id(
    gemini_sandbox: GeminiSandbox, resume: bool, report: bool
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    await agent(first_turn())
    [(_, previous_home, previous_id)] = gemini_sandbox.launches
    session_id = str(uuid4())
    process = MagicMock(spec=ExecRemoteProcess)
    process.__aiter__.side_effect = lambda: process
    events: list[ExecOutput | TimeoutError] = []
    if report:
        events.append(
            ExecStdout(data=f'{{"type":"init","session_id":"{session_id}"}}\n')
        )
    events.append(TimeoutError("sandbox poll timed out"))
    process.__anext__.side_effect = events
    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = process

    with pytest.raises(TimeoutError, match="sandbox poll timed out"):
        await agent(followup_turn() if resume else first_turn())

    process.kill.assert_awaited_once_with()
    home = remote.await_args.kwargs["options"].env["GEMINI_CLI_HOME"]
    assert (home == previous_home) is resume
    # Only a fresh launch with its own ID can replace the previous conversation.
    expected = (previous_home, previous_id)
    if report and not resume:
        gemini_sandbox.sessions.add((home, session_id, WORKSPACE))
        expected = (home, session_id)
    remote.side_effect = gemini_sandbox.exec_remote
    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == expected


async def test_gemini_centaur_reuses_its_home_on_followup(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    agent = gemini_cli(cwd=WORKSPACE, centaur=True, env={"HOME": CALLER_HOME})
    await agent(first_turn())
    await agent(followup_turn())

    first, followup = run_centaur.await_args_list
    home = first.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    launch = followup.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    assert home == launch == "/home/user/.gemini/inspect"
    assert (
        gemini_sandbox.session_roots[f"{launch}/.gemini/tmp"]
        == "/home/user/.gemini/tmp"
    )
    carrier = f"{home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Caller rules"


@pytest.mark.parametrize("home", [None, CALLER_HOME], ids=["default", "caller"])
async def test_gemini_centaur_stages_rules_with_existing_transcript(
    gemini_sandbox: GeminiSandbox, monkeypatch: pytest.MonkeyPatch, home: str | None
) -> None:
    run_centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", run_centaur)
    agent = gemini_cli(
        cwd=WORKSPACE, centaur=True, env={"GEMINI_CLI_HOME": home} if home else None
    )
    await agent(followup_turn())
    await agent(followup_turn())
    first, second = run_centaur.await_args_list
    first_home = first.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    second_home = second.kwargs["agent_env"]["GEMINI_CLI_HOME"]
    assert first_home == second_home == f"{home or '/home/user'}/.gemini/inspect"
    carrier = f"{first_home}/.gemini/GEMINI.md"
    assert gemini_sandbox.writes.count(carrier) == 1
    assert gemini_sandbox.files[carrier] == "Instructions observed by the bridge"


async def test_gemini_takes_the_first_valid_init_id(
    gemini_sandbox: GeminiSandbox,
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    sid = str(uuid4())

    async def events() -> AsyncIterator[ExecOutput]:
        for kind, value in [
            ("message", str(uuid4())),
            ("init", 42),
            ("init", sid),
            ("init", str(uuid4())),
        ]:
            event = {"type": kind, "session_id": value}
            yield ExecStdout(data=json.dumps(event) + "\n")
        yield ExecCompleted(exit_code=0)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()
    await agent(first_turn())
    home = remote.await_args.kwargs["options"].env["GEMINI_CLI_HOME"]
    gemini_sandbox.sessions.add((home, sid, WORKSPACE))
    remote.side_effect = gemini_sandbox.exec_remote
    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (home, sid)


@pytest.mark.parametrize(
    "resume, reported",
    [(False, None), (True, None), (True, "c1fc0750-7f66-48c2-839a-91b072197df0")],
)
async def test_gemini_requires_matching_init(
    gemini_sandbox: GeminiSandbox, resume: bool, reported: str | None
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    if resume:
        await agent(first_turn())

    async def events() -> AsyncIterator[ExecOutput]:
        if reported:
            yield ExecStdout(
                data=json.dumps({"type": "init", "session_id": reported}) + "\n"
            )
        yield ExecCompleted(exit_code=0)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()
    if resume and reported is None:
        [(_, home, owned)] = gemini_sandbox.launches
        await agent(followup_turn())
        remote.side_effect = gemini_sandbox.exec_remote
        await agent(followup_turn())
        assert gemini_sandbox.launches[-1][1:] == (home, owned)
        return

    error = "expected session" if reported else "did not report its native session ID"
    with pytest.raises(RuntimeError, match=error):
        await agent(followup_turn() if resume else first_turn())


@pytest.mark.parametrize("report_id", [False, True])
async def test_gemini_failed_fresh_launch_preserves_owner_and_stderr(
    gemini_sandbox: GeminiSandbox, report_id: bool
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    await agent(first_turn())
    [(_, home, sid)] = gemini_sandbox.launches

    async def events() -> AsyncIterator[ExecOutput]:
        if report_id:
            yield ExecStdout(data=f'{{"type":"init","session_id":"{uuid4()}"}}\n')
        yield ExecStdout(
            data=json.dumps({"type": "message", "content": "x" * 3000}) + "\n"
        )
        yield ExecStderr(data="Native failure")
        yield ExecCompleted(exit_code=1)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()
    with pytest.raises(RuntimeError, match="Native failure"):
        await agent(first_turn())
    remote.side_effect = gemini_sandbox.exec_remote
    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (home, sid)


@pytest.mark.parametrize(
    ("native_id", "exit_code", "error"),
    [
        ("", 7, "(?s)Error executing gemini cli agent 7:.*CLI fixture failed"),
        ("invalid", 0, "Gemini did not report its native session ID"),
    ],
    ids=["cli-error", "missing-valid-uuid"],
)
async def test_gemini_drains_stream_after_an_invalid_session_id(
    gemini_sandbox: GeminiSandbox, native_id: str, exit_code: int, error: str
) -> None:
    async def events() -> AsyncIterator[ExecOutput]:
        yield ExecStdout(
            data=json.dumps({"type": "init", "session_id": native_id}) + "\n"
        )
        yield ExecStderr(data="CLI fixture failed")
        yield ExecCompleted(exit_code=exit_code)

    remote = gemini_sandbox.sandbox.exec_remote
    remote.side_effect = None
    remote.return_value = events()

    with pytest.raises(RuntimeError, match=error):
        await gemini_cli(cwd=WORKSPACE)(first_turn())
    assert not any(key.startswith("gemini_cli_session_id_") for key in store().keys())


async def test_gemini_retries_attachment_after_interrupted_setup(
    gemini_sandbox: GeminiSandbox,
) -> None:
    await gemini_cli(cwd=WORKSPACE)(first_turn())
    [(_, home, sid)] = gemini_sandbox.launches
    agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
    gemini_sandbox.sandbox.write_file.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        await agent(first_turn())
    gemini_sandbox.sandbox.write_file.side_effect = gemini_sandbox.write_file
    await agent(first_turn())
    assert len(gemini_sandbox.launches) == 2
    cmd, retry_home, retry_id = gemini_sandbox.launches[-1]
    assert cmd[-3:] == ["--resume", sid, "--prompt=First task"]
    assert (retry_home, retry_id) == (home, sid)


@pytest.mark.parametrize("managed_home", [False, True], ids=["caller-home", "managed"])
async def test_gemini_attaches_to_an_existing_native_session(
    gemini_sandbox: GeminiSandbox, managed_home: bool
) -> None:
    env = None if managed_home else {"GEMINI_CLI_HOME": CALLER_HOME}
    await gemini_cli(cwd=WORKSPACE, env=env)(first_turn())
    _, home, sid = gemini_sandbox.launches[-1]

    agent = gemini_cli(cwd=WORKSPACE, env=env, resume_session_id=sid, user="agent")
    await agent(first_turn())

    adapter.ensure_gemini_runtime.assert_awaited_once_with(
        gemini_sandbox.sandbox, "agent"
    )
    assert adapter.ensure_gemini_cli_setup.await_args.args[2] == "agent"
    assert adapter.ensure_gemini_cli_setup.await_args.kwargs["require_cli_home"] is True
    assert adapter.ensure_gemini_cli_setup.await_args.kwargs["home"] == "/home/user"
    assert adapter.ensure_gemini_cli_setup.await_args.kwargs["runtime"] == (
        "linux-x64",
        "/bin/node",
    )
    cmd, attached_home, attached_sid = gemini_sandbox.launches[-1]
    assert attached_sid == sid
    assert attached_home == home
    assert gemini_sandbox.files[f"{attached_home}/.gemini/GEMINI.md"] == "Caller rules"
    assert cmd[-3:] == ["--resume", sid, "--prompt=First task"]
    assert gemini_sandbox.writes.count(f"{home}/.gemini/GEMINI.md") == 1

    # A copy of the journal in another home makes rediscovery ambiguous.
    gemini_sandbox.sessions.add(("/home/user/.inspect-gemini/copy", sid, WORKSPACE))
    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (attached_home, sid)

    fresh = first_turn()
    fresh.messages[0] = ChatMessageSystem(content="Independent rules")
    await agent(fresh)
    fresh_cmd, fresh_home, fresh_id = gemini_sandbox.launches[-1]
    assert "--resume" not in fresh_cmd
    assert fresh_id != sid
    assert (fresh_home != attached_home) == managed_home
    assert (
        gemini_sandbox.files[f"{fresh_home}/.gemini/GEMINI.md"] == "Independent rules"
    )

    await agent(followup_turn())
    assert gemini_sandbox.launches[-1][1:] == (fresh_home, fresh_id)


@pytest.mark.parametrize(
    "case", ["orphan", "deleted", "missing", "foreign-project", "ambiguous"]
)
async def test_gemini_refuses_a_session_it_cannot_locate(
    gemini_sandbox: GeminiSandbox, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = gemini_cli(cwd=WORKSPACE)
    state = followup_turn()
    if case == "deleted":
        await agent(first_turn())
        gemini_sandbox.sessions.clear()
    elif case != "orphan":
        sid = str(uuid4())
        managed = "/home/user/.inspect-gemini"
        if case == "foreign-project":
            gemini_sandbox.sessions.add((f"{managed}/other", sid, "/other-project"))
        elif case == "ambiguous":
            gemini_sandbox.sessions.update(
                (f"{managed}/{name}", sid, WORKSPACE) for name in ("one", "two")
            )
        agent = gemini_cli(cwd=WORKSPACE, resume_session_id=sid)
        state = first_turn()
    install = AsyncMock(side_effect=RuntimeError("installer unavailable"))
    monkeypatch.setattr(adapter, "ensure_gemini_cli_setup", install)
    launches = len(gemini_sandbox.launches)

    with pytest.raises(RuntimeError, match="Cannot resume Gemini"):
        await agent(state)
    assert len(gemini_sandbox.launches) == launches
    install.assert_not_awaited()
    if case == "orphan":
        adapter.ensure_gemini_runtime.assert_not_awaited()


@pytest.fixture
def local_gemini(gemini_sandbox: GeminiSandbox, tmp_path: Path) -> GeminiSandbox:
    async def run(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[0] == "/bin/node":
            node = shutil.which("node")
            if node is None:
                pytest.skip("Node.js is required to exercise Gemini's journal lookup")
            cmd = [node, *cmd[1:]]
        elif cmd[0] not in ("mkdir", "ln", "sh"):
            return await gemini_sandbox.exec(cmd, **kwargs)
        result = await anyio.run_process(
            cmd, cwd=kwargs.get("cwd", tmp_path), check=False
        )
        if cmd[0] == "sh" and result.returncode == 0:
            assert not result.stderr
        return ExecResult(
            result.returncode == 0,
            result.returncode,
            result.stdout.decode(),
            result.stderr.decode(),
        )

    gemini_sandbox.sandbox.exec.side_effect = run
    return gemini_sandbox


@pytest.mark.parametrize(
    "case",
    [
        "project",
        "same-prefix",
        "legacy",
        "foreign-legacy",
        "corrupt",
        "unreadable",
        "missing",
        "managed",
        "ambiguous",
        "other-files",
    ],
)
async def test_gemini_journal_lookup(
    local_gemini: GeminiSandbox, tmp_path: Path, case: str
) -> None:
    cwd = tmp_path.resolve()
    home = cwd / "homes"
    sid = str(uuid4())
    discover = case in ("managed", "ambiguous", "missing")
    selected = home / "selected" if discover else home

    def journal(root: Path, project: Path, session: str) -> Path:
        directory = root / ".gemini/tmp" / project.name
        chats = directory / "chats"
        chats.mkdir(parents=True)
        (directory / ".project_root").write_text(f"{project}/.\n")
        path = chats / f"session-2026-01-01T00-00-{session[:8]}.jsonl"
        path.write_text(json.dumps({"sessionId": session}) + "\n")
        return path

    if case in ("legacy", "foreign-legacy"):
        project = cwd if case == "legacy" else cwd / "other"
        slug = hashlib.sha256(str(project).encode()).hexdigest()
        chats = home / ".gemini/tmp" / slug / "chats"
        chats.mkdir(parents=True)
        path = chats / f"session-2026-01-01T00-00-{sid[:8]}.json"
        path.write_text(json.dumps({"sessionId": sid}, indent=2))
    elif case == "project":
        journal(home, cwd / "other", sid)
    elif case == "same-prefix":
        journal(home, cwd, sid[:8] + str(uuid4())[8:])
    elif case == "corrupt":
        journal(home, cwd, sid).write_text("{broken\n")
    elif case == "unreadable":
        path = journal(home, cwd, sid)
        path.rename(path.with_suffix(".bak"))
        path.with_suffix(".json").mkdir()
    elif case == "other-files":
        path = journal(home, cwd, sid)
        path.rename(path.with_name(f"backup-{sid[:8]}.jsonl"))
        path.with_suffix(".bak").write_text(json.dumps({"sessionId": sid}))
        path.with_name("session-other.jsonl").write_text(json.dumps({"sessionId": sid}))
        path.with_suffix(".json").symlink_to("deleted")
    elif discover and case != "missing":
        journal(selected, cwd, sid)
        journal(home / "other", cwd if case == "ambiguous" else cwd / "other", sid)
        (home / "stray").touch()

    lookup = adapter._require_session(
        local_gemini.sandbox,
        "/bin/node",
        str(home),
        sid,
        str(cwd),
        None,
        discover=discover,
    )
    if case in ("managed", "legacy"):
        assert await lookup == str(selected)
    elif case == "unreadable":
        with pytest.raises(RuntimeError, match="failed to inspect sessions"):
            await lookup
    else:
        reason = "ambiguous" if case == "ambiguous" else "missing"
        with pytest.raises(RuntimeError, match=f"session {sid} is {reason}"):
            await lookup


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("variable", ["HOME", "GEMINI_CLI_HOME"])
@pytest.mark.parametrize("location", [".", "../alias", "../other home"])
async def test_gemini_keeps_supplied_skills_out_of_the_profile(
    local_gemini: GeminiSandbox, tmp_path: Path, variable: str, location: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "alias").symlink_to(workspace, target_is_directory=True)
    profile = (workspace / location).resolve() / ".gemini"
    (profile / "skills/caller").mkdir(parents=True)
    (profile / "hooks").mkdir()

    options = {variable: location}
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    await gemini_cli(cwd=str(workspace), env=options, skills=[skill])(first_turn())

    [(_, launch, _)] = local_gemini.launches
    generated = Path(launch) / ".gemini"
    assert (generated / "hooks").samefile(profile / "hooks")
    assert not (generated / "extensions").is_symlink()
    assert not (Path(launch) / ".agents").is_symlink()
    if profile.parent == workspace:
        installed = generated / "skills/example/SKILL.md"
    else:
        assert (generated / "skills").samefile(profile / "skills")
        installed = workspace / ".gemini/skills/example/SKILL.md"
    writes = [Path(f).resolve() for f in local_gemini.writes if f.endswith("SKILL.md")]
    assert writes == [installed.resolve()]
    assert not writes[0].is_relative_to(profile / "skills")

    await gemini_cli(cwd=str(workspace), env=options)(first_turn())
    _, launch, _ = local_gemini.launches[-1]
    assert (Path(launch) / ".gemini/skills").samefile(profile / "skills")


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize(
    "alias", ["absent", "empty", "occupied", "dangling", "replaced"]
)
async def test_gemini_workspace_skill_collision(
    local_gemini: GeminiSandbox, tmp_path: Path, exit_code: int, alias: str
) -> None:
    workspace = tmp_path / "shared home"
    caller = workspace / ".gemini/skills/example/SKILL.md"
    caller.parent.mkdir(parents=True)
    caller.write_text("Caller")
    shared = workspace / ".agents/skills/example/SKILL.md"
    if alias == "occupied":
        shared.parent.mkdir(parents=True)
        shared.write_text("Workspace")
    elif alias in ("empty", "dangling"):
        shared.parents[1].mkdir(parents=True)
        if alias == "dangling":
            shared.parent.symlink_to("missing")

    await gemini_cli(
        cwd=str(workspace),
        env={"HOME": str(workspace)},
        skills=[
            Skill(name=name, description="Example", instructions="Use tabs.")
            for name in ("other", "example")
        ],
    )(first_turn())
    [(cmd, _, _)] = local_gemini.launches
    [supplied] = [
        Path(f) for f in local_gemini.writes if f.endswith("example/SKILL.md")
    ]
    supplied.parent.mkdir(parents=True)
    supplied.write_text("Supplied")
    # Run the launch wrapper with a stand-in for the CLI. Gemini loads
    # workspace .agents skills last, even after workspace .gemini skills.
    probe = """
        test ! -L .agents/skills/other || exit 2
        if [ -f .agents/skills/example/SKILL.md ]; then
            cat .agents/skills/example/SKILL.md
        fi
    """
    if alias == "replaced":
        probe += "ln -sfnT replacement .agents/skills/example\n"
    # An occupied name, including a dangling link, should skip the write entirely.
    cmd[1] = "-xc"
    result = await anyio.run_process(
        [*cmd[: cmd.index("/bin/gemini")], "bash", "-c", probe + f"exit {exit_code}"],
        cwd=workspace,
        check=False,
    )
    assert result.returncode == exit_code
    expected = {"occupied": b"Workspace", "dangling": b""}
    assert result.stdout == expected.get(alias, b"Supplied")
    if alias in expected:
        assert b"+ ln -sT" not in result.stderr
    assert caller.read_text() == "Caller"
    if alias == "occupied":
        assert shared.read_text() == "Workspace"
    elif alias == "dangling":
        assert shared.parent.readlink() == Path("missing")
    elif alias == "replaced":
        assert shared.parent.readlink() == Path("replacement")
    elif alias == "empty":
        assert list(shared.parents[1].iterdir()) == []
    else:
        assert not (workspace / ".agents").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
async def test_gemini_keeps_supplied_skills_out_of_the_default_home(
    local_gemini: GeminiSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".gemini/skills/example").mkdir(parents=True)

    async def sandbox_home(*args: Any) -> str:
        return str(home)

    monkeypatch.setattr(adapter, "resolve_sandbox_home", sandbox_home)
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    alias = tmp_path / "alias"
    alias.symlink_to(home, target_is_directory=True)
    await gemini_cli(cwd=str(alias), user="worker", skills=[skill])(first_turn())
    local_gemini.sandbox.exec.assert_any_await(
        ["sh", "-c", 'test "$1" -ef "$2"', "sh", str(alias), str(home)], user="worker"
    )

    [(cmd, launch, _)] = local_gemini.launches
    [write] = [f for f in local_gemini.writes if f.endswith("SKILL.md")]
    assert Path(write) == Path(launch) / ".gemini/skills/example/SKILL.md"
    assert cmd[:2] == ["bash", "-c"]
    assert cmd[4] == str(Path(launch) / ".gemini/skills")
    assert "exec 0</dev/null" in cmd[2]


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
async def test_gemini_keeps_workspace_skill_install_for_a_separate_profile(
    local_gemini: GeminiSandbox, tmp_path: Path
) -> None:
    profile = tmp_path / "home/.gemini"
    (profile / "skills").mkdir(parents=True)
    settings = tmp_path / "launch/.gemini"
    destination = await adapter._link_profile(
        local_gemini.sandbox,
        str(profile),
        str(settings),
        None,
        cwd=str(tmp_path),
        link_sessions=False,
        supplied=["example"],
    )
    assert destination is None
    assert (settings / "skills").samefile(profile / "skills")


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("populated", [True, False])
async def test_gemini_offers_profile_skills_beside_supplied_ones(
    local_gemini: GeminiSandbox, tmp_path: Path, populated: bool
) -> None:
    home = tmp_path / "home"
    if populated:
        for name in ("example", "caller"):
            (home / ".gemini/skills" / name).mkdir(parents=True)
    else:
        home.mkdir()
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    await gemini_cli(cwd=str(home), env={"HOME": str(home)}, skills=[skill])(
        first_turn()
    )

    [(_, launch, _)] = local_gemini.launches
    private = Path(launch) / ".gemini/skills"
    if populated:
        assert (private / "caller").samefile(home / ".gemini/skills/caller")
        assert not (private / "example").is_symlink()
    else:
        # Writes are stubbed, so only profile links can be present on disk.
        assert list(private.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
async def test_gemini_centaur_keeps_stdin_and_refreshes_profile_skills(
    local_gemini: GeminiSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "profile"
    caller = home / ".gemini/skills/example"
    caller.mkdir(parents=True)
    (caller / "SKILL.md").write_text("Caller")
    stale = home / ".gemini/inspect/.gemini/inspect-skills/stale"
    stale.mkdir(parents=True)
    centaur = AsyncMock()
    monkeypatch.setattr(adapter, "_run_gemini_cli_centaur", centaur)
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    await gemini_cli(
        centaur=True,
        cwd=str(home),
        env={"GEMINI_CLI_HOME": str(home)},
        skills=[skill],
    )(first_turn())

    assert not stale.exists()
    [call] = centaur.await_args_list
    cmd = call.kwargs["gemini_cmd"]
    # Only the CLI's lifetime should see the temporary link. Centaur passes
    # the human's terminal through, while a headless launch closes stdin.
    result = await anyio.run_process(
        [
            *cmd[: cmd.index("/bin/gemini")],
            "bash",
            "-c",
            "test -L .agents/skills/example && cat",
        ],
        input=b"Interactive input",
        cwd=home,
    )
    assert result.stdout == b"Interactive input"
    assert not (home / ".agents").exists()
    assert (caller / "SKILL.md").read_text() == "Caller"


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize(
    "case", ["linked", "linked skills", "read-only", "read-only parent", "elsewhere"]
)
async def test_gemini_workspace_link_stays_in_the_workspace(
    local_gemini: GeminiSandbox, tmp_path: Path, case: str
) -> None:
    workspace = tmp_path / "home"
    (workspace / ".gemini/skills/example").mkdir(parents=True)
    (workspace / ".gemini/skills/example/SKILL.md").write_text("Caller")
    outside = tmp_path / "outside"
    (outside / "skills").mkdir(parents=True)
    if case == "linked":
        (workspace / ".agents").symlink_to(outside, target_is_directory=True)
    elif case == "linked skills":
        (workspace / ".agents").mkdir()
        (workspace / ".agents/skills").symlink_to(outside / "skills")
    elif case.startswith("read-only"):
        if os.geteuid() == 0:
            pytest.skip("root ignores directory permissions")
        protected = workspace / (".agents/skills" if case == "read-only" else ".agents")
        protected.mkdir(parents=True)
        protected.chmod(0o555)
    elif case == "elsewhere":
        # A Centaur shell can start Gemini in a project with its own skill.
        (outside / ".gemini/skills/example").mkdir(parents=True)
        (outside / ".gemini/skills/example/SKILL.md").write_text("Project")
    skill = Skill(name="example", description="Example", instructions="Use tabs.")
    await gemini_cli(cwd=str(workspace), env={"HOME": str(workspace)}, skills=[skill])(
        first_turn()
    )

    [(cmd, _, _)] = local_gemini.launches
    cmd[1] = "-xc"
    # The supplied copy exists only in the stub, so look for the link itself.
    probe = 'test ! -L .agents/skills/example && test -z "$(ls -A "$1")" && exit 3'
    try:
        result = await anyio.run_process(
            [
                *cmd[: cmd.index("/bin/gemini")],
                "bash",
                "-c",
                probe,
                "bash",
                str(outside / "skills"),
            ],
            cwd=outside if case == "elsewhere" else workspace,
            check=False,
        )
    finally:
        if case.startswith("read-only"):
            protected.chmod(0o755)
    assert result.returncode == 3
    assert list((outside / "skills").iterdir()) == []
    # A failed creation must not register the caller's paths for cleanup.
    if case == "read-only parent":
        assert b"rmdir .agents/skills" not in result.stderr
    elif case == "read-only":
        assert b"readlink .agents/skills/example" not in result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("variable", ["HOME", "GEMINI_CLI_HOME"])
async def test_gemini_links_skills_without_existing_settings(
    local_gemini: GeminiSandbox, tmp_path: Path, variable: str
) -> None:
    home = tmp_path / "selected home"
    skills = home / ".agents/skills"
    skills.mkdir(parents=True)
    await gemini_cli(cwd=str(tmp_path), env={variable: str(home)})(first_turn())
    [(_, launch, _)] = local_gemini.launches
    assert (Path(launch) / ".agents/skills").samefile(skills)
    journals = home / ".gemini/tmp"
    if variable == "GEMINI_CLI_HOME":
        assert (Path(launch) / ".gemini/tmp").samefile(journals)
    else:
        assert not (home / ".gemini").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("variable", ["HOME", "GEMINI_CLI_HOME"])
async def test_gemini_copies_profile_decisions(
    local_gemini: GeminiSandbox, tmp_path: Path, variable: str
) -> None:
    home = tmp_path / "selected home"
    decisions = {
        "mcp-server-enablement.json": '{"server": {"enabled": false}}',
        "acknowledgments/agents.json": '{"/project": {"agent": "digest"}}',
        "extension_integrity.json": '{"store": {}, "signature": "00"}',
        "gemini-credentials.json": "encrypted",
        "integrity.key": "key",
    }
    for name, contents in decisions.items():
        original = home / ".gemini" / name
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_text(contents)
        # A private source file would hide a copy that preserves group access.
        original.chmod(0o640)
    # A private umask inherited from the test process would hide a missing
    # umask in the copy script.
    previous = os.umask(0o022)
    try:
        await gemini_cli(cwd=str(tmp_path), env={variable: str(home)})(first_turn())
    finally:
        os.umask(previous)
    [(_, launch, _)] = local_gemini.launches
    for name, contents in decisions.items():
        staged = Path(launch) / ".gemini" / name
        assert staged.read_text() == contents
        assert staged.stat().st_mode & 0o077 == 0
        staged.write_text("{}")
        assert (home / ".gemini" / name).read_text() == contents


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("indexed", [True, False])
async def test_gemini_private_home_keeps_only_this_projects_memory(
    local_gemini: GeminiSandbox, tmp_path: Path, indexed: bool
) -> None:
    home = tmp_path / "selected home"
    profile = home / ".gemini"
    project = profile / "tmp/workspace-2"
    (project / "memory").mkdir(parents=True)
    (project / "chats").mkdir()
    (project / ".project_root").write_text(str(tmp_path))
    (project / "memory/MEMORY.md").write_text("Project memory")
    if indexed:
        (profile / "projects.json").write_text(
            json.dumps({"projects": {str(tmp_path): project.name}})
        )
    other = profile / "tmp/other"
    (other / "memory").mkdir(parents=True)
    (other / ".project_root").write_text("/other")
    (profile / "tmp/unmarked/memory").mkdir(parents=True)
    empty = profile / "tmp/empty"
    empty.mkdir()
    (empty / ".project_root").write_text(str(tmp_path))
    agent = gemini_cli(cwd=str(tmp_path), env={"HOME": str(home)})
    await agent(first_turn())
    [(_, launch, sid)] = local_gemini.launches
    target = Path(launch) / ".gemini"
    staged = target / "tmp" / project.name
    assert (staged / "memory/MEMORY.md").read_text() == "Project memory"
    assert (staged / ".project_root").read_text() == str(tmp_path)
    if indexed:
        assert (target / "projects.json").read_text() == (
            profile / "projects.json"
        ).read_text()
    else:
        assert not (target / "projects.json").exists()
    assert not (target / "tmp/other").exists()
    assert not (staged / "chats").exists()
    (staged / "memory/MEMORY.md").write_text("Updated in conversation")
    assert (project / "memory/MEMORY.md").read_text() == "Project memory"
    (staged / "chats").mkdir()
    (staged / "chats" / f"session-test-{sid[:8]}.jsonl").write_text(
        json.dumps({"sessionId": sid}) + "\n"
    )
    await agent(followup_turn())
    assert (staged / "memory/MEMORY.md").read_text() == "Updated in conversation"


@pytest.mark.skipif(sys.platform != "linux", reason="Sandbox links require ln -T")
@pytest.mark.parametrize("metadata", [{"kind": "main"}, {}], ids=["main", "untyped"])
async def test_gemini_refuses_subagent_journals_before_launch(
    local_gemini: GeminiSandbox, tmp_path: Path, metadata: dict[str, str]
) -> None:

    workspace = tmp_path.resolve() / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    entries = [
        ".agents",
        *[
            f".gemini/{name}"
            for name in (
                "skills",
                "policies",
                "extensions",
                "hooks",
                "commands",
                "agents",
            )
        ],
    ]
    for entry in entries:
        (home / entry).mkdir(parents=True)
    project = home / ".gemini" / "tmp" / "workspace"
    chats = project / "chats"
    chats.mkdir(parents=True)
    (project / ".project_root").write_text(str(workspace))
    sid = str(uuid4())
    journal = chats / f"session-2026-01-01T00-00-{sid[:8]}.jsonl"
    journal.write_text(json.dumps({"sessionId": sid, "kind": "subagent"}) + "\n")

    agent = gemini_cli(
        cwd=str(workspace),
        env={"GEMINI_CLI_HOME": str(home)},
        resume_session_id=sid,
    )
    with pytest.raises(RuntimeError, match=f"session {sid} is missing"):
        await agent(first_turn())
    assert not local_gemini.launches

    journal.write_text(json.dumps({"sessionId": sid} | metadata) + "\n")
    target = home / ".gemini/inspect/.gemini/tmp"
    target.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Cannot link Gemini sessions"):
        await agent(first_turn())
    assert not local_gemini.launches
    target.rmdir()
    await agent(first_turn())
    assert target.resolve() == project.parent
    for entry in entries:
        assert (home / ".gemini" / "inspect" / entry).resolve() == home / entry
    assert local_gemini.launches[-1][0][-3:] == ["--resume", sid, "--prompt=First task"]


@pytest.mark.parametrize(
    ("stderr", "detail"),
    [("EACCES: permission denied", "EACCES: permission denied"), ("", "exit status 1")],
    ids=["stderr", "exit-code"],
)
async def test_gemini_reports_session_inspection_errors(
    gemini_sandbox: GeminiSandbox, stderr: str, detail: str
) -> None:
    async def failed_lookup(cmd: list[str], **kwargs: Any) -> ExecResult[str]:
        if cmd[0] == "/bin/node":
            return ExecResult(False, 1, "", stderr)
        return await gemini_sandbox.exec(cmd, **kwargs)

    gemini_sandbox.sandbox.exec.side_effect = failed_lookup

    with pytest.raises(RuntimeError, match=rf"failed to inspect sessions \({detail}\)"):
        await gemini_cli(cwd=WORKSPACE, resume_session_id=str(uuid4()))(first_turn())
    assert not gemini_sandbox.launches


async def test_gemini_lookup_requires_a_native_id(
    gemini_sandbox: GeminiSandbox,
) -> None:
    with pytest.raises(RuntimeError, match="no owned session ID"):
        await adapter._require_session(
            gemini_sandbox.sandbox, "/bin/node", CALLER_HOME, None, WORKSPACE, "agent"
        )
    gemini_sandbox.sandbox.exec.assert_not_awaited()


def test_gemini_rejects_invalid_or_interactive_attachment() -> None:
    with pytest.raises(ValueError, match="valid native session ID"):
        gemini_cli(resume_session_id="invalid")
    with pytest.raises(ValueError, match="headless"):
        gemini_cli(centaur=True, resume_session_id=str(uuid4()))


async def test_gemini_checks_the_token_limit_after_setup(
    gemini_sandbox: GeminiSandbox,
) -> None:
    async def exhaust(file: str, contents: str, **kwargs: Any) -> None:
        await gemini_sandbox.write_file(file, contents, **kwargs)
        if file.endswith("/GEMINI.md"):
            record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))

    gemini_sandbox.sandbox.write_file.side_effect = exhaust
    with token_limit(1):
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            await gemini_cli(cwd=WORKSPACE)(first_turn())
    assert gemini_sandbox.writes
    assert not gemini_sandbox.launches


async def test_gemini_does_not_launch_at_the_token_limit(
    gemini_sandbox: GeminiSandbox,
) -> None:
    with token_limit(1):
        record_model_usage(ModelUsage(input_tokens=1, total_tokens=1))
        with pytest.raises(LimitExceededError, match="Token limit reached"):
            await gemini_cli(cwd=WORKSPACE)(first_turn())
    adapter.ensure_gemini_cli_setup.assert_not_awaited()
    assert not gemini_sandbox.writes
    assert not gemini_sandbox.launches

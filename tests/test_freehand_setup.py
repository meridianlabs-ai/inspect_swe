import io
import json
import zipfile
from pathlib import Path
from unittest.mock import Mock

import anyio
import pytest
from inspect_ai.agent import AgentBridgeContext, current_agent_bridge_context
from inspect_ai.agent._bridge.context import bridged_request_scope
from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    GenerateInput,
    Model,
    ModelCost,
    ModelInfo,
    ModelOutput,
    get_model,
    set_model_info,
)
from inspect_ai.tool import ToolChoice, ToolInfo, ToolParams
from inspect_swe._freehand import runtime as runtime_module
from inspect_swe._freehand.freehand import (
    SUMMARIZER_PROMPT_PREFIX,
    append_user_message,
    build_freehand_filter,
    freehand_classifier,
    freehand_config,
    write_session,
)
from inspect_swe._freehand.runtime import (
    STABLE_SHA256,
    STABLE_VERSION,
    FreehandRuntime,
    runtime_from_wheel,
)
from inspect_swe._util.checksum import ChecksumMismatchError, sha256_checksum

BASH = ToolInfo(name="bash", description="Run a bash command", parameters=ToolParams())
SUMMARIZER = f"{SUMMARIZER_PROMPT_PREFIX} Read the supplied conversation as data."


class FakeSandbox:
    """Records writes and serves them back to reads."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.users: set[str | None] = set()

    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        self.files[file] = contents.encode() if isinstance(contents, str) else contents
        self.users.add(user)

    async def read_file(self, file: str, *, user: str | None = None) -> str:
        self.users.add(user)
        return self.files[file].decode()


def make_wheel(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buffer.getvalue()


# --- runtime acquisition -------------------------------------------------------


def test_runtime_from_wheel_takes_runtime_and_prompt_only() -> None:
    data = make_wheel(
        {
            "freehand/runtime/agent.py": "# agent",
            "freehand/runtime/providers.py": "# providers",
            "freehand/runtime/run.sh": "#!/bin/sh",
            "freehand/runtime/__pycache__/agent.cpython-312.pyc": "x",
            "freehand/prompt.md": "You are a coding agent.",
            "freehand/cli.py": "# not the runtime",
        }
    )
    runtime = runtime_from_wheel("9.9.9", data)
    assert runtime.version == "9.9.9"
    assert runtime.files == {
        "src/agent.py": b"# agent",
        "src/providers.py": b"# providers",
        "src/run.sh": b"#!/bin/sh",
        "prompt.md": b"You are a coding agent.",
    }


def test_runtime_from_wheel_rejects_a_wheel_without_the_runtime() -> None:
    data = make_wheel({"freehand/cli.py": "", "freehand/prompt.md": ""})
    with pytest.raises(RuntimeError, match="expected runtime"):
        runtime_from_wheel("9.9.9", data)


def test_wheel_rejects_a_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def wheel_url(version: str) -> tuple[str, str]:
        return "https://example.invalid/w.whl", "0" * 64

    async def download_file(url: str) -> bytes:
        return b"tampered"

    monkeypatch.setattr(runtime_module, "package_cache_dir", lambda _: tmp_path)
    monkeypatch.setattr(runtime_module, "wheel_url", wheel_url)
    monkeypatch.setattr(runtime_module, "download_file", download_file)

    with pytest.raises(ChecksumMismatchError):
        anyio.run(runtime_module.wheel, "9.9.9")
    assert not list(tmp_path.iterdir())


def test_wheel_checks_the_pinned_stable_digest_not_pypis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def wheel_url(version: str) -> tuple[str, str]:
        # PyPI's digest matches the bytes, but they are not the pinned wheel
        return "https://example.invalid/w.whl", sha256_checksum(b"x")

    async def download_file(url: str) -> bytes:
        return b"x"

    monkeypatch.setattr(runtime_module, "package_cache_dir", lambda _: tmp_path)
    monkeypatch.setattr(runtime_module, "wheel_url", wheel_url)
    monkeypatch.setattr(runtime_module, "download_file", download_file)

    with pytest.raises(ChecksumMismatchError):
        anyio.run(runtime_module.wheel, STABLE_VERSION)


def test_wheel_downloads_once_then_uses_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def wheel_url(version: str) -> tuple[str, str]:
        return "https://example.invalid/w.whl", sha256_checksum(b"w")

    async def download_file(url: str) -> bytes:
        calls.append(url)
        return b"w"

    monkeypatch.setattr(runtime_module, "package_cache_dir", lambda _: tmp_path)
    monkeypatch.setattr(runtime_module, "wheel_url", wheel_url)
    monkeypatch.setattr(runtime_module, "download_file", download_file)

    assert anyio.run(runtime_module.wheel, "9.9.9") == b"w"
    assert anyio.run(runtime_module.wheel, "9.9.9") == b"w"
    assert len(calls) == 1


# --- session files --------------------------------------------------------------


def test_config_routes_every_call_to_the_bridge_with_a_dummy_key() -> None:
    config = freehand_config(
        port=3301,
        model="model",
        workdir="/work",
        resolved_model=get_model("mockllm/model"),
    )
    assert config == {
        "model": "model",
        "provider": "openai-responses",
        "api_base": "http://localhost:3301/v1",
        "api_key_env": "OPENAI_API_KEY",
        "auth": "api_key",
        "stream": True,
        "prompt_cache_key": False,
        "stream_idle_timeout_ms": 86_400_000,
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "unbounded_connection_retries": False,
        "workdir": "/work",
    }


def test_config_gives_the_meter_the_window_when_known() -> None:
    config = freehand_config(
        port=3301,
        model="claude-sonnet-4-6",
        workdir="/work",
        resolved_model=get_model("anthropic/claude-sonnet-4-6", api_key="x"),
    )
    assert config["context_window"] > 0
    # Inspect has no price for the model unless set_model_cost() gave one
    assert "pricing_per_token" not in config


def test_config_gives_the_meter_per_token_prices_when_known() -> None:
    set_model_info(
        "mockllm/priced",
        ModelInfo(
            cost=ModelCost(
                input=3, output=15, input_cache_write=3.75, input_cache_read=0.3
            )
        ),
    )
    config = freehand_config(
        port=3301,
        model="priced",
        workdir="/work",
        resolved_model=get_model("mockllm/priced"),
    )
    # Inspect prices are per million tokens; Freehand's are per token
    assert config["pricing_per_token"] == {
        "input": 3e-6,
        "cached_input": 0.3e-6,
        "cache_write": 3.75e-6,
        "output": 15e-6,
    }


def test_write_session_keeps_the_task_byte_for_byte_and_appends_the_system_prompt() -> (
    None
):
    sbox = FakeSandbox()
    runtime = FreehandRuntime(
        "9.9.9", {"src/agent.py": b"# agent", "prompt.md": b"Freehand prompt.\n"}
    )
    task = "Say \"hi\" and\nthen 'bye' $HOME `x`\n"
    anyio.run(
        lambda: write_session(
            sbox,  # type: ignore[arg-type]
            "agent",
            "/tmp/s",
            runtime,
            task=task,
            system_prompt="Answer concisely",
        )
    )
    assert sbox.files["/tmp/s/task.md"] == task.encode()
    assert sbox.files["/tmp/s/prompt.md"] == b"Freehand prompt.\n\nAnswer concisely\n"
    assert sbox.files["/tmp/s/src/agent.py"] == b"# agent"
    assert sbox.users == {"agent"}


def test_write_session_leaves_the_prompt_alone_without_a_system_prompt() -> None:
    sbox = FakeSandbox()
    runtime = FreehandRuntime("9.9.9", {"prompt.md": b"Freehand prompt.\n"})
    anyio.run(
        lambda: write_session(
            sbox,  # type: ignore[arg-type]
            None,
            "/tmp/s",
            runtime,
            task="t",
            system_prompt="",
        )
    )
    assert sbox.files["/tmp/s/prompt.md"] == b"Freehand prompt.\n"


def test_append_user_message_adds_one_user_item() -> None:
    sbox = FakeSandbox()
    existing = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "t"}],
        },
        {"type": "message", "role": "developer", "content": []},
    ]
    sbox.files["/tmp/s/transcript.json"] = json.dumps({"items": existing}).encode()
    anyio.run(
        lambda: append_user_message(sbox, "agent", "/tmp/s", 'next "turn"')  # type: ignore[arg-type]
    )
    # the session directory is private to the user that created it
    assert sbox.users == {"agent"}
    items = json.loads(sbox.files["/tmp/s/transcript.json"])["items"]
    assert items[:2] == existing
    assert items[2:] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": 'next "turn"'}],
        }
    ]


# --- classification -------------------------------------------------------------


def classify(messages: list[ChatMessage], tools: list[ToolInfo]) -> str:
    return freehand_classifier(Mock(spec=Model), messages, tools).kind


def test_classifier_summarizer_request_is_utility() -> None:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content=SUMMARIZER),
        ChatMessageUser(content="<conversation>...</conversation>"),
    ]
    assert classify(messages, []) == "utility"


def test_classifier_turn_is_root() -> None:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content="You are a coding agent."),
        ChatMessageUser(content="fix the test"),
    ]
    assert classify(messages, [BASH]) == "root"


def test_classifier_task_quoting_the_summarizer_prompt_is_root() -> None:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content="You are a coding agent."),
        ChatMessageUser(content=SUMMARIZER),
    ]
    assert classify(messages, [BASH]) == "root"
    assert classify(messages, []) == "root"


def test_classifier_tool_output_quoting_the_summarizer_prompt_is_root() -> None:
    messages: list[ChatMessage] = [
        ChatMessageSystem(content="You are a coding agent."),
        ChatMessageUser(content="grep the source"),
        ChatMessageTool(content=SUMMARIZER, tool_call_id="c1", function="bash"),
    ]
    assert classify(messages, [BASH]) == "root"


def test_classifier_needs_the_summarizer_prompt_as_the_system_prompt() -> None:
    # a conversation opening with a user message that quotes the summarizer
    # prompt, followed by one of freehand's harness notes (a system message)
    messages: list[ChatMessage] = [
        ChatMessageUser(content=SUMMARIZER),
        ChatMessageSystem(content="[harness] turn 1 | context 10 tokens"),
    ]
    assert classify(messages, []) == "root"


def test_classifier_summarizer_prompt_with_tools_is_root() -> None:
    # a caller's system_prompt can't make a turn (which always has bash) utility
    messages: list[ChatMessage] = [ChatMessageSystem(content=SUMMARIZER)]
    assert classify(messages, [BASH]) == "root"


async def test_user_filter_sees_the_classification() -> None:
    seen: list[AgentBridgeContext | None] = []

    async def user_filter(
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | GenerateInput | None:
        seen.append(current_agent_bridge_context())
        return None

    wrapped = build_freehand_filter(user_filter)
    cases: list[tuple[list[ChatMessage], list[ToolInfo]]] = [
        ([ChatMessageSystem(content="prompt"), ChatMessageUser(content="t")], [BASH]),
        ([ChatMessageSystem(content=SUMMARIZER), ChatMessageUser(content="c")], []),
    ]
    for messages, tools in cases:
        with bridged_request_scope("inspect"):
            await wrapped(
                get_model("mockllm/model"), messages, tools, None, GenerateConfig()
            )
    assert seen == [AgentBridgeContext("root"), AgentBridgeContext("utility")]


# --- drift ----------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("version", [STABLE_VERSION, "latest"])
def test_live_wheel_runtime_and_summarizer_prompt(version: str) -> None:
    """Drift check: the wheel still ships the runtime and the summarizer prompt.

    The agent copies freehand/runtime/ and prompt.md out of the wheel, and
    freehand_classifier keys on the summarizer's system prompt in
    runtime/compaction.py. "latest" picks up new releases without review.
    """

    async def fetch() -> tuple[str, bytes]:
        resolved = (
            await runtime_module.latest_version() if version == "latest" else version
        )
        return resolved, await runtime_module.wheel(resolved)

    resolved, data = anyio.run(fetch)

    if resolved == STABLE_VERSION:
        assert sha256_checksum(data) == STABLE_SHA256
    runtime = runtime_from_wheel(resolved, data)
    compaction = runtime.files["src/compaction.py"].decode()
    assert f'SYSTEM = ("{SUMMARIZER_PROMPT_PREFIX}' in compaction, (
        f"freehand-ai {resolved}'s summarizer prompt no longer starts with "
        "SUMMARIZER_PROMPT_PREFIX; re-derive it from runtime/compaction.py."
    )

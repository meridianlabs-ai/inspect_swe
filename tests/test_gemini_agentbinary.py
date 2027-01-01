"""Unit tests for gemini cli version selection in the sandbox."""

from contextlib import ExitStack
from functools import partial
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest
from inspect_ai.util import ExecResult, SandboxEnvironment, Store
from inspect_ai.util._store import init_subtask_store
from inspect_swe._gemini_cli import agentbinary
from inspect_swe._util.sandbox import SANDBOX_INSTALL_DIR

SANDBOX_GEMINI = "/usr/local/bin/gemini"


async def test_version_probe_keeps_registry_files_out_of_the_user_profile() -> None:
    sandbox = AsyncMock(spec=SandboxEnvironment)
    sandbox.exec.side_effect = [
        ExecResult(True, 0, "", ""),
        ExecResult(True, 0, "0.74.1\n", ""),
    ]
    binary = await agentbinary.ensure_gemini_cli_installed(
        sandbox, "/opt/node/bin/node", "0.74.1", "linux-x64", "agent"
    )
    sandbox.exec.assert_awaited_with(
        cmd=[binary, "--version"],
        user="agent",
        env={
            "HOME": SANDBOX_INSTALL_DIR,
            "GEMINI_CLI_HOME": SANDBOX_INSTALL_DIR,
            "PATH": "/opt/node/bin:/usr/local/bin:/usr/bin:/bin",
        },
    )


@pytest.mark.parametrize("version", ["0.24.0", "0.25.0"])
async def test_gemini_requires_launch_home_support_before_install(version: str) -> None:
    sandbox = AsyncMock(spec=SandboxEnvironment)
    with patch.object(
        agentbinary, "ensure_gemini_cli_installed", return_value="/bin/gemini"
    ) as install:
        setup = agentbinary.ensure_gemini_cli_setup(
            sandbox,
            version,
            None,
            runtime=("linux-x64", "/bin/node"),
            require_cli_home=True,
        )
        if version == "0.24.0":
            with pytest.raises(RuntimeError, match="Gemini CLI >= 0.25.0.*0.24.0"):
                await setup
            install.assert_not_awaited()
        else:
            assert await setup == ("/bin/gemini", "/bin/node")


@pytest.mark.parametrize("version", ["0.24.0", "0.25.0", "unknown", ""])
async def test_gemini_checks_the_sandbox_binary_once_per_store(version: str) -> None:
    init_subtask_store(Store())
    sandbox = AsyncMock(spec=SandboxEnvironment)
    found = ExecResult(True, 0, SANDBOX_GEMINI, "")
    sandbox.exec.side_effect = [found, ExecResult(True, 0, version, ""), found]

    async def setup() -> tuple[str, str]:
        return await agentbinary.ensure_gemini_cli_setup(
            sandbox,
            "sandbox",
            "agent",
            runtime=("linux-x64", "/bin/node"),
            require_cli_home=True,
            home="/home/agent",
        )

    with patch.object(agentbinary, "trace"):
        if version == "0.25.0":
            assert await setup() == (SANDBOX_GEMINI, "/bin/node")
            assert await setup() == (SANDBOX_GEMINI, "/bin/node")
        else:
            with pytest.raises(RuntimeError, match="Gemini CLI >= 0.25.0") as error:
                await setup()
            assert f"(found {version or 'unknown'})" in str(error.value)
    probe = sandbox.exec.await_args_list[1]
    assert probe.kwargs["cmd"] == [SANDBOX_GEMINI, "--version"]
    assert probe.kwargs["user"] == "agent"
    assert probe.kwargs["env"] == {
        "HOME": "/home/agent",
        "GEMINI_CLI_HOME": SANDBOX_INSTALL_DIR,
        "PATH": "/bin:/usr/local/bin:/usr/bin:/bin",
    }


class _FakeSandbox:
    """exec() answers `which gemini` per `has_gemini`; everything else fails."""

    def __init__(self, has_gemini: bool) -> None:
        self.has_gemini = has_gemini

    async def exec(self, cmd: list[str], **kwargs: object) -> ExecResult[str]:
        if cmd[-1] == "which gemini" and self.has_gemini:
            return ExecResult(True, 0, f"{SANDBOX_GEMINI}\n", "")
        return ExecResult(False, 1, "", "")


def _setup(
    version: str,
    sandbox: _FakeSandbox,
    ensure_node_available: AsyncMock,
    create_npm_bundle: MagicMock,
) -> tuple[str, str]:
    """Run ensure_gemini_cli_setup with node setup and downloads mocked out."""
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(agentbinary, "trace", lambda msg: None, create=True)
        )
        stack.enter_context(
            patch.object(
                agentbinary,
                "detect_sandbox_platform",
                AsyncMock(return_value="linux-x64"),
            )
        )
        stack.enter_context(
            patch.object(agentbinary, "ensure_node_available", ensure_node_available)
        )
        stack.enter_context(
            patch.object(
                agentbinary,
                "cached_version_resolution",
                AsyncMock(return_value="9.9.9"),
            )
        )
        stack.enter_context(
            patch.object(agentbinary, "create_npm_bundle", create_npm_bundle)
        )
        stack.enter_context(
            patch.object(
                agentbinary,
                "install_npm_bundle",
                AsyncMock(return_value="/installed/gemini"),
            )
        )
        return anyio.run(
            partial(
                agentbinary.ensure_gemini_cli_setup,
                cast(SandboxEnvironment, sandbox),
                version,
                None,
            )
        )


async def test_gemini_reuses_the_runtime_from_the_journal_lookup() -> None:
    sandbox = cast(SandboxEnvironment, _FakeSandbox(has_gemini=True))
    with (
        patch.object(agentbinary, "ensure_node_available") as install,
        patch.object(agentbinary, "trace"),
    ):
        result = await agentbinary.ensure_gemini_cli_setup(
            sandbox, "auto", None, runtime=("linux-x64", "/installed/node")
        )
    assert result == (SANDBOX_GEMINI, "/installed/node")
    install.assert_not_awaited()


@pytest.mark.parametrize("version", ["auto", "sandbox"])
def test_gemini_uses_sandbox_binary(version: str) -> None:
    create_npm_bundle = MagicMock(return_value=b"bundle")
    gemini_binary, node_binary = _setup(
        version,
        _FakeSandbox(has_gemini=True),
        AsyncMock(return_value="/usr/bin/node"),
        create_npm_bundle,
    )
    assert gemini_binary == SANDBOX_GEMINI
    assert node_binary == "/usr/bin/node"
    create_npm_bundle.assert_not_called()


def test_gemini_sandbox_version_missing_raises() -> None:
    ensure_node_available = AsyncMock(return_value="/usr/bin/node")
    create_npm_bundle = MagicMock(return_value=b"bundle")
    with pytest.raises(RuntimeError, match="unable to locate gemini cli in sandbox"):
        _setup(
            "sandbox",
            _FakeSandbox(has_gemini=False),
            ensure_node_available,
            create_npm_bundle,
        )
    # fails before setting up node or building a bundle
    ensure_node_available.assert_not_awaited()
    create_npm_bundle.assert_not_called()

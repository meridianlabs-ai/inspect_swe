import posixpath
from typing import Literal

import anyio
from inspect_ai.util import SandboxEnvironment, concurrency, store

from .._util.node import (
    _parse_npm_version,
    create_npm_bundle,
    ensure_node_available,
    install_npm_bundle,
    resolve_npm_package_version,
)
from .._util.sandbox import (
    SANDBOX_INSTALL_DIR,
    SandboxPlatform,
    bash_command,
    detect_sandbox_platform,
)
from .._util.trace import trace
from .._util.versioncache import cached_version_resolution

_GEMINI_CLI_PACKAGE = "@google/gemini-cli"


async def ensure_gemini_runtime(
    sandbox: SandboxEnvironment, user: str | None
) -> tuple[SandboxPlatform, str]:
    platform = await detect_sandbox_platform(sandbox)
    return platform, await ensure_node_available(sandbox, platform, user)


async def ensure_gemini_cli_setup(
    sandbox: SandboxEnvironment,
    version: Literal["auto", "sandbox", "stable", "latest"] | str,
    user: str | None,
    *,
    runtime: tuple[SandboxPlatform, str] | None = None,
    require_cli_home: bool = False,
    home: str | None = None,
) -> tuple[str, str]:
    """Install node and gemini-cli in the sandbox.

    Returns (gemini_binary, node_binary) paths.
    """
    # look in the sandbox first if we need to (before any node setup, so
    # "sandbox" fails fast when there is no gemini)
    sandbox_gemini: str | None = None
    if version == "auto" or version == "sandbox":
        result = await sandbox.exec(bash_command("which gemini"), user=user)
        if result.success:
            sandbox_gemini = result.stdout.strip()
        elif version == "sandbox":
            raise RuntimeError("unable to locate gemini cli in sandbox")

    platform, node_binary = runtime or await ensure_gemini_runtime(sandbox, user)

    if sandbox_gemini is not None:
        if require_cli_home:
            key = f"gemini_cli_home_supported_{sandbox_gemini}"
            if not store().get(key):
                installed = await _installed_version(
                    sandbox, node_binary, sandbox_gemini, user, home=home
                )
                _check_cli_home_version(installed)
                store().set(key, True)
        trace(f"Using gemini cli installed in sandbox: {sandbox_gemini}")
        return sandbox_gemini, node_binary

    gemini_version = await resolve_gemini_version(version)
    if require_cli_home:
        _check_cli_home_version(gemini_version)
    gemini_binary = await ensure_gemini_cli_installed(
        sandbox, node_binary, gemini_version, platform, user
    )
    return gemini_binary, node_binary


def _check_cli_home_version(version: str) -> None:
    installed = _parse_npm_version(version.removeprefix("v"))
    if installed is None or installed < (0, 25, 0):
        raise RuntimeError(
            f"Gemini CLI >= 0.25.0 is required (found {version or 'unknown'}). "
            "Pass version='latest' to gemini_cli()."
        )


async def _installed_version(
    sandbox: SandboxEnvironment,
    node: str,
    binary: str,
    user: str | None,
    *,
    home: str | None = None,
) -> str:
    # Run shell wrappers directly. Version managers such as mise use HOME to
    # find the CLI, while GEMINI_CLI_HOME keeps registry writes out of the profile.
    result = await sandbox.exec(
        cmd=[binary, "--version"],
        env={
            "HOME": home or SANDBOX_INSTALL_DIR,
            "GEMINI_CLI_HOME": SANDBOX_INSTALL_DIR,
            "PATH": f"{posixpath.dirname(node)}:/usr/local/bin:/usr/bin:/bin",
        },
        user=user,
    )
    return result.stdout.strip() if result.success else ""


async def resolve_gemini_version(
    version: Literal["auto", "sandbox", "stable", "latest"] | str,
) -> str:
    """Resolve version string to an actual semver version.

    The aliases resolve to the newest release past the npm release cooldown
    (see ``resolve_npm_package_version``).
    """
    if version in ["auto", "sandbox", "stable", "latest"]:
        # cached so concurrent samples don't each query the registry — all
        # four aliases resolve to the same release
        return await cached_version_resolution("gemini-cli", _fetch_latest_version)

    return version


async def _fetch_latest_version() -> str:
    return await anyio.to_thread.run_sync(
        resolve_npm_package_version, _GEMINI_CLI_PACKAGE
    )


async def ensure_gemini_cli_installed(
    sandbox: SandboxEnvironment,
    node_path: str,
    version: str,
    platform: SandboxPlatform,
    user: str | None = None,
) -> str:
    """Install Gemini CLI via npm and return path to the gemini binary.

    This installs the full @google/gemini-cli package including all policy files,
    ensuring YOLO mode and other features work correctly.
    """
    gemini_install_dir = f"{SANDBOX_INSTALL_DIR}/gemini-cli"
    gemini_binary = f"{gemini_install_dir}/node_modules/.bin/gemini"

    result = await sandbox.exec(
        bash_command(f"test -x {gemini_binary}"),
        user=user,
    )
    if result.success:
        installed_version = await _installed_version(
            sandbox, node_path, gemini_binary, user
        )
        if installed_version == version:
            return gemini_binary

    async with concurrency("gemini-cli-install", 1, visible=False):
        bundle_data = create_npm_bundle(
            package=_GEMINI_CLI_PACKAGE,
            version=version,
            platform=platform,
            cache_name="gemini-cli-bundles",
        )
        return await install_npm_bundle(
            sandbox=sandbox,
            bundle_data=bundle_data,
            install_dir=gemini_install_dir,
            binary_name="gemini",
            user=user,
        )

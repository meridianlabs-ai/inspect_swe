import re
from logging import getLogger
from pathlib import Path

import httpx
from typing_extensions import Literal

from .._util.agentbinary import AgentBinarySource, AgentBinaryVersion
from .._util.appdirs import package_cache_dir
from .._util.download import download_text_file
from .._util.sandbox import SandboxPlatform

logger = getLogger(__name__)

# Grok Build publishes one self-contained "agent-host" binary per platform, a
# plain-text version pointer, and a `<object>.sha256` file beside each object.
# The second host is the bucket the vendor's installer falls back to.
GROK_BUILD_DIST_URLS = (
    "https://x.ai/cli/unified",
    "https://storage.googleapis.com/grok-build-public-artifacts/cli/unified",
)

_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def grok_build_binary_source() -> AgentBinarySource:
    cached_binary_dir = package_cache_dir("grok-build-downloads")

    async def resolve_version(
        version: Literal["stable", "latest"] | str, platform: SandboxPlatform
    ) -> AgentBinaryVersion:
        grok_platform = _platform_to_grok_platform(platform)
        if version not in ["stable", "latest"]:
            check_grok_version(version)

        # Take the version, checksum and binary from the same host, so a mirror
        # that lags behind can't pair one release's checksum with another's bytes.
        for index, base_url in enumerate(GROK_BUILD_DIST_URLS):
            try:
                return await _resolve_from(base_url, version, grok_platform)
            # a blocked request can also be answered with a web page and status
            # 200, which then isn't a version or a checksum
            except (httpx.HTTPError, ValueError, RuntimeError) as ex:
                if index == len(GROK_BUILD_DIST_URLS) - 1:
                    raise RuntimeError(
                        f"Unable to resolve Grok Build version '{version}' for "
                        f"{platform}: {ex}"
                    ) from ex
                logger.warning(
                    f"Grok Build download host {base_url} failed ({ex}); "
                    f"trying {GROK_BUILD_DIST_URLS[index + 1]}"
                )
        raise RuntimeError("unreachable")  # satisfies type checker

    def cached_binary_path(version: str, platform: SandboxPlatform) -> Path:
        return cached_binary_dir / f"grok-build-{version}-{platform}"

    def list_cached_binaries() -> list[Path]:
        return list(cached_binary_dir.glob("grok-build-*"))

    return AgentBinarySource(
        agent="grok build",
        binary="grok",
        resolve_version=resolve_version,
        cached_binary_path=cached_binary_path,
        list_cached_binaries=list_cached_binaries,
        post_download=None,
        post_install=None,
    )


def check_grok_version(version: str) -> None:
    """Raise unless `version` is a Grok Build release this agent can drive.

    The 1.x CLI is a different program with its own flags and config.
    """
    if not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid Grok Build version: '{version}'")
    if int(version.split(".")[0]) < 2:
        raise ValueError(
            f"Grok Build {version} is not supported: grok_build() requires 2.0.0 "
            "or later."
        )


async def _resolve_from(
    base_url: str, version: str, grok_platform: str
) -> AgentBinaryVersion:
    if version in ["stable", "latest"]:
        version = (await download_text_file(f"{base_url}/latest")).strip()
        check_grok_version(version)
    artifact = f"agent-host-{version}-{grok_platform}"
    download_url = f"{base_url}/{artifact}"
    checksum = _parse_checksum(
        await download_text_file(f"{download_url}.sha256"), artifact
    )
    return AgentBinaryVersion(version, checksum, download_url)


def _parse_checksum(text: str, artifact: str) -> str:
    """The digest from a `<sha256>  <artifact>` checksum file."""
    fields = text.split()
    if (
        not fields
        or not _SHA256_RE.fullmatch(fields[0])
        or (len(fields) > 1 and fields[1].lstrip("*") != artifact)
    ):
        raise RuntimeError(f"Unexpected Grok Build checksum file for {artifact}")
    return fields[0]


def _platform_to_grok_platform(platform: SandboxPlatform) -> str:
    # The vendor publishes no musl build. The binary itself is static and starts
    # on Alpine, but the Node runtime it unpacks needs glibc 2.28 or later, so a
    # session fails there. Raise at resolution time instead.
    match platform:
        case "linux-x64":
            return "linux-x86_64"
        case "linux-arm64":
            return "linux-aarch64"
        case _:
            raise RuntimeError(
                "Grok Build publishes glibc-only linux builds; no binary is "
                f"available for {platform}."
            )

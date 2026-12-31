import hashlib
from functools import partial
from pathlib import Path

import anyio
import httpx
import pytest
from inspect_swe import resolve_agent_version
from inspect_swe._grok_build import agentbinary
from inspect_swe._grok_build.agentbinary import (
    GROK_BUILD_DIST_URLS,
    check_grok_version,
    grok_build_binary_source,
)
from inspect_swe._util import agentbinary as shared_agentbinary
from inspect_swe._util.agentbinary import (
    AgentBinaryVersion,
    download_agent_binary_async,
)
from inspect_swe._util.checksum import ChecksumMismatchError
from inspect_swe._util.sandbox import SandboxPlatform

PRIMARY, FALLBACK = GROK_BUILD_DIST_URLS
DIGEST = "ab" * 32


def _serve(monkeypatch: pytest.MonkeyPatch, files: dict[str, str | int]) -> list[str]:
    """Serve `files` (text, or an HTTP error status) and record requested URLs."""
    requested: list[str] = []

    async def download_text_file(url: str) -> str:
        requested.append(url)
        content = files.get(url, 404)
        if isinstance(content, int):
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError(
                f"HTTP {content}",
                request=request,
                response=httpx.Response(content, request=request),
            )
        return content

    monkeypatch.setattr(agentbinary, "download_text_file", download_text_file)
    return requested


def _resolve(
    version: str, platform: SandboxPlatform = "linux-x64"
) -> AgentBinaryVersion:
    source = grok_build_binary_source()
    return anyio.run(partial(source.resolve_version, version, platform))


@pytest.mark.parametrize("version", ["stable", "latest"])
@pytest.mark.parametrize(
    ("platform", "suffix"),
    [("linux-x64", "linux-x86_64"), ("linux-arm64", "linux-aarch64")],
)
def test_resolves_the_version_pointer(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    platform: SandboxPlatform,
    suffix: str,
) -> None:
    artifact = f"agent-host-2.0.31-{suffix}"
    requested = _serve(
        monkeypatch,
        {
            f"{PRIMARY}/latest": "2.0.31\n",
            f"{PRIMARY}/{artifact}.sha256": f"{DIGEST}  {artifact}\n",
        },
    )
    assert _resolve(version, platform) == AgentBinaryVersion(
        "2.0.31", DIGEST, f"{PRIMARY}/{artifact}"
    )
    assert requested == [f"{PRIMARY}/latest", f"{PRIMARY}/{artifact}.sha256"]


def test_explicit_version_skips_the_version_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checksum_url = f"{PRIMARY}/agent-host-2.0.30-linux-x86_64.sha256"
    requested = _serve(monkeypatch, {checksum_url: DIGEST})
    assert _resolve("2.0.30").version == "2.0.30"
    assert requested == [checksum_url]


@pytest.mark.parametrize("pointer_works", [False, True])
def test_fallback_host_serves_everything(
    monkeypatch: pytest.MonkeyPatch, pointer_works: bool
) -> None:
    """A half-working primary must not contribute its version to the fallback's files."""
    artifact = "agent-host-2.0.30-linux-x86_64"
    _serve(
        monkeypatch,
        {
            f"{PRIMARY}/latest": "2.0.31" if pointer_works else 503,
            f"{FALLBACK}/latest": "2.0.30",
            f"{FALLBACK}/{artifact}.sha256": f"{DIGEST}  {artifact}",
        },
    )
    assert _resolve("stable") == AgentBinaryVersion(
        "2.0.30", DIGEST, f"{FALLBACK}/{artifact}"
    )


@pytest.mark.parametrize("blocked", ["latest", "checksum"])
def test_fallback_host_is_used_when_the_primary_serves_a_web_page(
    monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    artifact = "agent-host-2.0.31-linux-x86_64"
    page = "<!doctype html><title>Just a moment...</title>"
    _serve(
        monkeypatch,
        {
            f"{PRIMARY}/latest": page if blocked == "latest" else "2.0.31",
            f"{PRIMARY}/{artifact}.sha256": page,
            f"{FALLBACK}/latest": "2.0.31",
            f"{FALLBACK}/{artifact}.sha256": f"{DIGEST}  {artifact}",
        },
    )
    assert _resolve("stable").download_url == f"{FALLBACK}/{artifact}"


def test_both_hosts_failing_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, {})
    with pytest.raises(RuntimeError, match="Unable to resolve Grok Build version"):
        _resolve("2.9.9")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<html>blocked</html>",
        "abc123  agent-host-2.0.31-linux-x86_64",
        f"{DIGEST}  agent-host-2.0.31-linux-aarch64",
    ],
)
def test_unexpected_checksum_file_is_an_error(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    checksum_file = "agent-host-2.0.31-linux-x86_64.sha256"
    _serve(monkeypatch, {f"{url}/{checksum_file}": text for url in (PRIMARY, FALLBACK)})
    with pytest.raises(RuntimeError, match="Unexpected Grok Build checksum file"):
        _resolve("2.0.31")


def test_version_pointer_must_be_a_version(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch, {f"{url}/latest": "<!doctype html>" for url in (PRIMARY, FALLBACK)}
    )
    with pytest.raises(RuntimeError, match="Invalid Grok Build version"):
        _resolve("stable")


@pytest.mark.parametrize("version", ["1.9.4", "0.1.0"])
def test_rejects_the_1x_cli(version: str) -> None:
    with pytest.raises(ValueError, match="requires 2.0.0"):
        check_grok_version(version)


@pytest.mark.parametrize("version", ["2.0", "v2.0.31", "2.0.31/../x", "2.0.31\n", ""])
def test_rejects_malformed_versions(version: str) -> None:
    with pytest.raises(ValueError, match="Invalid Grok Build version"):
        check_grok_version(version)


@pytest.mark.parametrize("version", ["2.0.0", "2.0.31", "3.1.0", "2.1.0-beta.1"])
def test_accepts_2x_and_later(version: str) -> None:
    check_grok_version(version)


@pytest.mark.parametrize("platform", ["linux-x64-musl", "linux-arm64-musl"])
def test_rejects_musl(
    monkeypatch: pytest.MonkeyPatch, platform: SandboxPlatform
) -> None:
    requested = _serve(monkeypatch, {})
    with pytest.raises(RuntimeError, match="glibc-only"):
        _resolve("stable", platform)
    assert requested == []


def test_source_identity_and_cache_path() -> None:
    source = grok_build_binary_source()
    assert (source.agent, source.binary) == ("grok build", "grok")
    path = source.cached_binary_path("2.0.31", "linux-arm64")
    assert path.name == "grok-build-2.0.31-linux-arm64"


def test_download_is_cached_only_when_the_checksum_matches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = b"grok-binary"
    artifact = "agent-host-2.0.31-linux-x86_64"
    checksum_url = f"{PRIMARY}/{artifact}.sha256"
    fetched: list[str] = []

    async def download_file(url: str) -> bytes:
        fetched.append(url)
        return binary

    monkeypatch.setattr(shared_agentbinary, "download_file", download_file)
    monkeypatch.setattr(shared_agentbinary, "_resolved_versions", {})
    monkeypatch.setattr(agentbinary, "package_cache_dir", lambda name: tmp_path)

    def download() -> bytes:
        return anyio.run(
            download_agent_binary_async,
            grok_build_binary_source(),
            "2.0.31",
            "linux-x64",
            lambda message: None,
        ).data

    _serve(monkeypatch, {checksum_url: DIGEST})
    with pytest.raises(ChecksumMismatchError):
        download()
    assert list(tmp_path.iterdir()) == []

    # versions resolve once per process
    shared_agentbinary._resolved_versions.clear()
    _serve(monkeypatch, {checksum_url: hashlib.sha256(binary).hexdigest()})
    assert download() == binary
    assert download() == binary
    assert fetched == [f"{PRIMARY}/{artifact}"] * 2
    assert [path.name for path in tmp_path.iterdir()] == ["grok-build-2.0.31-linux-x64"]


@pytest.mark.parametrize("version", ["auto", "sandbox", "2.0.31"])
def test_resolve_agent_version_passes_through(version: str) -> None:
    assert resolve_agent_version("grok_build", version) == version


@pytest.mark.slow
def test_live_release_resolves_on_both_hosts() -> None:
    for base_url in GROK_BUILD_DIST_URLS:
        for platform in ("linux-x86_64", "linux-aarch64"):
            resolved = anyio.run(
                partial(agentbinary._resolve_from, base_url, "stable", platform)
            )
            assert resolved.download_url.startswith(base_url)
            assert len(resolved.expected_checksum) == 64

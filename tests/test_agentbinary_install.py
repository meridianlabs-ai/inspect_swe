"""Unit tests for package-archive installs in the agent binary machinery."""

import hashlib
import io
import logging
import os
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, patch

import anyio
import pytest
from inspect_ai.util import SandboxEnvironment
from inspect_swe._util import agentbinary
from inspect_swe._util.agentbinary import (
    AgentBinarySource,
    AgentBinaryVersion,
    download_agent_binary_async,
    ensure_agent_binary_installed,
)
from inspect_swe._util.checksum import ChecksumMismatchError
from inspect_swe._util.sandbox import SANDBOX_INSTALL_DIR


@pytest.fixture(autouse=True)
def _clear_agentbinary_caches() -> Iterator[None]:
    """Isolate module-level resolution and checksum caches between tests."""
    agentbinary._resolved_versions.clear()
    agentbinary._failed_resolutions.clear()
    agentbinary._artifact_checksums.clear()
    yield
    agentbinary._resolved_versions.clear()
    agentbinary._failed_resolutions.clear()
    agentbinary._artifact_checksums.clear()


def _package_source(
    tmp_path: Path, resolved: AgentBinaryVersion | None = None
) -> AgentBinarySource:
    async def resolve_version(version: str, platform: str) -> AgentBinaryVersion:
        assert resolved is not None
        return resolved

    return AgentBinarySource(
        agent="codex cli",
        binary="codex",
        resolve_version=resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"codex-{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=None,
        post_install=None,
        package_entrypoint="bin/codex",
        cached_package_path=lambda v, p: tmp_path / f"codex-package-{v}-{p}.tar.gz",
    )


class _FakeSandbox:
    """Records write_file calls; exec returns canned results by command."""

    def __init__(self, installed: bool = False) -> None:
        self.installed = installed
        self.written: list[str] = []

    async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
        script = cmd[-1]
        if script.startswith("test -x"):
            return SimpleNamespace(success=self.installed, stdout="", stderr="")
        return SimpleNamespace(success=True, stdout="", stderr="")

    async def write_file(self, path: str, data: bytes) -> None:
        self.written.append(path)


def test_package_install_extracts_in_sandbox(tmp_path: Path) -> None:
    source = _package_source(tmp_path)
    assert source.cached_package_path is not None
    cache = source.cached_package_path("9.9.9", "linux-arm64")
    cache.write_bytes(b"tarball-bytes")

    sandbox = _FakeSandbox(installed=False)
    execs: list[str] = []

    async def record_exec(sb: object, cmd: str, user: str | None = None) -> str:
        execs.append(cmd)
        return ""

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", record_exec),
    ):
        binary_path = anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.9",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    install_dir = f"{SANDBOX_INSTALL_DIR}/codex-9.9.9-linux-arm64"
    assert binary_path == f"{install_dir}/bin/codex"
    assert sandbox.written == [f"{install_dir}.tar.gz"]
    assert any("tar -xzf" in cmd and install_dir in cmd for cmd in execs)


def test_package_install_converts_archive_before_writing(tmp_path: Path) -> None:
    source = _package_source(tmp_path)
    source.package_to_tar_gz = lambda data: b"converted:" + data
    assert source.cached_package_path is not None
    cache = source.cached_package_path("9.9.9", "linux-arm64")
    cache.write_bytes(b"wheel-bytes")

    written: dict[str, bytes] = {}

    class _CapturingSandbox(_FakeSandbox):
        async def write_file(self, path: str, data: bytes) -> None:
            written[path] = data

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.9",
            None,
            cast(SandboxEnvironment, _CapturingSandbox(installed=False)),
        )

    install_dir = f"{SANDBOX_INSTALL_DIR}/codex-9.9.9-linux-arm64"
    assert written == {f"{install_dir}.tar.gz": b"converted:wheel-bytes"}
    # the cache keeps the verbatim (checksum-verifiable) upstream artifact
    assert cache.read_bytes() == b"wheel-bytes"


def test_package_install_skips_when_already_installed(tmp_path: Path) -> None:
    source = _package_source(tmp_path)
    assert source.cached_package_path is not None
    source.cached_package_path("9.9.9", "linux-arm64").write_bytes(b"tarball-bytes")

    sandbox = _FakeSandbox(installed=True)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
    ):
        binary_path = anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.9",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert binary_path.endswith("/bin/codex")
    assert sandbox.written == []


def test_download_caches_package_archive_verbatim(tmp_path: Path) -> None:
    data = b"package-tarball-bytes"
    resolved = AgentBinaryVersion(
        "9.9.8",
        hashlib.sha256(data).hexdigest(),
        "https://example.com/pkg.tar.gz",
        True,
    )
    source = _package_source(tmp_path, resolved)

    with patch.object(agentbinary, "download_file", AsyncMock(return_value=data)):
        result = anyio.run(download_agent_binary_async, source, "9.9.8", "linux-arm64")

    assert result.data == data
    assert result.resolved.package is True
    assert result.from_cache is False
    assert source.cached_package_path is not None
    cache = source.cached_package_path("9.9.8", "linux-arm64")
    assert cache.read_bytes() == data

    # second call verifies the checksum against the verbatim cache (no download)
    with patch.object(
        agentbinary,
        "download_file",
        AsyncMock(side_effect=AssertionError("should not download")),
    ):
        result = anyio.run(download_agent_binary_async, source, "9.9.8", "linux-arm64")
    assert result.data == data
    assert result.from_cache is True


def test_package_without_entrypoint_raises(tmp_path: Path) -> None:
    source = _package_source(tmp_path)
    source.package_entrypoint = None
    assert source.cached_package_path is not None
    source.cached_package_path("9.9.9", "linux-arm64").write_bytes(b"tarball-bytes")

    sandbox = _FakeSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
        pytest.raises(RuntimeError, match="package_entrypoint"),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.9",
            None,
            cast(SandboxEnvironment, sandbox),
        )


def test_stale_single_binary_cache_still_installs_package(tmp_path: Path) -> None:
    # a pinned version cached as a single binary by an older inspect_swe must
    # not short-circuit resolution: the package is fetched, installed, and the
    # superseded cache entry removed
    data = b"package-tarball-bytes"
    resolved = AgentBinaryVersion(
        "9.9.7",
        hashlib.sha256(data).hexdigest(),
        "https://example.com/pkg.tar.gz",
        True,
    )
    source = _package_source(tmp_path, resolved)
    stale = source.cached_binary_path("9.9.7", "linux-arm64")
    stale.write_bytes(b"stale-single-binary")

    sandbox = _FakeSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
        patch.object(agentbinary, "download_file", AsyncMock(return_value=data)),
    ):
        binary_path = anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.7",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert binary_path.endswith("/bin/codex")
    assert sandbox.written == [f"{SANDBOX_INSTALL_DIR}/codex-9.9.7-linux-arm64.tar.gz"]
    assert source.cached_package_path is not None
    assert source.cached_package_path("9.9.7", "linux-arm64").read_bytes() == data
    assert not stale.exists()


def test_offline_pinned_version_falls_back_to_cached_binary(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # when resolution fails for a network/availability reason (offline) a
    # pinned version with a cached single binary still installs, without the
    # package -- and a loud warning names the unverified fallback
    source = _package_source(tmp_path)  # resolve_version raises (resolved=None)
    cache_path = source.cached_binary_path("9.9.6", "linux-arm64")
    cache_path.write_bytes(b"single-binary")

    sandbox = _FakeSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
        caplog.at_level(logging.WARNING, logger="inspect_swe._util.agentbinary"),
    ):
        binary_path = anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.6",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert binary_path == f"{SANDBOX_INSTALL_DIR}/codex-9.9.6-linux-arm64"
    assert len(sandbox.written) == 1
    assert sandbox.written[0].startswith(f"{binary_path}.tmp.")
    assert len(caplog.records) == 1
    warning = caplog.records[0].getMessage()
    assert "9.9.6" in warning
    assert str(cache_path) in warning
    assert "WITHOUT checksum" in warning


def test_checksum_mismatch_raises_without_cached_fallback(tmp_path: Path) -> None:
    # a checksum failure is an integrity failure, not a network/resolution
    # failure -- it must propagate rather than being treated like offline
    # unavailability and swallowed into the unverified-cache fallback
    resolved = AgentBinaryVersion(
        "9.9.3",
        hashlib.sha256(b"correct-bytes").hexdigest(),
        "https://example.com/codex.tar.gz",
        False,
    )
    source = _package_source(tmp_path, resolved)

    sandbox = _FakeSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
        patch.object(
            agentbinary, "download_file", AsyncMock(return_value=b"tampered-bytes")
        ),
        pytest.raises(ChecksumMismatchError),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.3",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert sandbox.written == []


def test_corrupted_package_download_does_not_fall_back_to_legacy_cache(
    tmp_path: Path,
) -> None:
    # regression: a package-capable source whose download fails checksum
    # verification (tampered/corrupted release asset) must not silently
    # install an untouched legacy single-binary cache left by an older
    # inspect_swe -- that cache lives at a different path than the package
    # cache, so it survives the failed download and must still not be used
    resolved = AgentBinaryVersion(
        "9.9.5",
        hashlib.sha256(b"correct-bytes").hexdigest(),
        "https://example.com/pkg.tar.gz",
        True,
    )
    source = _package_source(tmp_path, resolved)
    legacy = source.cached_binary_path("9.9.5", "linux-arm64")
    legacy.write_bytes(b"legacy-single-binary")

    sandbox = _FakeSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "sandbox_exec", AsyncMock(return_value="")),
        patch.object(
            agentbinary, "download_file", AsyncMock(return_value=b"tampered-bytes")
        ),
        pytest.raises(ChecksumMismatchError),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "9.9.5",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert sandbox.written == []
    assert legacy.read_bytes() == b"legacy-single-binary"


def test_concurrent_version_resolution_shares_one_request(tmp_path: Path) -> None:
    # a cold-start burst of concurrent installs for the same (binary,
    # version, platform) key shares one resolve_version call, not one each
    calls = 0

    async def resolve_version(version: str, platform: str) -> AgentBinaryVersion:
        nonlocal calls
        calls += 1
        # suspend so the other tasks reach the cache miss while this one is
        # still in flight
        await anyio.sleep(0.05)
        return AgentBinaryVersion("9.5.1", "checksum", "https://example.com/pkg.tar.gz")

    source = AgentBinarySource(
        agent="test agent",
        binary="test-agent-concurrent-ok",
        resolve_version=resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=None,
        post_install=None,
    )
    results: list[AgentBinaryVersion] = []

    async def run() -> None:
        async def one() -> None:
            results.append(
                await agentbinary.resolve_agent_binary_version(
                    source, "9.5.1", "linux-x64"
                )
            )

        async with anyio.create_task_group() as tg:
            for _ in range(10):
                tg.start_soon(one)

    anyio.run(run)
    assert calls == 1
    assert results == [results[0]] * 10
    assert results[0].version == "9.5.1"


def test_concurrent_version_resolution_failure_is_shared(tmp_path: Path) -> None:
    # callers queued behind a failing resolve_version share its exception —
    # a rate-limit cascade across queued samples produces one failed API
    # call, not one retry per queued sample
    calls = 0
    errors: list[Exception] = []

    async def failing_resolve_version(
        version: str, platform: str
    ) -> AgentBinaryVersion:
        nonlocal calls
        calls += 1
        await anyio.sleep(0.05)
        raise RuntimeError("403 rate limited")

    source = AgentBinarySource(
        agent="test agent",
        binary="test-agent-concurrent-fail",
        resolve_version=failing_resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=None,
        post_install=None,
    )

    async def run() -> None:
        async def one() -> None:
            try:
                await agentbinary.resolve_agent_binary_version(
                    source, "9.5.2", "linux-x64"
                )
            except RuntimeError as ex:
                errors.append(ex)

        async with anyio.create_task_group() as tg:
            for _ in range(10):
                tg.start_soon(one)

    anyio.run(run)
    assert calls == 1
    assert len(errors) == 10
    assert all(error is errors[0] for error in errors)

    # a genuinely later call (after the failure completed) retries rather
    # than replaying the stale failure forever — same (binary, version,
    # platform) key, a fresh source whose resolve_version now succeeds
    async def recovered_resolve_version(
        version: str, platform: str
    ) -> AgentBinaryVersion:
        return AgentBinaryVersion("9.5.2", "checksum", "https://example.com/pkg.tar.gz")

    retry_source = AgentBinarySource(
        agent="test agent",
        binary="test-agent-concurrent-fail",
        resolve_version=recovered_resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=None,
        post_install=None,
    )
    resolved = anyio.run(
        agentbinary.resolve_agent_binary_version, retry_source, "9.5.2", "linux-x64"
    )
    assert resolved.version == "9.5.2"


def _single_binary_source(tmp_path: Path, binary: str = "claude") -> AgentBinarySource:
    async def resolve_version(version: str, platform: str) -> AgentBinaryVersion:
        raise AssertionError("pinned binary should be read from cache")

    return AgentBinarySource(
        agent="claude code",
        binary=binary,
        resolve_version=resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"{binary}-{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=None,
        post_install=None,
    )


@pytest.mark.parametrize("installed", [True, False], ids=["reuse", "stage"])
def test_single_binary_install_probes_and_stages(
    tmp_path: Path, installed: bool
) -> None:
    payload = b"binary-bytes"
    source = _single_binary_source(tmp_path)
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(payload)

    calls: list[tuple[str, object]] = []

    class _ProbingSandbox(_FakeSandbox):
        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            calls.append((cmd[-1], kwargs.get("user")))
            return await super().exec(cmd, **kwargs)

    sandbox = _ProbingSandbox(installed=installed)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        binary_path = anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            "agent",
            cast(SandboxEnvironment, sandbox),
        )

    assert binary_path == f"{SANDBOX_INSTALL_DIR}/claude-2.1.332-linux-arm64"
    probe, user = calls[0]
    assert user == "agent"
    assert hashlib.sha256(payload).hexdigest() in probe
    if installed:
        assert sandbox.written == []
        assert len(calls) == 1
    else:
        (staged_path,) = sandbox.written
        assert staged_path.startswith(f"{binary_path}.tmp.")
        assert calls[1:] == [
            (
                f"chmod a+x {staged_path} && test ! -d {binary_path} && "
                f"mv -fT {staged_path} {binary_path}",
                "root",
            )
        ]


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
def test_single_binary_install_rehashes_replaced_cache_file(tmp_path: Path) -> None:
    first_payload = b"#!/bin/sh\necho first!!!\n"
    second_payload = b"#!/bin/sh\necho second!!\n"
    assert len(first_payload) == len(second_payload)
    source = _single_binary_source(tmp_path, "claude-cache-replace")
    cache_path = source.cached_binary_path("2.1.332", "linux-arm64")
    cache_path.write_bytes(first_payload)
    sandbox = _HostDirSandbox(tmp_path / "sandbox")

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )
        replacement = tmp_path / "replacement"
        replacement.write_bytes(second_payload)
        replacement.replace(cache_path)
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    target = sandbox.host_path(
        f"{SANDBOX_INSTALL_DIR}/claude-cache-replace-2.1.332-linux-arm64"
    )
    assert target.read_bytes() == second_payload
    assert len(sandbox.written) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX file identity")
@pytest.mark.parametrize("refill", [False, True], ids=["evict", "replace"])
def test_cache_change_during_read(tmp_path: Path, refill: bool) -> None:
    source = _single_binary_source(tmp_path, "cache-race")
    cache = source.cached_binary_path("2.1.332", "linux-arm64")
    first, second = b"#!/bin/sh\necho A\n", b"#!/bin/sh\necho B\n"
    cache.write_bytes(first)
    sandbox = _HostDirSandbox(tmp_path / "sandbox")
    other = tmp_path / "replacement"
    other.write_bytes(second)
    os.utime(other, (1000, 1000))
    untouched = other.stat().st_atime_ns

    class EvictOnRead(io.BufferedReader):
        def read(self, size: int | None = -1, /) -> bytes:
            data = super().read(size)
            if refill:
                other.replace(cache)
            else:
                cache.unlink()
            return data

    def open_once(path: Path, mode: str) -> EvictOnRead:
        assert path == cache and mode == "rb"
        return EvictOnRead(io.FileIO(path, mode))

    def install() -> Path:
        return sandbox.host_path(
            anyio.run(
                ensure_agent_binary_installed,
                source,
                "2.1.332",
                None,
                cast(SandboxEnvironment, sandbox),
            )
        )

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "record_agent_binary_install") as record,
    ):
        with patch.object(agentbinary, "open", open_once, create=True):
            target = install()
        assert target.read_bytes() == first
        assert record.call_args.kwargs["checksum"] == hashlib.sha256(first).hexdigest()
        if not refill:
            assert not cache.exists()
            return
        assert cache.stat().st_atime_ns == untouched
        assert install().read_bytes() == second
        assert record.call_args.kwargs["checksum"] == hashlib.sha256(second).hexdigest()
        assert len(sandbox.written) == 2


def test_cache_change_during_checksum_is_not_memoized(tmp_path: Path) -> None:
    cache = tmp_path / "checksum-race"
    cache.write_bytes(b"AAAA")
    replacement = b"BBBB"

    def overwrite(_data: bytes, _expected: str) -> bool:
        cache.write_bytes(replacement)
        os.utime(cache, ns=(2_000_000_000, 2_000_000_000))
        return True

    with patch.object(agentbinary, "verify_checksum", overwrite):
        data, signature = agentbinary.read_cached_file(cache, "0" * 64)

    assert data == b"AAAA"
    assert signature is None
    assert cache.read_bytes() == replacement


def test_cached_write_publishes_atomically(tmp_path: Path) -> None:
    source = _single_binary_source(tmp_path, "cache-atomic")
    cache = source.cached_binary_path("2.1.332", "linux-arm64")
    cache.write_bytes(b"old")
    agentbinary.write_cached_file(source, b"new-content", cache)
    assert cache.read_bytes() == b"new-content"
    assert not list(cache.parent.glob(f".{cache.name}.*"))


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX file identity")
@pytest.mark.parametrize("refill", [False, True], ids=["evict", "replace"])
def test_cache_change_after_publication(tmp_path: Path, refill: bool) -> None:
    archive = b"downloaded-tarball"
    first, second = b"#!/bin/sh\necho A\n", b"#!/bin/sh\necho B\n"
    assert len(first) == len(second)
    resolved = AgentBinaryVersion(
        version="0.132.0",
        expected_checksum=hashlib.sha256(archive).hexdigest(),
        download_url="https://example.invalid/codex.tar.gz",
    )

    async def resolve_version(version: str, platform: str) -> AgentBinaryVersion:
        return resolved

    source = AgentBinarySource(
        agent="codex cli",
        binary="codex",
        resolve_version=resolve_version,
        cached_binary_path=lambda v, p: tmp_path / f"codex-{v}-{p}",
        list_cached_binaries=lambda: [],
        post_download=lambda _data: first,
        post_install=None,
    )
    cache = source.cached_binary_path("0.132.0", "linux-arm64")
    other = tmp_path / "replacement"
    other.write_bytes(second)
    sandbox = _HostDirSandbox(tmp_path / "sandbox")
    real_replace = os.replace

    def replace_and_race(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        real_replace(src, dst)
        if Path(dst) == cache:
            if refill:
                real_replace(other, cache)
            else:
                cache.unlink()

    def install() -> Path:
        return sandbox.host_path(
            anyio.run(
                ensure_agent_binary_installed,
                source,
                "0.132.0",
                None,
                cast(SandboxEnvironment, sandbox),
            )
        )

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(
            agentbinary,
            "download_file",
            AsyncMock(return_value=archive),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(agentbinary, "record_agent_binary_install") as record,
    ):
        with patch.object(os, "replace", side_effect=replace_and_race):
            target = install()
        assert target.read_bytes() == first
        assert record.call_args.kwargs["checksum"] == hashlib.sha256(first).hexdigest()
        if not refill:
            assert not cache.exists()
            return
        assert install().read_bytes() == second
        assert record.call_args.kwargs["checksum"] == hashlib.sha256(second).hexdigest()
        assert len(sandbox.written) == 2


def test_cache_cleanup_tolerates_concurrent_eviction(tmp_path: Path) -> None:
    source = _single_binary_source(tmp_path, "cache-cleanup")
    cache = source.cached_binary_path("5", "linux-arm64")
    evicted = tmp_path / "evicted"
    others = [tmp_path / name for name in ("oldest", "older", "recent")]
    for atime, path in enumerate([*others, evicted], start=1):
        path.write_bytes(b"binary")
        os.utime(path, (atime, atime))

    def list_then_evict() -> list[Path]:
        listed = [*others, evicted, cache]
        # another process evicts this file after it was listed
        evicted.unlink()
        return listed

    source.list_cached_binaries = list_then_evict

    agentbinary.write_cached_file(source, b"new", cache)

    assert cache.read_bytes() == b"new"
    assert [path.exists() for path in others] == [False, True, True]


def test_invalid_cached_file_is_closed_before_removal(tmp_path: Path) -> None:
    cache = tmp_path / "bad"
    cache.write_bytes(b"bad")
    reader = cache.open("rb")
    unlink = Path.unlink

    def check_closed(path: Path) -> None:
        assert reader.closed
        unlink(path)

    with (
        patch.object(agentbinary, "open", return_value=reader, create=True),
        patch.object(Path, "unlink", check_closed),
    ):
        assert agentbinary.read_cached_file(cache, "0" * 64) == (None, None)
    assert not cache.exists()


def test_single_binary_install_cleans_up_temp_file_on_failure(tmp_path: Path) -> None:
    source = _single_binary_source(tmp_path, "claude-cleanup")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(b"binary-bytes")

    exec_calls: list[tuple[list[str], str | None, object]] = []

    class _TrackingSandbox(_FakeSandbox):
        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            exec_calls.append(
                (cmd, cast(str | None, kwargs.get("user")), kwargs.get("timeout"))
            )
            return await super().exec(cmd, **kwargs)

    sandbox = _TrackingSandbox(installed=False)

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        patch.object(
            agentbinary,
            "sandbox_exec",
            AsyncMock(side_effect=RuntimeError("chmod failed")),
        ),
        pytest.raises(RuntimeError, match="chmod failed"),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert len(sandbox.written) == 1
    staged_path = sandbox.written[0]
    assert any(
        cmd[-1] == f"rm -f {staged_path}" and user == "root" and timeout == 5
        for cmd, user, timeout in exec_calls
    )


def test_single_binary_install_cleans_up_temp_file_on_write_error(
    tmp_path: Path,
) -> None:
    source = _single_binary_source(tmp_path, "claude-write-err")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(b"binary-bytes")

    exec_calls: list[tuple[list[str], str | None]] = []

    class _FailingWriteSandbox(_FakeSandbox):
        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            exec_calls.append((cmd, cast(str | None, kwargs.get("user"))))
            return await super().exec(cmd, **kwargs)

        async def write_file(self, path: str, data: bytes) -> None:
            self.written.append(path)
            raise OSError("disk full")

    sandbox = _FailingWriteSandbox(installed=False)
    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        pytest.raises(OSError, match="disk full"),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert len(sandbox.written) == 1
    staged_path = sandbox.written[0]
    assert any(
        cmd[-1] == f"rm -f {staged_path}" and user == "root" for cmd, user in exec_calls
    )


def test_single_binary_install_cleans_up_temp_file_on_cancel(tmp_path: Path) -> None:
    source = _single_binary_source(tmp_path, "claude-cancel")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(b"binary-bytes")

    exec_calls: list[tuple[list[str], str | None]] = []

    class _CancellingSandbox(_FakeSandbox):
        def __init__(self, write_started: anyio.Event) -> None:
            super().__init__(installed=False)
            self._write_started = write_started

        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            exec_calls.append((cmd, cast(str | None, kwargs.get("user"))))
            return await super().exec(cmd, **kwargs)

        async def write_file(self, path: str, data: bytes) -> None:
            self.written.append(path)
            self._write_started.set()
            await anyio.sleep_forever()

    written_paths: list[str] = []

    async def run() -> None:
        write_started = anyio.Event()
        sandbox = _CancellingSandbox(write_started)
        with (
            patch.object(
                agentbinary,
                "detect_sandbox_platform",
                AsyncMock(return_value="linux-arm64"),
            ),
            patch.object(agentbinary, "trace", lambda msg: None),
            anyio.fail_after(5),
        ):
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    ensure_agent_binary_installed,
                    source,
                    "2.1.332",
                    None,
                    cast(SandboxEnvironment, sandbox),
                )
                await write_started.wait()
                tg.cancel_scope.cancel()
        written_paths.extend(sandbox.written)

    anyio.run(run)
    assert len(written_paths) == 1
    staged_path = written_paths[0]
    assert any(
        cmd[-1] == f"rm -f {staged_path}" and user == "root" for cmd, user in exec_calls
    )


class _HostDirSandbox:
    """POSIX-backed sandbox directory that models ETXTBSY on busy paths."""

    def __init__(
        self,
        sandbox_root: Path,
        busy_paths: set[str] | None = None,
        write_gate: anyio.Event | None = None,
        on_write_entered: anyio.Event | None = None,
    ) -> None:
        self.sandbox_root = sandbox_root
        self.busy_paths = busy_paths if busy_paths is not None else set()
        self.write_gate = write_gate
        self.on_write_entered = on_write_entered
        self.written: list[str] = []

    def host_path(self, sandbox_path: str) -> Path:
        return Path(sandbox_path.replace(SANDBOX_INSTALL_DIR, str(self.sandbox_root)))

    async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
        assert cmd[:2] == ["bash", "-c"]
        script = cmd[2].replace(SANDBOX_INSTALL_DIR, str(self.sandbox_root))
        # The real sandbox is Linux. BSD mv has no -T on macOS, so use
        # rename(2) directly when emulating that Linux command there.
        if sys.platform == "darwin":
            replace = shlex.join(
                [sys.executable, "-c", "import os, sys; os.replace(*sys.argv[1:])"]
            )
            script = script.replace("mv -fT ", f"{replace} ")
        result = await anyio.run_process(["bash", "-c", script], check=False)
        return SimpleNamespace(
            success=result.returncode == 0,
            stdout=result.stdout.decode(),
            stderr=result.stderr.decode(),
        )

    async def write_file(self, path: str, data: bytes) -> None:
        # Linux fails open(..., O_WRONLY | O_TRUNC) with ETXTBSY when a
        # running executable is overwritten directly; rename() does not.
        if path in self.busy_paths:
            raise OSError(26, "Text file busy", path)
        self.written.append(path)
        if self.on_write_entered is not None:
            self.on_write_entered.set()
        if self.write_gate is not None:
            await self.write_gate.wait()
        target = self.host_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
def test_second_single_binary_install_skips_running_binary(
    tmp_path: Path,
) -> None:
    # Case #314: starting a second claude_code() while the first is
    # running and must skip rewriting the already-installed binary.
    payload = b"#!/bin/sh\necho ok\n"
    source = _single_binary_source(tmp_path, "claude-running")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(payload)

    sandbox = _HostDirSandbox(tmp_path / "sandbox")
    expected_path = f"{SANDBOX_INSTALL_DIR}/claude-running-2.1.332-linux-arm64"

    async def run() -> list[str]:
        first = await ensure_agent_binary_installed(
            source, "2.1.332", None, cast(SandboxEnvironment, sandbox)
        )
        sandbox.busy_paths.add(first)
        second = await ensure_agent_binary_installed(
            source, "2.1.332", None, cast(SandboxEnvironment, sandbox)
        )
        return [first, second]

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        paths = anyio.run(run)

    assert paths == [expected_path, expected_path]
    assert len(sandbox.written) == 1
    assert sandbox.written[0].startswith(f"{expected_path}.tmp.")


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
@pytest.mark.parametrize(
    ("existing_bytes", "existing_mode"),
    [
        pytest.param(b"#!/bin/sh\n", 0o755, id="truncated-executable"),
        pytest.param(b"#!/bin/sh\necho full-binary\n", 0o644, id="non-executable"),
    ],
)
def test_single_binary_install_replaces_non_executable_or_truncated_busy_binary(
    tmp_path: Path, existing_bytes: bytes, existing_mode: int
) -> None:
    payload = b"#!/bin/sh\necho full-binary\n"
    source = _single_binary_source(tmp_path, "claude-repair")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(payload)

    sandbox = _HostDirSandbox(tmp_path / "sandbox")
    expected_path = f"{SANDBOX_INSTALL_DIR}/claude-repair-2.1.332-linux-arm64"
    host_binary = sandbox.host_path(expected_path)
    host_binary.parent.mkdir(parents=True, exist_ok=True)
    host_binary.write_bytes(existing_bytes)
    host_binary.chmod(existing_mode)
    sandbox.busy_paths.add(expected_path)

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        reinstalled = anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert reinstalled == expected_path
    assert len(sandbox.written) == 1
    assert sandbox.written[0].startswith(f"{expected_path}.tmp.")
    assert host_binary.read_bytes() == payload
    assert host_binary.stat().st_mode & 0o111
    assert list(sandbox.sandbox_root.glob("*.tmp.*")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
@pytest.mark.parametrize("owner_only", [False, True], ids=["same-size", "owner-only"])
def test_single_binary_install_checks_digest_and_launch_user(
    tmp_path: Path, owner_only: bool
) -> None:
    payload = b"#!/bin/sh\necho requested\n"
    existing = payload if owner_only else payload.replace(b"requested", b"different")
    assert len(existing) == len(payload)
    source = _single_binary_source(tmp_path)
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(payload)
    expected = f"{SANDBOX_INSTALL_DIR}/claude-2.1.332-linux-arm64"

    class _AgentUserSandbox(_HostDirSandbox):
        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            # Model an agent who neither owns the binary nor belongs to its group.
            if kwargs.get("user") == "agent" and cmd[-1].startswith("test -x"):
                if not self.host_path(expected).stat().st_mode & 0o001:
                    return SimpleNamespace(success=False, stdout="", stderr="denied")
            return await super().exec(cmd, **kwargs)

    sandbox = _AgentUserSandbox(tmp_path / "sandbox")
    target = sandbox.host_path(expected)
    target.parent.mkdir()
    target.write_bytes(existing)
    target.chmod(0o700 if owner_only else 0o755)

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        installed = anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            "agent",
            cast(SandboxEnvironment, sandbox),
        )

    assert installed == expected
    assert len(sandbox.written) == 1
    assert target.read_bytes() == payload
    assert target.stat().st_mode & 0o001


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
@pytest.mark.parametrize("race", [False, True], ids=["existing", "after-check"])
def test_single_binary_install_preserves_package_directory(
    tmp_path: Path, race: bool
) -> None:
    source = _single_binary_source(tmp_path)
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(b"binary")
    expected = f"{SANDBOX_INSTALL_DIR}/claude-2.1.332-linux-arm64"

    class _PackageSandbox(_HostDirSandbox):
        async def exec(self, cmd: list[str], **kwargs: object) -> SimpleNamespace:
            if race and "&& mv " in cmd[-1]:
                # Publish a package after any preflight checks, immediately
                # before mv. A normal mv would put the staged file inside.
                publish = f"mkdir {expected} && echo package > {expected}/entry"
                cmd = [*cmd[:-1], cmd[-1].replace("&& mv ", f"&& {publish} && mv ")]
            return await super().exec(cmd, **kwargs)

    sandbox = _PackageSandbox(tmp_path / "sandbox")
    target = sandbox.host_path(expected)
    if not race:
        target.mkdir(parents=True)
        (target / "entry").write_text("package\n")

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
        pytest.raises(RuntimeError, match="Error executing sandbox command"),
    ):
        anyio.run(
            ensure_agent_binary_installed,
            source,
            "2.1.332",
            None,
            cast(SandboxEnvironment, sandbox),
        )

    assert len(sandbox.written) == 1
    assert (target / "entry").read_text() == "package\n"
    assert list(sandbox.sandbox_root.rglob("*.tmp.*")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX shell and chmod")
def test_concurrent_single_binary_installs_race_safely_with_distinct_temp_files(
    tmp_path: Path,
) -> None:
    # Two distinct SandboxEnvironment wrappers sharing one sandbox filesystem
    # bypass the per-object lock, so both pass the probe before either moves
    # into place; distinct temp paths + atomic mv prevent any collision.
    payload = b"#!/bin/sh\necho concurrent\n"
    source = _single_binary_source(tmp_path, "claude-race")
    source.cached_binary_path("2.1.332", "linux-arm64").write_bytes(payload)

    sandbox_root = tmp_path / "sandbox"
    expected_path = f"{SANDBOX_INSTALL_DIR}/claude-race-2.1.332-linux-arm64"
    results: list[str] = []
    written_a: list[str] = []
    written_b: list[str] = []

    async def run() -> None:
        gate = anyio.Event()
        entered_a = anyio.Event()
        entered_b = anyio.Event()
        sbox_a = _HostDirSandbox(
            sandbox_root, write_gate=gate, on_write_entered=entered_a
        )
        sbox_b = _HostDirSandbox(
            sandbox_root, write_gate=gate, on_write_entered=entered_b
        )

        async def run_one(sbox: _HostDirSandbox) -> None:
            results.append(
                await ensure_agent_binary_installed(
                    source, "2.1.332", None, cast(SandboxEnvironment, sbox)
                )
            )

        with anyio.fail_after(5):
            async with anyio.create_task_group() as tg:
                tg.start_soon(run_one, sbox_a)
                tg.start_soon(run_one, sbox_b)
                await entered_a.wait()
                await entered_b.wait()
                gate.set()

        written_a.extend(sbox_a.written)
        written_b.extend(sbox_b.written)

    with (
        patch.object(
            agentbinary,
            "detect_sandbox_platform",
            AsyncMock(return_value="linux-arm64"),
        ),
        patch.object(agentbinary, "trace", lambda msg: None),
    ):
        anyio.run(run)

    assert results == [expected_path, expected_path]
    assert len(written_a) == 1
    assert len(written_b) == 1
    assert written_a[0] != written_b[0]
    assert written_a[0].startswith(f"{expected_path}.tmp.")
    assert written_b[0].startswith(f"{expected_path}.tmp.")
    host_binary = _HostDirSandbox(sandbox_root).host_path(expected_path)
    assert host_binary.read_bytes() == payload
    assert host_binary.stat().st_mode & 0o111
    assert list(sandbox_root.glob("*.tmp.*")) == []

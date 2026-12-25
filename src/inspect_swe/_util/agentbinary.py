import logging
import os
import shlex
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Literal, NamedTuple, TypeAlias
from uuid import uuid4

import anyio
from inspect_ai.log import transcript
from inspect_ai.util import SandboxEnvironment, concurrency
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util._sandbox.identity import (
    SandboxIdentityError,
    sandbox_identity_active,
)
from pydantic import BaseModel

from inspect_swe._util.trace import trace

from .checksum import ChecksumMismatchError, sha256_checksum, verify_checksum
from .download import download_file
from .sandbox import (
    SANDBOX_INSTALL_DIR,
    SandboxPlatform,
    bash_command,
    detect_sandbox_platform,
    sandbox_exec,
)
from .shared_install import install_shared_artifact

logger = logging.getLogger(__name__)

# source identifier for the InfoEvents this module writes to the transcript
AGENT_BINARY_EVENT_SOURCE = "inspect_swe"

AgentBinaryOrigin: TypeAlias = Literal[
    "download", "cache", "sandbox", "cache_unverified"
]
"""Where the agent binary a sample ran came from."""


class AgentBinaryInstall(BaseModel):
    """Provenance of the agent binary a sample actually ran.

    Recorded as the `data` of an `InfoEvent` (`source="inspect_swe"`) each time
    an agent resolves its binary, so a sample that invokes two agents (or the
    same agent twice) carries one record per invocation. The event exists
    because the installed version can differ from the one the task appears to
    request, and can differ between samples of a single eval:
    `"stable"`/`"latest"` resolve through a per-process cache with no expiry,
    so a resumed run, an `eval_set` retry, or a multi-process run can install a
    newer release for the remaining samples, and `"auto"` takes whatever the
    sandbox image happens to contain.
    """

    agent: str
    """Agent the binary belongs to (e.g. `"claude_code"`)."""

    requested: str
    """`version=` as the caller passed it: `"auto"`, `"sandbox"`, `"stable"`, `"latest"`, or an explicit version."""

    version: str | None
    """Concrete version installed. When `origin="sandbox"` the binary was already in the image, so this is the version `codex_cli` reads from `codex --version`, and `None` for the other agents, which do not run the binary to ask."""

    platform: SandboxPlatform | None
    """Platform the artifact was resolved for. `None` when `origin="sandbox"`, where no platform-specific artifact is chosen and detection would add three sandbox execs to the default path."""

    checksum: str | None
    """SHA-256 of the host-side artifact this install resolved: the binary itself, or the package archive extracted into the sandbox. `None` when `origin="sandbox"`, where the host never reads the binary.

    Two caveats. It is not always the digest published upstream: an agent that transforms its download (`codex_cli` extracting a single binary from a tarball on pre-`rust-v0.133.0` releases) installs bytes the manifest never described, while a package archive is cached and extracted verbatim and so does match when a manifest was resolved at all.

    An agent whose package is published in another format (`deepseek_harness`, a wheel) records the digest of that downloaded artifact, which does match the one published upstream; the archive extracted into the sandbox is repacked from it.

    And it describes the artifact on the host, not a re-read of the sandbox. When a binary or package for this version is already installed in the sandbox the write (and extract) is skipped, so the digest is of the cached artifact that install came from rather than of bytes this call placed there.
    """

    origin: AgentBinaryOrigin
    """How the binary got into the sandbox.

    - `"download"`: fetched over the network and verified against the resolved digest.
    - `"cache"`: served from the local cache. This is not a claim of verification. A pinned version read on the fast path is not checked against a digest because none is resolved for it, and neither is a cached artifact for an agent with a `post_download` transform, whose installed bytes cannot be compared against the download digest.
    - `"sandbox"`: already present in the image; nothing was installed.
    - `"cache_unverified"`: resolution or download failed; the cached fallback was installed without checksum verification.
    """


class AgentBinaryVersion(NamedTuple):
    version: str
    expected_checksum: str
    download_url: str
    # the artifact is a package archive (extracted in the sandbox) rather than
    # a single binary. requires the source to define package_entrypoint and
    # cached_package_path.
    package: bool = False


_CacheSignature: TypeAlias = tuple[int, int, int, int]


def _signature(st: os.stat_result) -> _CacheSignature:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _same_revision(left: os.stat_result, right: os.stat_result) -> bool:
    return _signature(left) == _signature(right)


class AgentBinaryDownload(NamedTuple):
    """Result of resolving and fetching an agent binary."""

    data: bytes
    resolved: AgentBinaryVersion
    # the bytes came off the local cache rather than the network. the caller
    # cannot infer this: resolution has to run before the cache path is known,
    # so a successful resolve says nothing about whether anything was fetched.
    from_cache: bool
    # digest `data` was verified against (by the download or the cache read),
    # or None when post_download transformed it after verification
    verified_checksum: str | None
    cache_signature: _CacheSignature | None = None


@dataclass
class AgentBinarySource:
    agent: str
    binary: str
    resolve_version: Callable[
        [Literal["stable", "latest"] | str, SandboxPlatform],
        Awaitable[AgentBinaryVersion],
    ]
    cached_binary_path: Callable[[str, SandboxPlatform], Path]
    list_cached_binaries: Callable[[], list[Path]]
    post_download: Callable[[bytes], bytes] | None
    post_install: str | None
    # package-archive support: relative path of the agent binary within the
    # extracted package (e.g. "bin/codex") and the cache location for package
    # archives. required when resolve_version can return package=True.
    package_entrypoint: str | None = None
    cached_package_path: Callable[[str, SandboxPlatform], Path] | None = None
    # converts a package archive in another format (e.g. a wheel) to tar.gz at
    # install time, so the cache keeps the checksum-verifiable original
    package_to_tar_gz: Callable[[bytes], bytes] | None = None


def _agent_event_name(source: AgentBinarySource) -> str:
    """Registry name of the agent (`claude_code`) from its display name ("claude code")."""
    return source.agent.replace(" ", "_")


def record_agent_binary_install(
    binary_source: AgentBinarySource,
    *,
    requested: str,
    version: str | None,
    platform: SandboxPlatform | None,
    checksum: str | None,
    origin: AgentBinaryOrigin,
) -> None:
    """Record which agent binary this sample ran as a transcript `InfoEvent`."""
    install = AgentBinaryInstall(
        agent=_agent_event_name(binary_source),
        requested=requested,
        version=version,
        platform=platform,
        checksum=checksum,
        origin=origin,
    )
    transcript().info(install.model_dump(mode="json"), source=AGENT_BINARY_EVENT_SOURCE)


# In-process cache for version resolution results. When many samples run
# concurrently they all call resolve_version with the same arguments.
# Without caching, each call hits upstream APIs (e.g. GitHub, GCS),
# risking rate-limit exhaustion. We use a threading.Lock (not anyio.Lock)
# because it only guards synchronous dict reads/writes — never held across
# an await — and avoids issues with module-level anyio.Lock binding to a
# stale event loop across multiple anyio.run() calls. No expiry: entries
# live for the process lifetime.
_resolve_version_lock = threading.Lock()
_resolved_versions: dict[tuple[str, str, SandboxPlatform], AgentBinaryVersion] = {}
# per key: (number of failed resolutions so far, exception from the latest
# one). Lets callers already queued behind a failing resolution share its
# exception instead of each retrying in turn — mirrors
# versioncache.cached_version_resolution's idiom for npm-installed agents.
_failed_resolutions: dict[tuple[str, str, SandboxPlatform], tuple[int, Exception]] = {}

# SHA-256 of installed host artifacts that have no verified digest (the output
# of post_download, pinned-version cache reads, the offline fallback), keyed by
# the cache file the bytes came from and computed once per process: the first
# install hashes and later ones reuse it. filled under the per-binary install
# lock, which already serializes the hashing. every write or unlink of a cache
# file below drops its entry, so a replaced file is hashed again.
# A different process can also replace a file at the same cache path.
# Keep the file identity, byte length, and modification time with the digest.
_artifact_checksums: dict[Path, tuple[_CacheSignature, str]] = {}


def _forget_artifact_checksum(cache_path: Path) -> None:
    _artifact_checksums.pop(cache_path, None)


async def resolve_agent_binary_version(
    source: AgentBinarySource,
    version: Literal["stable", "latest"] | str,
    platform: SandboxPlatform,
) -> AgentBinaryVersion:
    """Resolve a binary's version, reusing the result for the process lifetime.

    Concurrent/queued callers for the same (binary, version, platform) key
    share a single resolution — including its failure, so a burst of samples
    hitting a rate-limited API produces one error, not one retry per queued
    sample. Failures are not cached: a call arriving after a failed
    resolution has completed retries.
    """
    cache_key = (source.binary, version, platform)
    with _resolve_version_lock:
        cached = _resolved_versions.get(cache_key)
        if cached is not None:
            return cached
        failure = _failed_resolutions.get(cache_key)
        failures_at_arrival = failure[0] if failure is not None else 0

    # serialize per key so a burst of samples starting together makes one
    # request rather than one each (in addition to, and independent of, the
    # per-binary install concurrency(1) lock in ensure_agent_binary_installed)
    async with concurrency(
        f"{source.binary}-version-resolution-{version}-{platform}", 1, visible=False
    ):
        # another sample may have resolved (or failed) while we were waiting
        with _resolve_version_lock:
            cached = _resolved_versions.get(cache_key)
            if cached is not None:
                return cached
            failure = _failed_resolutions.get(cache_key)
        if failure is not None and failure[0] > failures_at_arrival:
            raise failure[1]

        try:
            resolved = await source.resolve_version(version, platform)
        except Exception as ex:
            with _resolve_version_lock:
                _failed_resolutions[cache_key] = (failures_at_arrival + 1, ex)
            raise
        with _resolve_version_lock:
            _resolved_versions[cache_key] = resolved
        return resolved


async def ensure_agent_binary_installed(
    source: AgentBinarySource,
    version: Literal["auto", "sandbox", "stable", "latest"] | str = "auto",
    user: str | None = None,
    sandbox: SandboxEnvironment | None = None,
    *,
    sandbox_version: Callable[[str], Awaitable[str | None]] | None = None,
) -> str:
    # `sandbox_version` probes the version of a binary found in the sandbox
    # (given its path) for the provenance record. only an agent that runs that
    # probe anyway passes it, so the default path gains no sandbox exec.

    # resolve sandbox
    sandbox = sandbox or sandbox_env()

    # `version` is reassigned below ("auto" becomes "stable" when the sandbox
    # has no binary), and the provenance event reports what the caller asked
    # for rather than what it was rewritten to
    requested = version

    # inside a sandbox identity scope a binary found on the member's PATH may
    # have been placed by a peer and cannot be verified, so "auto" installs a
    # verified copy and "sandbox" is refused
    scoped = sandbox_identity_active(sandbox)
    if scoped and version == "sandbox":
        raise SandboxIdentityError(
            f"version='sandbox' is not supported inside a sandbox identity scope: "
            f"a {source.agent} binary found in the sandbox cannot be verified. Use "
            "'auto', 'stable', 'latest' or a version number, which install a "
            "verified copy."
        )
    if scoped and version == "auto":
        version = "stable"

    # look in the sandbox first if we need to
    if version == "auto" or version == "sandbox":
        result = await sandbox.exec(bash_command(f"which {source.binary}"), user=user)
        if result.success:
            binary_path = result.stdout.strip()
            trace(f"Using {source.agent} installed in sandbox: {binary_path}")
            # no checksum: the binary predates us and the host never reads
            # it. no version unless the agent probes it anyway, and platform
            # is left undetected because that costs three sandbox execs and
            # this is the default path.
            record_agent_binary_install(
                source,
                requested=requested,
                version=(
                    await sandbox_version(binary_path)
                    if sandbox_version is not None
                    else None
                ),
                platform=None,
                checksum=None,
                origin="sandbox",
            )
            return binary_path

        # if version == "sandbox" and we don't find it that's an error
        if version == "sandbox":
            raise RuntimeError(f"unable to locate {source.agent} in sandbox")

        # otherwise set to "stable"
        version = "stable"

    # detect the sandbox target platform
    platform = await detect_sandbox_platform(sandbox)

    # use concurrency so multiple samples don't attempt the same download all at once
    async with concurrency(f"{source.binary}-install", 1, visible=False):
        # if a specific version is requested, first try to read it directly from
        # the cache. package-capable sources only honor a package cache hit
        # here: a single-binary entry may predate package support (cached by an
        # older inspect_swe), so it must not short-circuit resolution or the
        # package install would be silently defeated for exactly the users this
        # exists for. resolution below still prefers caches; the single-binary
        # cache remains the offline fallback.
        binary_bytes: bytes | None = None
        signature: _CacheSignature | None = None
        package = False
        origin: AgentBinaryOrigin = "download"
        checksum: str | None = None
        if version not in ["stable", "latest"]:
            if source.cached_package_path is not None:
                binary_bytes, signature = read_cached_file(
                    source.cached_package_path(version, platform), None
                )
                package = binary_bytes is not None
            else:
                binary_bytes, signature = read_cached_binary(
                    source, version, platform, None
                )
            if binary_bytes is not None:
                trace(f"Used {source.agent} binary from cache: {version} ({platform})")

        # download the binary
        if binary_bytes is None:
            try:
                downloaded = await download_agent_binary_async(
                    source, version, platform, trace
                )
                binary_bytes = downloaded.data
                resolved_version = downloaded.resolved.version
                package = downloaded.resolved.package
                # resolution succeeding does not mean anything was fetched:
                # "stable" resolves to a concrete version that is usually
                # already cached from an earlier eval on this host
                origin = "cache" if downloaded.from_cache else "download"
                checksum = downloaded.verified_checksum
                signature = downloaded.cache_signature
            except ChecksumMismatchError:
                # integrity failure: the freshly-downloaded (or shared,
                # already-failed) bytes did not match the expected digest.
                # never mask this by silently installing unverified bytes
                # from the legacy single-binary cache — a corrupted cache
                # or a poisoned download must fail loudly, not fall through.
                raise
            except Exception:
                # offline fallback: a pinned version with a cached single
                # binary still installs (without companion executables) when
                # resolution/download failed for a network or availability
                # reason (checksum failures are excluded above and always
                # propagate).
                if version not in ["stable", "latest"]:
                    binary_bytes, signature = read_cached_binary(
                        source, version, platform, None
                    )
                if binary_bytes is None:
                    raise
                cache_path = source.cached_binary_path(version, platform)
                logger.warning(
                    f"{source.agent} {version} could not be resolved or "
                    f"downloaded over the network; installing the cached "
                    f"binary at {cache_path} ({platform}) WITHOUT checksum "
                    "verification, because no digest can be obtained "
                    "offline to verify it."
                )
                trace(
                    f"Unable to resolve {source.agent} {version}; using cached "
                    f"single binary ({platform})"
                )
                resolved_version = version
                origin = "cache_unverified"
        else:
            # If we got it from cache, version is already the resolved version
            resolved_version = version
            origin = "cache"

        # Hash under the cache lock so a replacement cannot leave a stale digest.
        if checksum is None:
            cache_path = (
                source.cached_package_path(resolved_version, platform)
                if package and source.cached_package_path is not None
                else source.cached_binary_path(resolved_version, platform)
            )
            # The path may already name another file. Only reuse the
            # identity captured by the descriptor that supplied these bytes.
            cached = _artifact_checksums.get(cache_path)
            if cached is not None and cached[0] == signature:
                checksum = cached[1]
            else:
                checksum = await anyio.to_thread.run_sync(sha256_checksum, binary_bytes)
                if signature is not None:
                    _artifact_checksums[cache_path] = (signature, checksum)

    # Serialize installs into the same sandbox without blocking other sandboxes.
    async with concurrency(
        f"{source.binary}-sandbox-install-{id(sandbox)}", 1, visible=False
    ):
        install_path = (
            f"{SANDBOX_INSTALL_DIR}/{source.binary}-{resolved_version}-{platform}"
        )
        if package and source.package_entrypoint is None:
            raise RuntimeError(
                f"{source.agent} resolved a package archive but the source "
                "does not define a package_entrypoint"
            )

        async def package_archive() -> bytes:
            # the archive extracted in the sandbox: the package itself, or its
            # tar.gz form when the source ships another format. `binary_bytes`
            # stays the artifact the download digest describes (hashed below).
            if source.package_to_tar_gz is None:
                return binary_bytes
            # cpu-bound, so keep it off the event loop
            return await anyio.to_thread.run_sync(
                source.package_to_tar_gz, binary_bytes
            )

        if scoped:
            # inside a sandbox identity scope every member runs this binary,
            # so it is installed and verified as a shared artifact
            entrypoint = source.package_entrypoint if package else None
            await install_shared_artifact(
                sandbox,
                install_path,
                await package_archive() if package else binary_bytes,
                entrypoint,
            )
            binary_path = f"{install_path}/{entrypoint}" if entrypoint else install_path
        elif package:
            binary_path = f"{install_path}/{source.package_entrypoint}"
            # skip write + extract if this version's package is already
            # installed (probe as root to match the extraction below, so a
            # non-traversable install dir can't force re-extraction each call)
            probe = await sandbox.exec(
                bash_command(f"test -x {binary_path}"), user="root"
            )
            if not probe.success:
                # tar preserves mode bits, so companion executables in the
                # archive (e.g. bin/*, codex-resources/*) stay executable; only
                # the entrypoint is chmod'd as a belt-and-suspenders measure
                archive_path = f"{install_path}.tar.gz"
                await sandbox.write_file(archive_path, await package_archive())
                await sandbox_exec(
                    sandbox,
                    f"mkdir -p {install_path} && "
                    f"tar -xzf {archive_path} -C {install_path} && "
                    f"rm -f {archive_path} && "
                    f"chmod +x {binary_path}",
                    user="root",
                )
        else:
            binary_path = install_path
            quoted_binary = shlex.quote(binary_path)
            # Reuse only the requested bytes when the actual agent user can
            # execute them. A size-only probe can accept a different binary,
            # and a root probe can accept a mode that is unusable by the agent.
            expected_binary_checksum = checksum
            assert expected_binary_checksum is not None
            quoted_checksum = shlex.quote(expected_binary_checksum)
            probe = await sandbox.exec(
                bash_command(
                    f"test -x {quoted_binary} && test -f {quoted_binary} && "
                    f"[ \"$(sha256sum {quoted_binary} | cut -d ' ' -f1)\" = "
                    f"{quoted_checksum} ]"
                ),
                user=user,
            )
            if not probe.success:
                # stage to a temp path, mark executable, and rename into place
                # so an existing or concurrently launched process never reads a
                # half-written binary or fails write_file with "Text file busy"
                tmp_path = f"{binary_path}.tmp.{uuid4().hex}"
                quoted_tmp = shlex.quote(tmp_path)
                try:
                    await sandbox.write_file(tmp_path, binary_bytes)
                    # A package directory can appear even after the check.
                    # -T prevents mv from putting the staged file inside it.
                    await sandbox_exec(
                        sandbox,
                        f"chmod a+x {quoted_tmp} && test ! -d {quoted_binary} && "
                        f"mv -fT {quoted_tmp} {quoted_binary}",
                        user="root",
                    )
                except BaseException:
                    with anyio.CancelScope(shield=True), anyio.move_on_after(5):
                        try:
                            await sandbox.exec(
                                bash_command(f"rm -f {quoted_tmp}"),
                                user="root",
                                timeout=5,
                            )
                        except Exception as ex:
                            logger.debug(
                                "Failed to clean up staged binary %s: %s",
                                tmp_path,
                                ex,
                            )
                    raise
        if source.post_install:
            await sandbox_exec(
                sandbox, f"{binary_path} {source.post_install}", user=user
            )
        # Record only after the install has landed.
        record_agent_binary_install(
            source,
            requested=requested,
            version=resolved_version,
            platform=platform,
            checksum=checksum,
            origin=origin,
        )
        return binary_path


async def download_agent_binary_async(
    source: AgentBinarySource,
    version: Literal["stable", "latest"] | str,
    platform: SandboxPlatform,
    logger: Callable[[str], None] | None = None,
) -> AgentBinaryDownload:
    # resolve logger
    logger = logger or print

    # determine version and checksum (cached so concurrent samples don't
    # repeat upstream API calls that may be rate-limited, sharing a failure
    # too so a queue of samples behind a rate-limited call doesn't each
    # retry it in turn)
    resolved = await resolve_agent_binary_version(source, version, platform)
    version = resolved.version
    expected_checksum = resolved.expected_checksum
    download_url = resolved.download_url

    # resolve the cache location (package archives are cached verbatim, so
    # their checksum stays verifiable; single binaries transformed by
    # post_download can't be verified against the download checksum)
    if resolved.package:
        if source.cached_package_path is None:
            raise RuntimeError(
                f"{source.agent} resolved a package archive but the source "
                "does not define a cached_package_path"
            )
        cache_path = source.cached_package_path(version, platform)
        cache_checksum: str | None = expected_checksum
    else:
        cache_path = source.cached_binary_path(version, platform)
        cache_checksum = None if source.post_download else expected_checksum

    binary_data, signature = read_cached_file(cache_path, cache_checksum)
    from_cache = binary_data is not None
    if binary_data is None:
        # not in cache, download and verify checksum
        binary_data = await download_file(download_url)
        if not verify_checksum(binary_data, expected_checksum):
            raise ChecksumMismatchError("Checksum verification failed")

        # apply post-download processing if provided (e.g., extract from tar.gz)
        if not resolved.package and source.post_download is not None:
            binary_data = source.post_download(binary_data)

        # save to cache
        signature = write_cached_file(source, binary_data, cache_path)

        # a package supersedes any single-binary cache entry for the same
        # version (cached by an older inspect_swe): remove it so it can't be
        # served later and doesn't hold an eviction slot
        if resolved.package:
            stale = source.cached_binary_path(version, platform)
            stale.unlink(missing_ok=True)
            _forget_artifact_checksum(stale)

        # trace
        logger(f"Downloaded {source.agent} binary: {version} ({platform})")
    else:
        logger(f"Used {source.agent} binary from cache: {version} ({platform})")

    # return data, resolved version, whether anything was actually fetched, and
    # the digest the data was verified against (cache_checksum is exactly the
    # digest that still describes the returned bytes)
    return AgentBinaryDownload(
        binary_data, resolved, from_cache, cache_checksum, signature
    )


def read_cached_binary(
    source: AgentBinarySource,
    version: str,
    platform: SandboxPlatform,
    expected_checksum: str | None,
) -> tuple[bytes | None, _CacheSignature | None]:
    return read_cached_file(
        source.cached_binary_path(version, platform), expected_checksum
    )


def read_cached_file(
    cache_path: Path, expected_checksum: str | None
) -> tuple[bytes | None, _CacheSignature | None]:
    try:
        f = open(cache_path, "rb")
    except FileNotFoundError:
        return None, None

    with f:
        fd = f.fileno()
        before = _signature(os.fstat(fd))
        data = f.read()
        st = os.fstat(fd)
        if expected_checksum is None or verify_checksum(data, expected_checksum):
            # A writer may replace the path while checksum verification runs.
            # Do not touch or memoize bytes whose descriptor changed in place.
            after = os.fstat(fd)
            if not _same_revision(st, after):
                return data, None
            # An open descriptor survives eviction and still refers to the old
            # file after an atomic replacement. Never touch the new path here.
            if os.utime in os.supports_fd:
                os.utime(fd, ns=(time.time_ns(), st.st_mtime_ns))
            signature = before if before == _signature(st) and st.st_nlink else None
            return data, signature

    # Close the file first (required on Windows). Skip cleanup if the
    # invalid entry was evicted or another file is now at this path.
    try:
        if os.path.samestat(st, cache_path.stat()):
            cache_path.unlink()
            _forget_artifact_checksum(cache_path)
    except FileNotFoundError:
        pass
    return None, None


def write_cached_file(
    source: AgentBinarySource,
    binary_data: bytes,
    cache_path: Path,
) -> _CacheSignature:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{cache_path.name}.", dir=cache_path.parent
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(binary_data)
            f.flush()
            os.fsync(f.fileno())
            signature = _signature(os.fstat(f.fileno()))
        os.replace(temporary, cache_path)
    except BaseException:
        try:
            Path(temporary).unlink()
        except FileNotFoundError:
            pass
        raise
    _forget_artifact_checksum(cache_path)

    _cleanup_binary_cache(source, keep_count=3)
    return signature


def _access_time(path: Path) -> float:
    # another process can evict a listed file; sort it with the oldest
    try:
        return path.stat().st_atime
    except FileNotFoundError:
        return 0.0


def _cleanup_binary_cache(source: AgentBinarySource, keep_count: int = 5) -> None:
    # get all cached binaries
    cache_files = source.list_cached_binaries()
    if len(cache_files) <= keep_count:
        return

    # remove oldest
    cache_files.sort(key=_access_time)
    files_to_remove = cache_files[:-keep_count]
    for file_path in files_to_remove:
        file_path.unlink(missing_ok=True)
        _forget_artifact_checksum(file_path)

"""Provision Freehand's runtime into the sandbox.

Freehand's model loop lives in ``freehand/runtime/``: standard-library Python
(3.9+) that Freehand's own benchmark adapter copies into task containers as
plain files. We do the same: download the ``freehand-ai`` wheel on the host,
verify its sha256, and read the runtime files and ``prompt.md`` out of the zip.
Nothing from the wheel is installed or executed on the host, and nothing is
installed in the sandbox, which only needs a ``python3``.
"""

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Literal

from inspect_ai.util import SandboxEnvironment, concurrency

from .._util.appdirs import package_cache_dir
from .._util.checksum import ChecksumMismatchError, sha256_checksum
from .._util.download import download_file, download_text_file
from .._util.versioncache import cached_version_resolution

PACKAGE = "freehand-ai"

# the version validated end to end, and its wheel's sha256 from PyPI
STABLE_VERSION = "0.1.5"
STABLE_SHA256 = "11a1023f73d8fad74734b9d394146d7d37f535961f4dca448632d537637ca06a"

RUNTIME_PREFIX = "freehand/runtime/"
PROMPT_PATH = "freehand/prompt.md"

FreehandVersion = Literal["auto", "sandbox", "stable", "latest"] | str


class FreehandRuntime:
    """Runtime files to write into a session directory, keyed by relative path."""

    def __init__(self, version: str, files: dict[str, bytes]) -> None:
        self.version = version
        self.files = files


async def resolve_runtime(
    version: FreehandVersion, sandbox: SandboxEnvironment, user: str | None
) -> FreehandRuntime:
    """The runtime to run, from the sandbox or from a downloaded wheel."""
    await require_python(sandbox, user)
    if version in ("auto", "sandbox"):
        runtime = await sandbox_runtime(sandbox, user)
        if runtime is not None:
            return runtime
        if version == "sandbox":
            raise RuntimeError(
                "freehand: version='sandbox' but the freehand-ai package is not "
                "importable by the sandbox's python3."
            )
        version = "stable"
    if version == "stable":
        return runtime_from_wheel(STABLE_VERSION, await wheel(STABLE_VERSION))
    if version == "latest":
        version = await cached_version_resolution("freehand", latest_version)
    return runtime_from_wheel(version, await wheel(version))


async def require_python(sandbox: SandboxEnvironment, user: str | None) -> None:
    result = await sandbox.exec(
        ["python3", "-I", "-c", "import sys; sys.exit(sys.version_info < (3, 9))"],
        user=user,
    )
    if not result.success:
        raise RuntimeError(
            "freehand needs python3 (3.9 or later) in the sandbox, which this "
            "image does not provide. Use an image with python3 installed."
        )


async def sandbox_runtime(
    sandbox: SandboxEnvironment, user: str | None
) -> FreehandRuntime | None:
    """The runtime of a freehand-ai package installed in the sandbox, if any."""
    script = (
        "import json, pathlib, freehand, freehand.runtime as r\n"
        "d = pathlib.Path(r.__file__).parent\n"
        "files = {'src/' + p.name: p.read_text() for p in d.iterdir()"
        " if p.suffix in ('.py', '.sh')}\n"
        "files['prompt.md'] = (d.parent / 'prompt.md').read_text()\n"
        "print(json.dumps({'version': freehand.__version__, 'files': files}))\n"
    )
    result = await sandbox.exec(["python3", "-I", "-c", script], user=user)
    if not result.success:
        return None
    data = json.loads(result.stdout)
    files = {k: v.encode("utf-8") for k, v in data["files"].items()}
    return FreehandRuntime(str(data["version"]), files)


async def latest_version() -> str:
    data = json.loads(await download_text_file(f"https://pypi.org/pypi/{PACKAGE}/json"))
    return str(data["info"]["version"])


async def wheel(version: str) -> bytes:
    """The verified wheel for `version`, from the cache or PyPI."""
    path = package_cache_dir("freehand") / f"freehand_ai-{version}-py3-none-any.whl"
    async with concurrency(f"freehand-download-{version}", 1, visible=False):
        expected = STABLE_SHA256 if version == STABLE_VERSION else None
        if path.exists():
            data = path.read_bytes()
            if expected is None or sha256_checksum(data) == expected:
                return data
        url, digest = await wheel_url(version)
        data = await download_file(url)
        if sha256_checksum(data) != (expected or digest):
            raise ChecksumMismatchError(
                f"freehand-ai {version} wheel failed its sha256 check."
            )
        # write then rename, so the cache only ever holds a whole, verified
        # wheel (non-stable versions aren't rechecked when read back)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        partial.write_bytes(data)
        partial.replace(path)
        return data


async def wheel_url(version: str) -> tuple[str, str]:
    data = json.loads(
        await download_text_file(f"https://pypi.org/pypi/{PACKAGE}/{version}/json")
    )
    for entry in data["urls"]:
        if entry["filename"].endswith("-py3-none-any.whl"):
            return str(entry["url"]), str(entry["digests"]["sha256"])
    raise RuntimeError(f"freehand-ai {version} has no pure-Python wheel on PyPI.")


def runtime_from_wheel(version: str, data: bytes) -> FreehandRuntime:
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.startswith(RUNTIME_PREFIX) and name.endswith((".py", ".sh")):
                files["src/" + Path(name).name] = z.read(name)
        if "src/agent.py" not in files or PROMPT_PATH not in z.namelist():
            raise RuntimeError(
                f"freehand-ai {version} does not ship the expected runtime "
                f"({RUNTIME_PREFIX}agent.py and {PROMPT_PATH})."
            )
        files["prompt.md"] = z.read(PROMPT_PATH)
    return FreehandRuntime(version, files)

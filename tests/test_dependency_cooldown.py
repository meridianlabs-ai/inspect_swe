"""Tests for the dependency cooldown in pyproject.toml and the CI jobs around it.

pyproject.toml holds back releases younger than seven days, or six hours for
model provider SDKs. In-house packages (inspect-*, petri*) have no cooldown.
Dependabot applies the seven days to its uv.lock bumps and leaves those
exceptions to uv. CI installs from uv.lock, and the build toolchain from
scripts/build-dist/requirements.txt, pinned with hashes.
Testing against the newest releases happens in meridianlabs-ai/canaries,
outside this repository.
"""

import os
import pathlib
import re
import subprocess
import tomllib
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import yaml

REPO = pathlib.Path(__file__).parents[1]
GITHUB = REPO / ".github"
WORKFLOWS = GITHUB / "workflows"
SHARED_ACTIONS = "meridianlabs-ai/actions/"
SHARED_INSTALLERS = ("setup-uv@", "install-python-dependencies@")
PROVIDER_COOLDOWN = "6 hours"
BUILD_REQUIREMENTS = "scripts/build-dist/requirements.txt"
SHARED_BUILD = SHARED_ACTIONS + ".github/workflows/build-python-dist.yml@"
PUBLISH_STEPS = ("actions/download-artifact@", "pypa/gh-action-pypi-publish@")
DOWNLOAD_INPUTS = {
    "artifact-ids": "${{ needs.build.outputs.artifact-id }}",
    "path": "dist/",
}
MATRIX_PYTHON = "${{ matrix.python-version }}"
LOCKED_JOBS = {
    "py-ruff": {
        "versions": "locked",
        "python-version": MATRIX_PYTHON,
        "project-install": "skip",
        "extras": "dev",
    },
    "py-mypy": {"versions": "locked", "python-version": MATRIX_PYTHON, "extras": "dev"},
    "py-test": {"versions": "locked", "python-version": MATRIX_PYTHON, "extras": "dev"},
    "py-build": {
        "versions": "locked",
        "python-version": MATRIX_PYTHON,
        "project-install": "skip",
    },
}


def pyproject() -> dict[str, Any]:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


def uv_config() -> dict[str, Any]:
    config: dict[str, Any] = pyproject()["tool"]["uv"]
    return config


def normalize(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


def direct_dependencies(extras: tuple[str, ...] = ("dev",)) -> set[str]:
    """Packages in the pyproject.toml `dependencies` or the given extras."""
    project = pyproject()["project"]
    requirements = project["dependencies"] + [
        r for extra in extras for r in project["optional-dependencies"][extra]
    ]
    return {
        normalize(re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0])
        for requirement in requirements
    }


def in_house(package: str) -> bool:
    return normalize(package).startswith(("inspect-", "petri"))


def exempt_packages(config: dict[str, Any]) -> list[str]:
    """In-house packages (no cooldown) and provider SDKs (6 hours)."""
    return sorted(
        package
        for package, cooldown in config["exclude-newer-package"].items()
        if cooldown is False or cooldown == PROVIDER_COOLDOWN
    )


def dependabot_uv() -> dict[str, Any]:
    updates = yaml.safe_load((GITHUB / "dependabot.yml").read_text())["updates"]
    root = [
        u for u in updates if u["package-ecosystem"] == "uv" and u["directory"] == "/"
    ]
    assert len(root) == 1, "expected one uv entry for directory / in dependabot.yml"
    entry: dict[str, Any] = root[0]
    return entry


def jobs() -> list[tuple[str, dict[str, Any], Any]]:
    """Every job of every workflow, with its location and its permissions."""
    return [
        (
            f"{path.name}:{name}",
            job,
            job.get("permissions", workflow.get("permissions")),
        )
        for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
        for workflow in [yaml.safe_load(path.read_text())]
        for name, job in workflow["jobs"].items()
    ]


def local_actions() -> list[pathlib.Path]:
    return sorted((GITHUB / "actions").glob("*/action.y*ml"))


def steps() -> list[tuple[str, dict[str, Any]]]:
    """Every step of every workflow and local composite action, with its location."""
    return [
        (where, step) for where, job, _ in jobs() for step in job.get("steps", [])
    ] + [
        (path.parent.name, step)
        for path in local_actions()
        for step in yaml.safe_load(path.read_text())["runs"].get("steps", [])
    ]


def step_lines(steps: list[dict[str, Any]]) -> list[str]:
    # Joins backslash continuations so a command's flags stay on one line.
    return [
        line.strip()
        for step in steps
        for line in step.get("run", "").replace("\\\n", " ").splitlines()
        if line.strip()
    ]


def run_lines() -> list[tuple[str, str]]:
    return [(where, line) for where, step in steps() for line in step_lines([step])]


def verify_exclude_newer_package(
    config: dict[str, Any], direct: set[str], runtime: set[str], now: datetime
) -> None:
    assert config["exclude-newer"] == "7 days", config["exclude-newer"]
    entries = config["exclude-newer-package"]
    # Each entry is false for an in-house package, "6 hours" for a provider
    # SDK, or a dated entry younger than the cooldown.
    for package, cooldown in entries.items():
        assert normalize(package) in direct, f"{package} is not a direct dependency"
        if cooldown is False:
            assert in_house(package), f"{package} is not in-house: no cooldown"
        elif cooldown == PROVIDER_COOLDOWN:
            assert not in_house(package), f"in-house {package} has a cooldown"
        else:
            assert isinstance(cooldown, str) and re.match(
                r"\d{4}-\d{2}-\d{2}T", cooldown
            ), f"{package} = {cooldown!r} is not a date"
            age = now - datetime.fromisoformat(cooldown)
            assert timedelta(0) <= age < timedelta(days=7), (
                f'dated entry {package} = "{cooldown}" is in the future or stale'
            )
    # Every in-house runtime dependency skips the cooldown. Dev-only test
    # tools may keep the 7 days (inspect_k8s_sandbox does).
    missing = sorted(
        package
        for package in runtime
        if in_house(package) and package not in {normalize(name) for name in entries}
    )
    assert missing == [], f"in-house packages without an entry: {missing}"


def test_exclude_newer_package_entries() -> None:
    verify_exclude_newer_package(
        uv_config(), direct_dependencies(), direct_dependencies(()), datetime.now(UTC)
    )


def test_non_direct_entry_is_caught() -> None:
    config = uv_config()
    config["exclude-newer-package"]["certifi"] = PROVIDER_COOLDOWN
    with pytest.raises(AssertionError, match="not a direct dependency"):
        verify_exclude_newer_package(
            config, direct_dependencies(), direct_dependencies(()), datetime.now(UTC)
        )


@pytest.mark.parametrize(
    "package,cooldown,match",
    [
        ("inspect-ai", "false", "not a date"),
        ("inspect-ai", "0 hours", "not a date"),
        ("inspect-ai", PROVIDER_COOLDOWN, "in-house inspect-ai has a cooldown"),
        ("openai", False, "openai is not in-house"),
    ],
)
def test_wrong_cooldown_is_caught(package: str, cooldown: object, match: str) -> None:
    config = uv_config()
    config["exclude-newer-package"][package] = cooldown
    with pytest.raises(AssertionError, match=match):
        verify_exclude_newer_package(
            config, direct_dependencies(), direct_dependencies(()), datetime.now(UTC)
        )


def test_missing_in_house_entry_is_caught() -> None:
    config = uv_config()
    del config["exclude-newer-package"]["inspect-ai"]
    with pytest.raises(AssertionError, match="without an entry"):
        verify_exclude_newer_package(
            config, direct_dependencies(), direct_dependencies(()), datetime.now(UTC)
        )


@pytest.mark.parametrize(
    "age,caught",
    [(timedelta(days=6), False), (timedelta(days=7), True), (-timedelta(days=1), True)],
    ids=["fresh", "stale", "future"],
)
def test_dated_entry_age(age: timedelta, caught: bool) -> None:
    config = uv_config()
    now = datetime.now(UTC)
    config["exclude-newer-package"]["httpx"] = (now - age).isoformat()
    if caught:
        with pytest.raises(AssertionError, match="dated entry"):
            verify_exclude_newer_package(
                config, direct_dependencies(), direct_dependencies(()), now
            )
    else:
        verify_exclude_newer_package(
            config, direct_dependencies(), direct_dependencies(()), now
        )


def verify_dependabot_cooldown(
    dependabot: dict[str, Any], config: dict[str, Any]
) -> None:
    assert dependabot["cooldown"]["default-days"] == 7
    # Dependabot updates every package, inspect-ai included.
    assert not dependabot.get("ignore"), dependabot["ignore"]
    # Dependabot's cooldown counts whole days, so it leaves the in-house
    # (false) and "6 hours" entries to uv. Dated entries are locked by hand.
    exempt = exempt_packages(config)
    assert sorted(dependabot["cooldown"]["exclude"]) == exempt
    # The exempt packages have their own group, listed before the catch-all.
    groups = dependabot["groups"]
    assert list(groups) == ["six-hour-cooldown", "python-packages"]
    assert sorted(groups["six-hour-cooldown"]["patterns"]) == exempt
    assert groups["python-packages"]["patterns"] == ["*"]


def test_dependabot_cooldown_matches_pyproject() -> None:
    verify_dependabot_cooldown(dependabot_uv(), uv_config())


def test_dependabot_ignore_is_caught() -> None:
    dependabot = dependabot_uv()
    dependabot["ignore"] = [{"dependency-name": "inspect-ai"}]
    with pytest.raises(AssertionError):
        verify_dependabot_cooldown(dependabot, uv_config())


def test_dependabot_missing_in_house_package_is_caught() -> None:
    dependabot = dependabot_uv()
    dependabot["cooldown"]["exclude"].remove("inspect-ai")
    with pytest.raises(AssertionError):
        verify_dependabot_cooldown(dependabot, uv_config())


def test_python_comes_from_the_shared_actions() -> None:
    direct = [
        (where, step["uses"])
        for where, step in steps()
        if step.get("uses", "").startswith(
            ("astral-sh/setup-uv@", "actions/setup-python@")
        )
    ]
    assert direct == [], "use meridianlabs-ai/actions/install-python-dependencies"


def test_shared_actions_share_one_pinned_commit_and_pin_versions() -> None:
    # One commit for every shared action means one uv.
    shared = [
        (where, step)
        for where, step in steps()
        if step.get("uses", "").startswith(
            tuple(SHARED_ACTIONS + name for name in SHARED_INSTALLERS)
        )
    ]
    assert shared, "no workflow uses the shared install actions"
    refs = {step["uses"].split("@")[1].split()[0] for _, step in shared}
    assert len(refs) == 1, f"shared actions pin different commits: {refs}"
    assert re.fullmatch(r"[0-9a-f]{40}", refs.pop()), "pin a 40-character SHA"
    unlocked = [
        where
        for where, step in shared
        if "install-python-dependencies@" in step["uses"]
        and step["with"]["versions"] not in ("locked", "hashed-requirements")
    ]
    assert unlocked == [], f"use versions: locked or hashed-requirements in {unlocked}"


def test_jobs_that_can_write_use_no_cache() -> None:
    # A cache that a write-capable job restores could run code from a less
    # trusted run. Jobs without permissions get the read-only repo default.
    cached = [
        where
        for where, job, permissions in jobs()
        if permissions == "write-all"
        or "write" in (permissions.values() if isinstance(permissions, dict) else [])
        for step in job.get("steps", [])
        if step.get("uses", "").startswith(
            SHARED_ACTIONS + "install-python-dependencies@"
        )
        and step["with"].get("actions-cache") != "none"
    ]
    assert cached == [], f"use actions-cache: none in {cached}"


def test_ruff_comes_from_uv_lock() -> None:
    # ruff-action installs its own ruff, outside the shared action.
    ruff = [
        w for w, s in steps() if s.get("uses", "").startswith("astral-sh/ruff-action@")
    ]
    assert ruff == [], f"run ruff with uv run --no-sync in {ruff}"


def test_build_toolchain_is_hashed_wheels() -> None:
    hashed = [
        (where, step["with"])
        for where, step in steps()
        if step.get("uses", "").startswith(
            SHARED_ACTIONS + "install-python-dependencies@"
        )
        and step["with"]["versions"] == "hashed-requirements"
    ]
    assert hashed, "no workflow installs the hashed build toolchain"
    wrong = [
        where
        for where, inputs in hashed
        if inputs.get("package-format") != "wheels-only"
        or inputs.get("requirements-file") != BUILD_REQUIREMENTS
    ]
    assert wrong == [], f"use wheels-only and {BUILD_REQUIREMENTS} in {wrong}"


def test_builds_use_the_installed_toolchain() -> None:
    # An isolated build resolves its own build backend, outside the hashes.
    builds = [(w, line) for w, line in run_lines() if re.search(r"-m build\b", line)]
    assert builds, "no workflow builds the package"
    isolated = [(w, line) for w, line in builds if "--no-isolation" not in line.split()]
    assert isolated == [], f"build with --no-isolation in {isolated}"
    uv_build = [
        (w, line) for w, line in run_lines() if re.search(r"\buv build\b", line)
    ]
    assert uv_build == [], f"uv build resolves the build backend in {uv_build}"


def test_publish_jobs_only_upload_the_shared_build() -> None:
    # A job with `id-token: write` only downloads the dist and publishes it.
    # The build runs in the shared workflow, in a job with no publishing
    # credential. A job that calls a shared workflow, such as the docs deploy,
    # has no steps here.
    publishers = [
        (where, job)
        for where, job, permissions in jobs()
        if isinstance(permissions, dict)
        and permissions.get("id-token") == "write"
        and "uses" not in job
    ]
    assert publishers, "no job holds id-token: write"
    wrong = [
        where
        for where, job in publishers
        if len(job["steps"]) != len(PUBLISH_STEPS)
        or not all(
            step.get("uses", "").startswith(prefix)
            for step, prefix in zip(job["steps"], PUBLISH_STEPS, strict=True)
        )
    ]
    assert wrong == [], f"only download the dist and publish it in {wrong}"
    unlinked = [
        where
        for where, job in publishers
        for needs in [job.get("needs", [])]
        if "build" not in ([needs] if isinstance(needs, str) else needs)
        or job["steps"][0].get("with") != DOWNLOAD_INPUTS
    ]
    assert unlinked == [], f"download only the shared build artifact in {unlinked}"
    build = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]["build"]
    assert build["uses"].startswith(SHARED_BUILD), build["uses"]
    ref = build["uses"].split("@")[1].split()[0]
    assert re.fullmatch(r"[0-9a-f]{40}", ref), "pin a 40-character SHA"


def test_releases_publish_only_from_the_release_run() -> None:
    # PyPI and the docs site get only the release that the release-please job
    # created and checked in the same run; its outputs are empty for any other
    # release. No workflow starts on a release event.
    on_release = [
        path.name
        for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
        for workflow in [yaml.safe_load(path.read_text())]
        # PyYAML reads the `on:` key as True.
        for triggers in [workflow.get("on", workflow.get(True))]
        if "release" in ([triggers] if isinstance(triggers, str) else triggers)
    ]
    assert on_release == [], f"publish from the release run, not {on_release}"
    gate = "${{ needs.release-please.outputs.release_created }}"
    # A job that can publish to PyPI or deploy Pages is one of the gated
    # release jobs.
    publishing = {
        where
        for where, job, permissions in jobs()
        if permissions == "write-all"
        or (
            isinstance(permissions, dict)
            and "write" in (permissions.get("id-token"), permissions.get("pages"))
        )
    }
    assert publishing == {"release.yaml:publish", "release.yaml:docs"}, publishing
    release = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]
    gated = ("notify-approval", "release-commit", "build", "publish", "docs")
    ungated = [
        name
        for name in gated
        if release[name].get("if") != gate
        or "release-please" not in release[name]["needs"]
    ]
    assert ungated == [], f"gate {ungated} on {gate}"
    assert "release-commit" in release["build"]["needs"]
    assert release["release-please"]["with"]["approval-ping"] is False
    tag = release["docs"]["with"]["tag"]
    assert tag == "${{ needs.release-please.outputs.tag_name }}", tag


RELEASE_SHA = "a" * 40


@pytest.mark.parametrize(
    ("tag", "tagged", "passes"),
    [
        ("1.2.3", RELEASE_SHA, True),
        ("1.2.3", "b" * 40, False),
        ("1.2.3", "", False),
        ("", RELEASE_SHA, False),
    ],
    ids=["same-commit", "other-commit", "lookup-fails", "no-tag"],
)
def test_release_commit_check(
    tmp_path: pathlib.Path, tag: str, tagged: str, passes: bool
) -> None:
    # The build checks out the run's commit, so the release tag must point at
    # it. A fake gh answers the tag lookup; an empty answer is a failed lookup.
    job = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"][
        "release-commit"
    ]
    [step] = job["steps"]
    assert step["shell"] == "bash"
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        '[ "$*" = "api repos/o/r/commits/tags/1.2.3 --jq .sha" ] || exit 2\n'
        '[ -n "$FAKE_SHA" ] || exit 1\n'
        'echo "$FAKE_SHA"\n'
    )
    gh.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "REPO": "o/r",
        "TAG": tag,
        "SHA": RELEASE_SHA,
        "FAKE_SHA": tagged,
    }
    # GitHub runs `shell: bash` steps as `bash --noprofile --norc -eo pipefail`.
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == passes, result.stdout + result.stderr


def test_build_toolchain_keeps_the_hatchling_cap() -> None:
    def hatchling(requirements: list[str]) -> str:
        [cap] = [r for r in requirements if normalize(r).startswith("hatchling")]
        return cap

    pinned = (REPO / "scripts/build-dist/requirements.in").read_text().splitlines()
    build_system = pyproject()["build-system"]
    assert hatchling(pinned) == hatchling(build_system["requires"])


# pip installs skip uv.lock, so they may only add local packages without their
# dependencies, or install a hashed lock (`-r` or `uv pip sync`).
def test_pip_installs_are_dependency_free_or_hashed() -> None:
    unlocked = [
        (where, line)
        for where, line in run_lines()
        if (re.search(r"\bpip3? install\b", line) and "--no-deps" not in line.split())
        or (
            re.search(r"\bpip sync\b|\bpip3? install\b.* -r\b", line)
            and "--require-hashes" not in line.split()
        )
    ]
    assert unlocked == []


def test_no_workflow_opts_out_of_the_cooldown() -> None:
    floating = [
        (where, line)
        for where, line in run_lines()
        if re.search(r"--exclude-newer(=|\s+)false", line)
    ]
    assert floating == []


@pytest.mark.parametrize("name,inputs", LOCKED_JOBS.items())
def test_locked_jobs_install_from_the_lockfile(
    name: str, inputs: dict[str, str]
) -> None:
    job = yaml.safe_load((WORKFLOWS / "build.yaml").read_text())["jobs"][name]
    installs = [
        step.get("with", {})
        for step in job["steps"]
        if step.get("uses", "").startswith(
            SHARED_ACTIONS + "install-python-dependencies@"
        )
        and step["with"]["versions"] == "locked"
    ]
    assert installs == [inputs]
    assert not [line for line in step_lines(job["steps"]) if line.startswith("uv sync")]


# A bare `uv run` or `uv sync` re-resolves an out-of-date uv.lock and installs
# the result. `uv run --no-project` ignores the project and uv.lock. `--with`
# installs unlocked packages whatever the other flags.
def test_uv_never_relocks() -> None:
    unlocked = [
        (where, line)
        for where, line in run_lines()
        if re.search(r"\buv (run|sync)\b", line)
        and (
            "--with" in line
            or not {"--locked", "--no-sync", "--no-project"} & set(line.split())
        )
    ]
    assert unlocked == []

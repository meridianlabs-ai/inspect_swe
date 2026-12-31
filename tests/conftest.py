import functools
import importlib
import inspect
import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable, List, Literal, TypeVar, cast
from unittest.mock import MagicMock

import pytest
from inspect_ai import eval
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.model._model import _models
from inspect_swe._util import appdirs

pytest_plugins = ["pytester"]


# ---------------------------------------------------------------------------
# Automatically mark every async test function with @pytest.mark.anyio so
# pytest can run it (anyio is registered but requires the marker in strict
# mode). A hookwrapper is required because its setup phase executes *before*
# the anyio plugin's tryfirst pytest_pycollect_makeitem hook, which is where
# anyio looks for the marker. A conftest-level ``pytestmark`` would be too
# late (applied after collection). Mirrors inspect_ai's tests/conftest.py.
# ---------------------------------------------------------------------------
@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makeitem(
    collector: pytest.Module | pytest.Class, name: str, obj: object
) -> Any:
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        pytest.mark.anyio(obj)
    yield


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )
    parser.addoption(
        "--runapi", action="store_true", default=False, help="run API tests"
    )


_HOME_ISOLATION_ROOT: Path | None = None


def pytest_configure(config: pytest.Config) -> None:
    # `minisweagent/__init__.py` mkdir()s its global config directory AT IMPORT, so a
    # fixture cannot get there first -- collection imports the test modules. It honours
    # MSWEA_GLOBAL_CONFIG_DIR, so redirect before anything imports it.
    global _HOME_ISOLATION_ROOT
    _HOME_ISOLATION_ROOT = Path(tempfile.mkdtemp(prefix="inspect-swe-test-home-"))
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(_HOME_ISOLATION_ROOT / "mini-swe-agent")
    # inspect_harbor (test_terminal_bench) caches task downloads under ~/.cache and
    # posts a download count to the Harbor hub unless told otherwise.
    os.environ["INSPECT_HARBOR_CACHE_DIR"] = str(
        _HOME_ISOLATION_ROOT / "inspect-harbor"
    )
    os.environ["INSPECT_HARBOR_NO_TELEMETRY"] = "1"

    config.addinivalue_line("markers", "slow: mark test as slow to run")
    config.addinivalue_line("markers", "api: mark test as requiring API access")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not config.getoption("--runslow"):
        skip_slow = pytest.mark.skip(reason="need --runslow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

    if not config.getoption("--runapi"):
        skip_api = pytest.mark.skip(reason="need --runapi option to run")
        for item in items:
            if "api" in item.keywords:
                item.add_marker(skip_api)

    # Retry tests that hit external services (model providers or a sandbox
    # runtime) up to 3 times: their skip_if_no_* decorator opts them in. The
    # item is passed so expected failures (xfail) run once. Mirrors
    # inspect_ai's tests/conftest.py.
    for item in items:
        if isinstance(item, pytest.Function) and getattr(
            item.obj, "_needs_flaky_retry", False
        ):
            item.obj = flaky_retry(max_retries=3, item=item)(item.obj)


def skip_if_env_var(var: str, exists: bool = True) -> pytest.MarkDecorator:
    """Pytest mark to skip the test if the var environment variable is not defined."""
    condition = (var in os.environ.keys()) if exists else (var not in os.environ.keys())
    return pytest.mark.skipif(
        condition,
        reason=f"Test doesn't work without {var} environment variable defined.",
    )


F = TypeVar("F", bound=Callable[..., Any])


def flaky_retry(
    max_retries: int, item: pytest.Item | None = None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Retry a test that failed for a reason outside our code (copied from inspect_ai).

    A copy of inspect_ai's tests/test_helpers/utils.py ``flaky_retry``, which
    the inspect_ai wheel doesn't ship. conftest applies it to every test whose
    skip_if_no_* decorator marks it as needing a live service. Only sync tests
    are supported: no async test needs it yet.

    ``pytest.skip()``, ``pytest.xfail()`` and ``pytest.exit()`` are deliberate
    outcomes, so these are raised at once, never retried.

    Attempts share the item's pytest-timeout budget. Its signal method (the
    nightly's) arms a one-shot ``ITIMER_REAL`` for the whole item. A retry
    starts only while at least half of that budget is left, and a retry
    that the alarm cut short, whether it raised or returned, reports the
    failure before it, not the timeout or a pass. The timer, not the
    exception, is the signal, because Inspect can catch the alarm inside a
    solver and turn it into an ordinary failed assertion or error log.
    Without that timer (no ``--timeout``, or the thread method) attempts are
    unbounded, as in inspect_ai.

    Args:
        max_retries: Attempts after the first.
        item: The collected item, when known. An item with an ``xfail``
            marker fails without retrying: the failure is expected, and a
            flaky pass on a retry would surface as a hard ``XPASS(strict)``.
    """
    deliberate = (pytest.skip.Exception, pytest.xfail.Exception, pytest.exit.Exception)
    retryable = (Exception, pytest.fail.Exception)

    def expected_to_fail() -> bool:
        return item is not None and item.get_closest_marker("xfail") is not None

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(func):
            raise TypeError(
                f"flaky_retry supports only sync tests, not {func.__qualname__}"
            )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            budget = signal.getitimer(signal.ITIMER_REAL)[0]
            previous: BaseException | None = None
            for attempt in range(max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                except deliberate:
                    raise
                except retryable as ex:
                    left = signal.getitimer(signal.ITIMER_REAL)[0]
                    if budget and not left and previous is not None:
                        raise previous from ex
                    late = left < budget / 2
                    if late or attempt == max_retries or expected_to_fail():
                        raise
                    previous = ex
                else:
                    expired = not signal.getitimer(signal.ITIMER_REAL)[0]
                    if budget and expired and previous is not None:
                        raise previous
                    return result

        return wrapper

    return decorator


def needs_flaky_retry(func: F) -> F:
    """Mark a test that hits a live service for conftest's flaky_retry."""
    func.__dict__["_needs_flaky_retry"] = True
    return func


def skip_if_no_openai(func: F) -> F:
    needs_flaky_retry(func)
    return cast(
        F,
        pytest.mark.skipif(
            importlib.util.find_spec("openai") is None
            or os.environ.get("OPENAI_API_KEY") is None,
            reason="Test requires both OpenAI package and OPENAI_API_KEY environment variable",
        )(func),
    )


def skip_if_no_anthropic(func: F) -> F:
    needs_flaky_retry(func)
    return cast(F, skip_if_env_var("ANTHROPIC_API_KEY", exists=False)(func))


def skip_if_no_google(func: F) -> F:
    needs_flaky_retry(func)
    return cast(F, skip_if_env_var("GOOGLE_API_KEY", exists=False)(func))


def skip_if_github_action(func: F) -> F:
    return cast(F, skip_if_env_var("GITHUB_ACTIONS", exists=True)(func))


def is_docker_available() -> bool:
    """Check if Docker is available on the system."""
    try:
        return (
            subprocess.run(
                ["docker", "--version"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ).returncode
            == 0
        )
    except FileNotFoundError:
        return False


def skip_if_no_docker(func: F) -> F:
    needs_flaky_retry(func)
    return cast(
        F,
        pytest.mark.skipif(
            not is_docker_available(),
            reason="Test doesn't work without Docker installed.",
        )(func),
    )


def is_k8s_available() -> bool:
    """Check if Kubernetes is available on the system.

    Detects Kubernetes by checking if kubectl can connect to a cluster
    by running 'kubectl version --client=false'.
    """
    try:
        return (
            subprocess.run(
                ["kubectl", "version", "--client=false"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,  # Add timeout to prevent hanging
            ).returncode
            == 0
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def skip_if_no_k8s(func: F) -> F:
    """Skip test if we don't have access to a Kubernetes cluster."""
    needs_flaky_retry(func)
    return cast(
        F,
        pytest.mark.skipif(
            not is_k8s_available(),
            reason="Test requires a connection to a Kubernetes cluster.",
        )(func),
    )


def get_available_sandboxes() -> List[Literal["docker", "k8s"]]:
    """Return a list of available sandbox environments.

    This function checks if docker and/or kubernetes are available
    on the system and returns a list of available sandbox types.
    """
    available_sandboxes: list[Literal["docker", "k8s"]] = []

    # Check if Docker is available
    if is_docker_available():
        available_sandboxes.append("docker")

    # Check if Kubernetes is available
    if is_k8s_available():
        available_sandboxes.append("k8s")

    return available_sandboxes


def run_example(
    example: str,
    agent: Literal[
        "claude_code",
        "codex_cli",
        "deepseek_harness",
        "freehand",
        "gemini_cli",
        "grok_build",
        "kimi_code",
        "mini_swe_agent",
        "opencode",
        "pi",
    ],
    model: str,
    sandbox: str | None = None,
    *,
    assert_completed: bool = True,
) -> list[EvalLog]:
    example_file = os.path.join("examples", example)
    task_args: dict[str, str] = {
        "agent": agent,
    }

    if sandbox is not None:
        task_args["sandbox"] = sandbox

    # Bound the agent. These examples are trivial by construction -- guess a
    # number without calling tools, answer "what is 2+2" -- so a run that
    # reaches either limit is a runaway CLI loop, not slow honest work.
    # Nothing else bounds them: the tasks set no limits and the agents'
    # sbox.exec_remote() calls pass no timeout, so the only backstop is the
    # pytest timeout, which reports as an opaque stall (and, under
    # --timeout-method=thread, as a bare "worker crashed"). Seen in
    # meridianlabs-ai/actions run 31968805891, where gemini_cli looped for
    # 9m21s and 1.68M tokens on multiple_attempts before pytest killed it.
    #
    # Both limits earn their place: time catches a wedged process that has
    # stopped generating, tokens cap the cost of one that has not.
    #
    # The token ceiling is deliberately loose. It is shared by every example
    # (system_explorer and web_search are genuinely multi-turn), and cached
    # reads count toward it -- they were 1.4M of that 1.68M -- so a tight cap
    # would clip honest runs. 500k still trips a runaway inside ~3 minutes,
    # ahead of the time limit, while sitting well clear of real usage.
    #
    # gemini_cli and mini_swe_agent get double the time. gemini_cli's healthy
    # multi-turn runs (multi_call, skills) already take ~300s, so any burst of
    # Gemini API retries pushes it over the limit and fails the run with a
    # truncated transcript rather than an obvious timeout (e.g.
    # meridianlabs-ai/actions run 33373083766, where 8 HTTP retries left only
    # 1 of the expected 4+ user messages). mini_swe_agent reached the same
    # regime with gpt-5-mini: it drives ~10 sequential reasoning calls for the
    # four multi_call questions, healthy runs range 95-200s, and run
    # 34455110720 hit 300s with the same 8-retry / 1-user-message signature.
    # The allowance is keyed on the agent, not the example, so it deliberately
    # widens the runaway window for every mini_swe_agent example (as it
    # already does for gemini_cli).
    #
    # 600s leaves ~300s under the nightly's 900s pytest --timeout, but the
    # margin is thinner than it looks: Inspect starts the sample clock after
    # sandbox init, so docker pull/start/teardown come out of that 300s, and
    # scoring gets a further time_limit / 2. That scoring grant is moot today
    # (no example defines a scorer), but adding one would put the worst case
    # at exactly 900s -- revisit the limits if that happens.
    logs = eval(
        example_file,
        model=model,
        limit=1,
        task_args=task_args,
        time_limit=600 if agent in ("gemini_cli", "mini_swe_agent") else 300,
        token_limit=500_000,
    )

    # Every caller gets the completion check, because a run that did not
    # actually finish is never a result worth asserting on: a sample cut short
    # by a limit or an error, a task that failed outright, a sample the agent
    # never answered (the two helpers below say what each check is for). Left
    # to the individual tests it either surfaces as a misleading downstream
    # assertion (the multi_call solver only copies the agent's messages back
    # after all four turns, so a truncated sample reports a bare
    # "assert 1 >= 4") or as a vacuous pass. On 2026-09-15
    # test_gemini_cli_web_search ran 604.81s against its 600s time limit and
    # still reported green, because the one search call it asserts on had
    # already happened before the limit hit.
    # A test that legitimately expects a limit passes assert_completed=False.
    if assert_completed:
        for log in logs:
            for sample in assert_eval_completed(log):
                assert_agent_turn(sample)

    return logs


def assert_agent_turn(sample: EvalSample) -> None:
    """Fail loudly if the agent never answered.

    Every example is an agent turn -- the solver is the CLI agent itself, or
    (multi_call, image_input) a solver that runs it -- so a sample with no
    assistant message is a run where the agent never took one. None of them
    expects zero turns. Inspect records such a sample as a plain success, with
    no limit and no error, so a test that checks only `log.samples` passes on
    it.
    """
    assert any(
        isinstance(message, ChatMessageAssistant) for message in sample.messages
    ), "sample has no assistant message: the agent never took a turn"


def assert_eval_completed(log: EvalLog) -> list[EvalSample]:
    """Fail loudly unless the eval and every sample in it ran to completion.

    Returns the samples, so callers can keep asserting on them.

    The three checks catch three different failures, and none of them covers
    another:

    - `log.status` is the *task* verdict. It is "error" when the task itself
      raised or when enough samples errored to trip `fail_on_error`
      (`_should_eval_fail` in `inspect_ai/_eval/task/error.py`, applied in
      `_eval/task/run.py`); these tests never pass `fail_on_error`, so the
      default applies and a single errored sample is enough. A task
      failure that happens before the log is opened (unresolvable model, a
      sandbox that will not build) raises out of `eval()` instead, so it
      already fails loudly.
    - `log.samples` can be empty on a non-success log, which used to reach the
      caller as a bare `assert log.samples` with no explanation of what broke.
    - Neither status check sees a *limit*. A sample cut short by its time or
      token limit is recorded with `sample.limit` set, no error, and a task
      status of "success" -- that is the false pass this suite kept hitting.
    """
    # `log.error` carries the traceback and an ANSI-rendered copy of it as
    # well; only the message belongs in an assertion, the rest is in the log.
    assert log.status == "success", f"eval did not complete: status={log.status}" + (
        f", error={log.error.message}" if log.error is not None else ""
    )
    assert log.samples, f"eval reported {log.status} with no samples"
    for sample in log.samples:
        assert sample.limit is None, (
            f"sample hit a {sample.limit.type} limit ({sample.limit.limit})"
        )
        assert sample.error is None, (
            f"sample errored: {sample.error.message}\n{sample.error.traceback}"
        )
    return log.samples


# inspect_swe asks api.github.com for Codex, OpenCode and Pi releases, with a token
# only if GITHUB_TOKEN or GH_TOKEN is set; unauthenticated calls are limited to
# 60 per hour per IP, which a shared runner can use up
_GITHUB_RATE_LIMIT = "'403 rate limit exceeded' for url 'https://api.github.com/"


def skip_if_github_rate_limited(message: str | None) -> None:
    """Skip the test if `message` (an error message) is a GitHub API rate limit."""
    if message and _GITHUB_RATE_LIMIT in message:
        pytest.skip(f"GitHub API rate limit: {message}")


def skip_if_eval_github_rate_limited(log: EvalLog) -> None:
    """Skip the test if the eval or any of its samples hit a GitHub API rate limit.

    An agent install that fails inside a sample (Pi's, for one) records the
    error on the sample, so `log.error` alone can miss it.
    """
    skip_if_github_rate_limited(log.error.message if log.error else None)
    for sample in log.samples or []:
        skip_if_github_rate_limited(sample.error.message if sample.error else None)


# --- Wheels cache utilities ---


@pytest.fixture
def wheels_cache_cleanup() -> Any:
    """Fixture that redirects wheels cache to a temp directory for test isolation.

    Tests using this fixture will have their cache operations isolated from the
    real cache directory. The temp directory is automatically cleaned up after
    the test completes (even if it fails).
    """
    import shutil
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    # Create temp directory for test cache
    temp_dir = Path(tempfile.mkdtemp(prefix="wheels_cache_test_"))

    def mock_cache_dir(package_name: str) -> Path:
        safe_name = package_name.replace("-", "_").replace(".", "_")
        cache_path = temp_dir / f"{safe_name}-wheels"
        cache_path.mkdir(parents=True, exist_ok=True)
        return cache_path

    with patch("inspect_swe._util.agentwheel._wheels_cache_dir", mock_cache_dir):
        yield temp_dir

    # Cleanup temp directory (runs even if test fails)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_pip_download_failure() -> Any:
    """Fixture to mock pip download network failures.

    Mocks both the cache read (to force download) and subprocess.run (to simulate failure).
    """
    from unittest.mock import patch

    # Mock cache to return None (force download path)
    with (
        patch("inspect_swe._util.agentwheel.read_cached_wheels", return_value=None),
        patch(
            "inspect_swe._util.agentwheel.importlib.util.find_spec",
            return_value=MagicMock(),
        ),
    ):
        # Mock subprocess.run to simulate pip download failure
        with patch("inspect_swe._util.agentwheel.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stderr="ERROR: Could not find a version that satisfies the requirement (network error)",
            )
            yield mock_run


@pytest.fixture(autouse=True)
def fresh_concurrency_registry() -> Iterator[None]:
    """Reset inspect_ai's process-global concurrency registry before each test.

    Registry entries (e.g. a model's connection limiter) wrap anyio
    primitives bound to the backend they were created under, so a test that
    generates under asyncio would leave a limiter that the same test's trio
    variant then reuses and crashes on ("no running event loop"). Mirrors
    inspect_ai's own test setup.
    """
    from inspect_ai.util._concurrency import init_concurrency

    init_concurrency()
    yield


@pytest.fixture(autouse=True)
def _models_stay_out_of_later_tests() -> Iterator[None]:
    """Drop inspect_ai's memoized models after each test.

    `get_model()` memoizes on the model name and its explicit arguments, but a
    provider reads its API key from the environment when it is built. A test that
    sets `OPENAI_API_KEY=test` and runs `openai/gpt-5.5` leaves that model, fake key
    and all, in the cache after monkeypatch restores the environment, and a later
    test on the same xdist worker that asks for `openai/gpt-5.5` reuses it and gets
    401 from the provider -- an order-dependent failure in the nightly suite.
    """
    try:
        yield
    finally:
        _models.clear()


@pytest.fixture(autouse=True, scope="session")
def _package_dirs_stay_out_of_the_real_home() -> Iterator[None]:
    """Redirect the package cache/data roots so the suite never writes into $HOME.

    Agent binaries, wheels, node and ripgrep all resolve their download directory
    through `appdirs.package_cache_dir`, which `mkdir(parents=True)`s eagerly -- so
    merely *resolving* a path creates it. A test that mocks the installer but not the
    resolution still writes `~/.cache/inspect_swe/...` on the developer's machine.

    The patch goes on `user_cache_path`/`user_data_path` as imported into
    `_util.appdirs`, NOT on `package_cache_dir` itself: eleven modules do
    `from .._util.appdirs import package_cache_dir`, so each holds its own reference and
    patching that name would miss every one of them. Patching platformdirs' entry points
    inside the one module that calls them covers all callers however they imported.

    Setting `XDG_CACHE_HOME` would also work on Linux, and only on Linux: platformdirs
    resolves macOS caches to `~/Library/Caches` and ignores XDG, so that variant would
    look green in CI while still writing to a developer's home.
    """
    root = Path(tempfile.mkdtemp(prefix="inspect-swe-test-dirs-"))
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(appdirs, "user_cache_path", lambda _package: root / "cache")
    monkeypatch.setattr(appdirs, "user_data_path", lambda _package: root / "data")
    try:
        yield
    finally:
        monkeypatch.undo()
        shutil.rmtree(root, ignore_errors=True)


def pytest_unconfigure(config: pytest.Config) -> None:
    if _HOME_ISOLATION_ROOT is not None:
        shutil.rmtree(_HOME_ISOLATION_ROOT, ignore_errors=True)

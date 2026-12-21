"""flaky_retry, which conftest applies to tests that hit live services."""

import time
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import flaky_retry, needs_flaky_retry


def fail_until(passes_on: int) -> tuple[list[int], Any]:
    calls: list[int] = []

    def test() -> str:
        calls.append(1)
        assert len(calls) >= passes_on, f"attempt {len(calls)}"
        return "passed"

    return calls, test


def test_retries_until_pass() -> None:
    calls, test = fail_until(passes_on=3)
    assert flaky_retry(max_retries=3)(test)() == "passed"
    assert len(calls) == 3


def test_raises_last_failure_when_retries_run_out() -> None:
    calls, test = fail_until(passes_on=10)
    with pytest.raises(AssertionError, match="attempt 4"):
        flaky_retry(max_retries=3)(test)()
    assert len(calls) == 4


def test_no_retry_once_deadline_is_spent() -> None:
    calls, test = fail_until(passes_on=3)
    with pytest.raises(AssertionError, match="attempt 1"):
        flaky_retry(max_retries=3, deadline=0)(test)()
    assert len(calls) == 1


def test_retries_pytest_fail() -> None:
    calls: list[int] = []

    def test() -> None:
        calls.append(1)
        if len(calls) < 2:
            pytest.fail("flaky")

    flaky_retry(max_retries=3)(test)()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "outcome, exception",
    [(pytest.skip, pytest.skip.Exception), (pytest.xfail, pytest.xfail.Exception)],
)
def test_skip_and_xfail_are_not_retried(outcome: Any, exception: Any) -> None:
    calls: list[int] = []

    def test() -> None:
        calls.append(1)
        outcome("deliberate")

    with pytest.raises(exception):
        flaky_retry(max_retries=3)(test)()
    assert len(calls) == 1


def test_rejects_async_test() -> None:
    async def test() -> None:
        pass

    with pytest.raises(TypeError, match="only sync tests"):
        flaky_retry(max_retries=3)(test)


def test_no_retry_that_would_outlast_deadline() -> None:
    # The first attempt takes 0.2 s of a 0.3 s deadline, so a second one
    # would not fit.
    calls: list[int] = []

    def test() -> None:
        calls.append(1)
        time.sleep(0.2)
        raise AssertionError(f"attempt {len(calls)}")

    with pytest.raises(AssertionError, match="attempt 1"):
        flaky_retry(max_retries=3, deadline=0.3)(test)()
    assert len(calls) == 1


def test_exit_is_not_retried() -> None:
    calls: list[int] = []

    def test() -> None:
        calls.append(1)
        pytest.exit("quit", returncode=3)

    with pytest.raises(pytest.exit.Exception) as exited:
        flaky_retry(max_retries=3)(test)()
    assert exited.value.returncode == 3
    assert len(calls) == 1


def test_signal_timeout_is_not_retried(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first attempt hangs past a 1 s pytest-timeout; a retry would pass.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))
    pytester.makepyfile(
        """
        import time
        from tests.conftest import flaky_retry

        calls = []

        @flaky_retry(max_retries=3)
        def test_hangs_once():
            calls.append(1)
            print(f"attempt {len(calls)}")
            if len(calls) == 1:
                time.sleep(30)
        """
    )
    result = pytester.runpytest_subprocess(
        "-s", "-p", "no:cacheprovider", "--timeout=1", "--timeout-method=signal"
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*Timeout (>1.0s) from pytest-timeout*"])
    result.stdout.no_fnmatch_line("*attempt 2*")


# End to end: conftest wraps a test its decorator marked, so this one fails
# twice and then passes.
_conftest_attempts: list[int] = []


@needs_flaky_retry
def test_conftest_retries_marked_test() -> None:
    _conftest_attempts.append(1)
    assert len(_conftest_attempts) == 3


# An xfail test runs once: this one would pass on a retry, which strict xfail
# reports as a hard XPASS(strict) failure.
_xfail_attempts: list[int] = []


@needs_flaky_retry
@pytest.mark.xfail(strict=True)
def test_conftest_runs_xfail_test_once() -> None:
    _xfail_attempts.append(1)
    assert len(_xfail_attempts) >= 2

"""flaky_retry, which conftest applies to tests that hit live services."""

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


def test_exit_is_not_retried() -> None:
    calls: list[int] = []

    def test() -> None:
        calls.append(1)
        pytest.exit("quit", returncode=3)

    with pytest.raises(pytest.exit.Exception) as exited:
        flaky_retry(max_retries=3)(test)()
    assert exited.value.returncode == 3
    assert len(calls) == 1


# The item's pytest-timeout is generous, so the alarm can't land in pytest or
# Inspect startup on a loaded machine; each test shortens the armed timer
# where it wants the alarm. The parent's own timeout stops a stalled child.
def run_under_signal_timeout(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, source: str
) -> pytest.RunResult:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))
    pytester.makepyfile(source)
    return pytester.runpytest_subprocess(
        "-s",
        "-p",
        "no:cacheprovider",
        "--timeout=60",
        "--timeout-method=signal",
        timeout=180,
    )


def test_signal_timeout_is_not_retried(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first attempt hangs past the pytest-timeout; a retry would pass.
    result = run_under_signal_timeout(
        pytester,
        monkeypatch,
        """
        import signal
        import time
        from tests.conftest import flaky_retry

        calls = []

        @flaky_retry(max_retries=3)
        def test_hangs_once():
            calls.append(1)
            print(f"attempt {len(calls)}")
            if len(calls) == 1:
                signal.setitimer(signal.ITIMER_REAL, 0.5)
                time.sleep(30)
        """,
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*Timeout (>60.0s) from pytest-timeout*"])
    result.stdout.no_fnmatch_line("*attempt 2*")


def test_no_retry_after_inspect_catches_timeout(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inspect catches the alarm inside the solver, so the test fails on an
    # error log, not the timeout; a retry would pass with no alarm left.
    result = run_under_signal_timeout(
        pytester,
        monkeypatch,
        """
        import signal
        import time
        from inspect_ai import Task, eval
        from inspect_ai.dataset import Sample
        from inspect_ai.solver import solver
        from tests.conftest import flaky_retry

        calls = []

        @solver
        def sleeper():
            async def solve(state, generate):
                print(f"solver ran on attempt {len(calls)}")
                if len(calls) == 1:
                    signal.setitimer(signal.ITIMER_REAL, 0.5)
                    time.sleep(30)
                return state
            return solve

        @flaky_retry(max_retries=3)
        def test_eval_hangs_once():
            calls.append(1)
            print(f"attempt {len(calls)}")
            [log] = eval(
                Task(dataset=[Sample(input="hi")], solver=sleeper()),
                model="mockllm/model",
                display="none",
            )
            assert log.status == "success", "eval errored"
        """,
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["solver ran on attempt 1", "*eval errored*"])
    result.stdout.no_fnmatch_line("*attempt 2*")


def test_retry_cut_short_by_timeout_reports_previous_failure(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fast first failure, then a retry that outlasts the item's timeout:
    # the useful first failure is reported, not the timeout.
    result = run_under_signal_timeout(
        pytester,
        monkeypatch,
        """
        import signal
        import time
        from tests.conftest import flaky_retry

        calls = []

        @flaky_retry(max_retries=3)
        def test_slow_retry():
            calls.append(1)
            print(f"attempt {len(calls)}")
            if len(calls) == 2:
                signal.setitimer(signal.ITIMER_REAL, 0.5)
                time.sleep(30)
            raise AssertionError(f"failure {len(calls)}")
        """,
    )
    result.assert_outcomes(failed=1)
    # The timeout is shown as the cause of the failure that is reported.
    result.stdout.fnmatch_lines(
        [
            "attempt 2",
            "*Timeout (>60.0s) from pytest-timeout*",
            "E *AssertionError: failure 1",
        ]
    )
    result.stdout.no_fnmatch_line("*attempt 3*")


def test_retry_that_swallows_timeout_reports_previous_failure(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The retry catches the alarm and returns normally, as Inspect can when
    # it logs the error: that is not a pass, so the first failure is reported.
    result = run_under_signal_timeout(
        pytester,
        monkeypatch,
        """
        import signal
        import time
        from tests.conftest import flaky_retry

        calls = []

        @flaky_retry(max_retries=3)
        def test_retry_swallows_timeout():
            calls.append(1)
            print(f"attempt {len(calls)}")
            if len(calls) == 1:
                raise AssertionError("failure 1")
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            try:
                time.sleep(30)
            except BaseException:
                print("timeout swallowed")
        """,
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["timeout swallowed", "E *AssertionError: failure 1"])
    result.stdout.no_fnmatch_line("*attempt 3*")


def test_late_retry_is_declined(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first attempt fails with less than half of the item's timeout left,
    # too little for a retry to finish: that failure is reported at once.
    result = run_under_signal_timeout(
        pytester,
        monkeypatch,
        """
        import signal
        from tests.conftest import flaky_retry

        calls = []

        @flaky_retry(max_retries=3)
        def test_fails_late():
            calls.append(1)
            print(f"attempt {len(calls)}")
            signal.setitimer(signal.ITIMER_REAL, 20)
            raise AssertionError(f"failure {len(calls)}")
        """,
    )
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["E *AssertionError: failure 1"])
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

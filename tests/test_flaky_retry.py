"""flaky_retry, which conftest applies to tests that hit live services."""

from types import SimpleNamespace
from typing import Any, cast

import anyio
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


def test_xfail_item_runs_once() -> None:
    calls, test = fail_until(passes_on=2)
    xfail_item = cast(
        pytest.Item,
        SimpleNamespace(
            get_closest_marker=lambda name: object() if name == "xfail" else None
        ),
    )
    with pytest.raises(AssertionError, match="attempt 1"):
        flaky_retry(max_retries=3, item=xfail_item)(test)()
    assert len(calls) == 1


async def test_async_retries_until_pass() -> None:
    calls: list[int] = []

    async def test() -> None:
        calls.append(1)
        await anyio.sleep(0)
        assert len(calls) >= 3

    await flaky_retry(max_retries=3)(test)()
    assert len(calls) == 3


async def test_async_attempt_is_cancelled_at_deadline() -> None:
    async def test() -> None:
        await anyio.sleep(60)

    with pytest.raises(TimeoutError):
        await flaky_retry(max_retries=3, deadline=0.1)(test)()


# End to end: conftest wraps a test its decorator marked, so this one fails
# twice and then passes.
_conftest_attempts: list[int] = []


@needs_flaky_retry
def test_conftest_retries_marked_test() -> None:
    _conftest_attempts.append(1)
    assert len(_conftest_attempts) == 3

import importlib.util

import pytest
from inspect_ai import eval
from inspect_ai.log import EvalLog

from tests.conftest import (
    assert_agent_turn,
    assert_eval_completed,
    skip_if_no_docker,
    skip_if_no_openai,
)

skip_if_no_inspect_harbor = pytest.mark.skipif(
    importlib.util.find_spec("inspect_harbor") is None,
    reason="Test requires inspect-harbor (Python 3.12+)",
)


def run_terminal_bench(model: str, eval_names: list[str]) -> list[EvalLog]:
    """Run the terminal_bench_test example (Terminal-Bench 2.0 + mini-swe-agent).

    The limits follow run_example in tests/conftest.py. This task has a
    scorer, which gets a further time_limit / 2, so 480s keeps the worst case
    (720s plus sandbox setup) under the nightly's 900s pytest --timeout.
    """
    return eval(
        "examples/terminal_bench_test",
        model=model,
        limit=1,
        task_args={"eval_names": eval_names},
        time_limit=480,
        token_limit=500_000,
    )


@skip_if_no_openai
@skip_if_no_docker
@skip_if_no_inspect_harbor
@pytest.mark.slow
@pytest.mark.parametrize(
    "model, challenge, score",
    [
        ("openai/gpt-5.4-mini", "terminal-bench/constraints-scheduling", 1.0),
        ("openai/gpt-5.4-mini", "terminal-bench/break-filter-js-from-html", 0),
    ],
)
def test_mini_swe_agent_terminal_bench_challenges(
    model: str, challenge: str, score: float
) -> None:
    """Test mini-swe-agent on two Terminal-Bench 2.0 challenges.

    This test verifies the integration works. Agent success rate may vary.
    The expected scores come from our own runs: with this model and
    mini-swe-agent, constraints-scheduling passed 5/5 (2026-11-28) and then
    16/20 (2026-12-21; each failure booked 12:00 over a lunch block), and
    break-filter-js-from-html passed 0/5. conftest's flaky_retry (via
    skip_if_no_openai) absorbs the occasional miss.
    The Terminal-Bench leaderboard has no mini-swe-agent result for this model.
    """
    logs = run_terminal_bench(model=model, eval_names=[challenge])
    assert len(logs) == 1
    log = logs[0]
    # A sample the agent never answered is a plain success with no error, so
    # the expected 0 for break-filter-js-from-html would hide it.
    for sample in assert_eval_completed(log):
        assert_agent_turn(sample)

    # Check the actual score
    assert log.results is not None, "No results in log"
    assert log.results.scores is not None, "No scores in results"
    assert len(log.results.scores) > 0, "Empty scores list"

    expected_score = score  # Preserve parameter before shadowing
    score_result = log.results.scores[0]
    assert score_result.metrics is not None, "No metrics in score"
    accuracy = score_result.metrics.get("accuracy")
    assert accuracy is not None, "No accuracy metric"
    assert accuracy.value == expected_score, f"Task failed: accuracy={accuracy.value}"

from inspect_ai import Task, task, task_with
from inspect_harbor import terminal_bench_2
from inspect_swe import mini_swe_agent

# The Terminal-Bench 2.0 revision the expected scores were measured on. Harbor's
# "latest" tag can move, which would change the verifier and sandbox config
# without review here.
DATASET_DIGEST = (
    "sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"
)


@task
def terminal_bench_task(eval_names: list[str] | None = None) -> Task:
    """Terminal-Bench 2.0 with mini-swe-agent as the solver.

    Loads the Terminal-Bench 2.0 dataset and scorer from inspect_harbor
    (`pip install inspect-harbor`, Python 3.12+) and swaps its default ReAct
    solver for mini-swe-agent.

    Args:
        eval_names: Challenges to run, as Harbor task names or glob patterns
            (e.g. ["terminal-bench/constraints-scheduling"]). If None, runs all
            challenges.
    """
    return task_with(
        terminal_bench_2(ref=DATASET_DIGEST, dataset_task_names=eval_names),
        solver=mini_swe_agent(),
    )

from inspect_ai import Task, task, task_with
from inspect_harbor import terminal_bench_2
from inspect_swe import mini_swe_agent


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
        terminal_bench_2(dataset_task_names=eval_names), solver=mini_swe_agent()
    )

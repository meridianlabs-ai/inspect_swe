# AGENTS.md

This file provides guidance to AI coding agents working in this repository.

## Build/Lint/Test Commands

- Install dev environment: `uv sync --locked --extra dev` (uv 0.13.4 or later)
- Format, lint, and type check: `make check` (runs `ruff format`, `ruff check --fix`, `mypy`)
- Run fast tests: `make test` (or `pytest`)
- Run a single test: `pytest tests/test_file.py::test_name -v`

## Type Checking

- mypy runs with `strict = true` over `src` and `tests`. All functions need type annotations, and an unused `type: ignore` comment is a hard error (`warn_unused_ignores`).
- CI installs the mypy that `uv.lock` pins, so a mypy release reaches CI only through a `uv.lock` update (usually a Dependabot PR). If the mypy check fails on a line your diff didn't touch, check whether `main` has the same failure before debugging your change — and if so, fix it in your PR and note that it was pre-existing.

## Dependencies

- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`; CI fails on a stale lock. Don't override the 7-day `exclude-newer` cooldown.
- Every other dependency rule and procedure (the lock file, the cooldown, the build toolchain) is in [DEPENDENCIES.md](https://github.com/meridianlabs-ai/actions/blob/main/DEPENDENCIES.md) in meridianlabs-ai/actions. Read it before you change dependencies, `[tool.uv]` or `.github/dependabot.yml`.

## Test Suite Topology

- Two opt-in gates skip tests by default: `--runslow` (integration tests that drive real agents end-to-end) and `--runapi` (tests needing model API access). PR CI runs only the fast suite; the slow suite runs nightly via `meridianlabs-ai/actions` ("Inspect SWE Nightly Tests").
- Slow tests call real model APIs (skipped without the relevant `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`GOOGLE_API_KEY`) and need a sandbox: docker and/or k8s are auto-detected from your environment and sandbox-dependent tests are parametrized over whatever is available. `pytest --co` shows what would actually run.
- A test whose `skip_if_no_<provider>`/`skip_if_no_docker`/`skip_if_no_k8s` decorator marks it as live is retried up to 3 times by `tests/conftest.py` (`flaky_retry`, as in inspect_ai); `pytest.skip()`/`xfail` outcomes are never retried.
- The end-to-end example tests all route through the `run_example` helper in `tests/conftest.py`, which bounds each eval with `time_limit` and `token_limit` (see the comments there for the rationale before changing them). The nightly runs pytest with `--timeout=900`, so any per-eval time limit must stay comfortably under that or a timeout surfaces as an opaque pytest kill instead of a clean eval failure.

## Pull Requests

- Title PRs as Conventional Commits (`<type>: <description>`)—we squash-merge, so the PR title becomes the commit message that drives releases; `pr-title-lint` enforces it
- `feat:`/`fix:` are for user-facing changes only: they headline the release notes and bump the version. `perf:`/`revert:` also appear in the notes (no bump); `docs:`, `refactor:`, `chore:`, `build:`, `ci:`, `test:`, `style:` are hidden
- In the description part of the title, state the user-facing outcome — the problem a user hit or the capability they gain — not the mechanism of the fix: `fix: agent hang when sandbox startup races container pull`, not `fix: add lock around container init`. For changes with no user-facing outcome (refactoring, CI, docs), describe the change itself.
- Body lines starting with `<type>:` are parsed as extra changelog entries—don't begin description lines with a conventional-commit prefix unless that's intended
- Never edit `CHANGELOG.md`, version numbers, or `.release-please-manifest.json`—Release Please owns them
- **Tests run.** Before opening any PR, run the tests that cover your change, including those behind the opt-in gates (`--runslow`, `--runapi`) and those that need a sandbox, with the keys and sandbox described in "Test Suite Topology" above. The PR description must state that you ran them, name them, and give their results. A PR without that statement is not ready for review.
- Before opening a non-trivial PR, run at least one code review pass in a fresh context (e.g. `/code-review` or a subagent that hasn't seen the authoring conversation) using a frontier-class model — the authoring context is blind to its own assumptions, and in our experience reviews from small fast-tier models rarely surface real issues. Fix or explicitly dismiss each finding before opening the PR, and disclose the pass in the description (see "Agent Review Disclosure" below).
- After opening a PR, don't stop at creation: watch its checks (`gh pr checks <number> --watch`) until they complete, report the outcome, and investigate and fix any failures. If the branch falls behind `main`, update it so CI runs against current code.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for full guidelines

## Agent Guardrails

- **Credential boundary**: treat the evaluated sandbox as untrusted. By default, bridge-owned model-provider credentials never enter it—only the dummy key used to authenticate with the in-sandbox model bridge reaches inference. A `claude_code(env=...)` caller can explicitly override its environment, including `ANTHROPIC_AUTH_TOKEN`, so caller-provided credentials must be treated as sandbox-exposed. Other real credentials (e.g. MCP auth headers) may enter the sandbox for transport, but must stay outside every model- and tool-readable path.
- **New agents**: a PR that adds a coding agent must satisfy the checklist in [contributing/agents.md](contributing/agents.md), including sub-agent/utility classification, transcript spans, and the `docs/sub-agent-context.qmd` row. Reviewers apply the same checklist.
- **Public API evolution**: add new parameters at the end of the signature, using `Literal` types with runtime validation for constrained options. Renaming or removing a released parameter needs a `**deprecated_args: Unpack[...]` shim; new public surface needs a concrete use case first.

## Agent Review Disclosure

When an AI agent authored or co-authored a change, include an `### Agent review` section in the PR description summarizing the pre-PR review passes described above: what model/tool reviewed, whether the review ran in a fresh context and/or on a different model from the author, how many passes, and the findings — issues found, which were fixed, and which were dismissed with a one-line reason each. Maintainers weight the disclosed reviewer model and pass count when deciding how much independent review a PR still needs. If no review pass was run, say so explicitly — never report a review that didn't happen; a content-free claim ("reviewed, looks good") is worse than disclosing none. Example:

```
### Agent review
- Reviewer: Claude Fable 5 via /code-review (fresh context), 2 passes
- Findings: 3 — 2 fixed, 1 dismissed (flagged a missing None check that is
  guarded upstream)
```

## Reviewing other people's pull requests

Unless a maintainer asked for your review, submit any review on someone else's pull request as a **Comment**, never **Approve** or **Request changes**. In this repository those are maintainer decisions: a non-maintainer's verdict doesn't count toward merging and misleads the author about where their PR stands. Put any confirmation or concern in the comment text, and say that you are an AI agent and not a maintainer. This does not apply to agents acting for project maintainers.

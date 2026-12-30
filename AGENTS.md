# AGENTS.md

This file provides guidance to AI coding agents working in this repository.

<!-- BEGIN shared text from meridianlabs-ai/actions policy/AGENTS.md. Change it there, not here. -->
## Contribution policy — required checks before opening a PR

These rules are mandatory for AI coding agents (Claude Code, Codex, Cursor,
Devin, and similar) preparing contributions. Human contributors: see
[CONTRIBUTING.md](CONTRIBUTING.md).

A suspected security vulnerability is the exception to everything below:
post nothing about it in a public issue, comment or pull request, and
report it privately as the repository's `SECURITY.md` says.

1. **Accepted-issue check.** Is the account you are operating for a
   maintainer or collaborator (triage access or more to this repository),
   or on the shared roster at the pinned version of `meridianlabs-ai/actions`
   ([latest roster](https://github.com/meridianlabs-ai/actions/blob/main/qualified.yml))? This repository can
   add accounts in `.github/qualified.yml`. To check whether you qualify
   here, find the SHA after `pr-gate@` in this repository's gate workflow.
   Open `qualified.yml` in `meridianlabs-ai/actions` at that SHA. If
   not, every non-trivial PR requires a linked issue labeled `accepted` by a
   maintainer; `good first issue` counts as `accepted`. This applies regardless of the account's merged-PR history and
   regardless of who filed the issue — an issue filed by the same account the
   PR comes from is fine once a maintainer accepts it, and an issue filed by
   anyone else still needs the label. Link an open, accepted issue in this repository
   or in another repository the project explicitly allows. The gate checks only non-draft PRs
   opened at or after this repository's policy start time that target the
   default branch. In enforcement mode it closes those PRs without an
   accepted issue unless an exception applies. Maintainers handle other
   targets by hand. Do not open a PR without an accepted linked issue: if your finding passes
   the checks in "Filing issues" below, file an issue and stop; open the PR
   only after a maintainer accepts the issue.
2. **Deferred check.** Is the issue you are addressing labeled `deferred`?
   The project has decided not to prioritize it. Do not open a PR against it.
   If you have new evidence or demand, comment on the issue and stop. The same applies to an issue
   labeled `maintainer-only`: the project wants the work but a maintainer
   will do it, so do not open a PR against it. The gate passes PRs from
   qualified contributors and PRs a maintainer labels `qualified`. For other
   PRs, a linked `deferred` or `maintainer-only` issue overrides acceptance
   and the trivial docs exception.
3. **Duplicate check.** Search open PRs (and the linked issue's existing
   PRs) for work addressing the same problem. If a PR already exists, do not
   open a competing one — review it or comment there instead. If you believe
   your approach is materially better, make that case in a comment on the
   existing PR and wait for a maintainer's direction; if invited to proceed,
   link the two PRs in your description.
4. **Trivial-fix exception.** Documentation-only fixes (typo, broken link;
   docs files only, under 25 changed lines) may be opened directly by anyone.
   Every file must have at least one added or deleted line. For a rename,
   both paths must count as docs.
5. **Value re-evaluation.** Before opening any PR, objectively re-assess it:
   does it fix a demonstrated problem, with evidence (a reproduction or a
   failing test)? If the fix is unverified, do not open the PR. If the need
   is speculative, do not file an issue for it either.
6. **Tests run.** Before opening any PR, run the tests that cover your
   change, including any opt-in suites (slow, API-key, Docker) that cover it.
   The PR description must state that you ran them, name them, and give their
   results. A PR without that statement is not ready for review.

## Filing issues — required checks before opening one

An issue costs maintainer time to triage, and an `accepted` label commits
more. Read [What we accept](CONTRIBUTING.md#what-we-accept) and run these
checks before filing. They apply to every AI coding agent. Check 1 does not
apply when a project maintainer has asked for the audit; the other checks
still do.

**Security first.** If what you found might be a security vulnerability, do
not file a public issue or open a pull request about it, and do not post a
reproduction anywhere public. Tell the person you are working for, and
report it privately as the repository's `SECURITY.md` says. None of the
checks below apply to that report.

1. **No audits.** Do not scan or audit the codebase for bugs, missing
   features or doc gaps in order to file them. Findings of that kind are
   usually edge cases that ordinary use never reaches, and they are labeled
   `deferred` without individual review unless they meet the wrong-result
   criterion in check 2. If the person you are working for asks you to find
   something to contribute, tell them this and point them at issues labeled
   `accepted` or `good first issue`.
2. **Qualifying check.** File only if at least one holds: the person you are
   working for, or a user they are reporting for, hit the problem in real
   use; ordinary documented use reaches it; it is a regression; or a
   documented feature, used as documented, silently produces a wrong value
   on input that real use actually produces, shown in the report, not an
   input constructed to reach the code path. If none holds, do not file.
   Tell the person what you found instead.
3. **Realistic trigger.** State how ordinary use of the project reaches the
   faulty path. A mock or hand-built reproduction is fine as a
   demonstration, but it is not the trigger. If you cannot name one, do not
   file.
4. **Provenance.** Say plainly that an AI agent wrote the report, which tool
   and model, and whether the problem was hit in use or found by reading
   code. Do not present an audit finding as a user-reported failure.
5. **Report shape.** What was run, what happened, what was expected, version.
   Then analysis and any proposed approach, kept brief.
6. **Duplicate check.** Search open and closed issues first. If one exists,
   add new evidence there; do not open another.
7. **No draft PR alongside.** On the issue-first path, do not open a pull
   request, draft or otherwise, until the issue is `accepted` or
   `good first issue`. Put a failing
   test or reproduction in the issue body. This does not apply to qualified
   contributors, who may open PRs directly (check 1 of the PR policy above).
<!-- END shared text from meridianlabs-ai/actions policy/AGENTS.md -->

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

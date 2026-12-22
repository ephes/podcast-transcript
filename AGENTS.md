# Agent Instructions

## Git Commits and Pushes (Required)

- Do **not** run `git commit` or `git push` unless the user explicitly asks you to commit/push.
- If the user does not ask for a commit, leave changes uncommitted and report `git status` plus the exact commands the user can run.

## Project Overview

`podcast-transcript` is a Python CLI tool that downloads/processes audio and generates transcripts
(local backends whisper-cpp (default) and mlx-whisper, API backends Groq and Voxhelm) and exports
multiple formats.

- `src/podcast_transcript/` – library + CLI entry points (`transcribe`, `dote-export`,
  `dote-reading-speed`)
- `docs/architecture.md` – module responsibilities, compatibility rules, refactoring plan
- `tests/` – pytest suite
- `pyproject.toml` / `uv.lock` – packaging + dependencies; pinned Python in `.python-version`

## Common Commands

```bash
uv sync                    # creates .venv with the project and dev dependencies
just lint                  # pre-commit run -a (ruff, ruff-format)
just typecheck             # mypy src/
just test                  # pytest
just check                 # all three
just test-oldest-python    # pytest on Python 3.11 (oldest allowed by requires-python), isolated
uv run pre-commit install
```

The `just` recipes run through `uv run` with the Python from `.python-version`. CI
(`.github/workflows/ci.yml`, manual `workflow_dispatch`) runs `just check` and
`just test-oldest-python`.

## Quality Gates (Required)

A bugfix/feature is not finished (and should not be declared done) unless these pass:

```bash
just lint
just typecheck
just test
```

Without `just`, run the underlying equivalents: `uv run pre-commit run -a`, `uv run mypy src/`, `uv run pytest`.

## Session Completion

- Commit only when the user explicitly asks for a commit, and push only when the user explicitly asks for a push.
- When a push is requested: run the quality gates (`just lint`, `just typecheck`, `just test`) if code changed, then `git pull --rebase`, `git push`, and check that `git status` shows "up to date with origin".
- Leave enough notes for the next session.

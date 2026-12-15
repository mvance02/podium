# Podium Interview Project — Timeboxed Rules

2-hour timebox (10:00–12:00). These rules override global CLAUDE.md where they conflict.

## Source of truth
- Requirements live in `REQUIREMENTS.md`. Re-read it before starting each feature.
- If a requirement is ambiguous, pick the simplest reasonable interpretation, log it in `NOTES.md`, and keep moving. Flag it to the user in one line; do not block.

## Process
- One short plan at the start: features ranked must-have → nice-to-have. No brainstorming/writing-plans skills, no plan mode per feature.
- Build in vertical slices: each feature works end-to-end before starting the next.
- Get a running skeleton first, then add features.
- Subagents only for independent features that touch different files, after the skeleton exists.
- No new dependencies unless they save significant time; justify each in `NOTES.md`.

## Testing (overrides global "no tests by default")
- Add a small number of integration tests covering each must-have feature's happy path and one key edge case.
- Run tests and the app before marking any feature done.

## Git
- Commit after each working feature, conventional commit messages, stage files by name.
- Do not push without asking.

## Decision log
- After each feature or notable choice, append one line to `NOTES.md` under the right section: what, why, tradeoff.
- `NOTES.md` is the script for explaining the work to developers afterwards. Keep it accurate.

## Time checkpoints
- ~10:15 plan done, skeleton started
- ~11:30 stop adding features; finish what's in progress
- ~11:45 README (run instructions), final test run, NOTES.md cleanup

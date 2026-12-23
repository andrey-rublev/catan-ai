# Task 48: reliable game archives on Windows (name `archive_race`)

Read `AGENTS.md`, then `catan/server/history.py`, the `finish` function in `catan/server/app.py`, and
`tests/coach_ui/test_coach.py::test_finished_game_is_archived`. Skip the other docs.
**Keep this very small: about 4% of this week's Codex budget is left, and it has to last until 2026-12-26 21:05.** Aim for under
2%: no redesign, no long exploration, one full test run at the end.

You own: `catan/server/history.py`, `catan/server/app.py` (only `finish` and what it needs), a new `tests/archive_race/`, and
`docs/archive_race.md`. Do not edit any other file, in particular nothing in `catan/rl/`, `catan/engine/`, `catan/bots/`, `web/`,
`checkpoints/` or `tasks/`. Do not contact the PC. Do not work on the Colonist bridge.

## Why
`test_finished_game_is_archived` failed twice for the release_gate agent with `KeyError: 'scores'`, then passed in later runs, and
the saved replay was valid afterwards. The likely cause, read from the code but **not yet reproduced**:

- `finish` saves the replay, then `analyze` saves the same file up to two more times with `temp.replace(dest)` in a worker thread.
- On Windows, a read that collides with that replace can raise `PermissionError`. `load` turns every `OSError` into a 422, so the
  player sees "Unreadable replay" for a good game, and `archives` silently drops the game from the history list and the profile.
- The other direction is worse: if a reader has the file open, `replace` itself can fail. `enrich` only logs that, so the win-chance
  graph or the move review of that game is lost for good.

## Build
1. Reproduce it first with a short stress test: one thread saving, others reading through `load`/`archives` and the export route.
   Report which of the two directions really occurs. If the cause is something else, fix that instead and say so.
2. Fix it at the source with the least code. Reads and replaces of replay files in this process must not collide, for example with
   one lock around only the file read and the replace (not around JSON validation or analysis), plus a short bounded retry on
   `PermissionError` for collisions with other programs such as antivirus. The export route serves the file through `FileResponse`,
   which opens it later: make sure that cannot collide either.
3. A truly invalid or unreadable file must still give 422 and still be skipped in the list, as today. Do not hide other errors.
4. Never block the event loop while waiting: a slow read or retry must not delay moves in running games.

## Verify
- Tests under `tests/archive_race/`, with file names that are unique in the whole repo, under 20 seconds in total. The stress test
  must fail on the old code and pass on the new code; give the failure counts for both in the doc.
- Run `test_finished_game_is_archived` 20 times in a row. Do not change or weaken that test.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes.

## Done when
`docs/archive_race.md` states the confirmed cause, the fix, the before and after counts and anything unverified, in under 40 lines.
End with a one-paragraph summary.

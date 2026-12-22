# Task: app_soak

Read `AGENTS.md`, `docs/play_app.md`, `docs/serve_trader.md` and `docs/portable_app.md`. Skim other docs only when needed.
You own `web/`, `catan/server/`, `packaging/`, `tests/app_soak/` and `docs/app_soak.md`. Do not edit anything under
`catan/rl/`, `catan/engine/`, `catan/bots/`, `checkpoints/` or `tasks/`. If you find a bug there, document it with a
reproduction instead of fixing it. Do not contact the PC, and do not work on the Colonist bridge.
Keep this small: Codex usage is limited this week. No new features and no redesign.

## Why
Coach, tutorial, hot-seat, replays, playback, keyboard and phone layout, puzzles and the negotiating Hard AI
(`v6a-trader`) were built in quick succession by separate agents. Each was tested mostly alone. Browser checks of the Hard AI
trading with a human covered about 20 turns of one game. Find and fix what breaks over whole games and when features meet.

## Build
1. **Server soak** (`python -m catan.server.soak --games N --seed S`, no browser): play complete games through the same
   room/API code the app uses, with a seeded scripted human choosing among the legal actions offered by the view. Cover every
   difficulty, trades on and off, hot-seat with 2+ humans, and the torch and portable Hard AIs. Mix in undo or other room
   actions if the app offers them, save and reload mid-game, a dropped and reconnected client, a stale or duplicate
   request, and an offer answered late. After each step check:
   - revisions only increase, and every reconnect sees the current state;
   - a view never reveals another player's hidden cards;
   - resource and card totals are conserved;
   - the game never waits on nobody, and reaches a winner or the documented turn limit;
   - finished games can be replayed from history to the same final position.
   On failure print the seed, step and action so that it reproduces exactly.
2. **Browser soak**: Playwright plays at least three whole games against Hard AI opponents, to the recap: one at 1440x900 with
   the mouse and the coach on, one at 390x844, one keyboard only. Use Quick or Off playback. Reload once mid-game. Fail on any
   console or page error, a stuck prompt, an unreachable control or horizontal page overflow. Afterwards open the replay,
   the profile and one puzzle in the same session.
3. **Fix** every real defect found in the files you own, smallest correct change first, each with a regression test that
   fails before the fix. Rebuild `web/dist` only if web source changed.

## Verify
- Run at least 200 server-soak games across the configurations above, with counts per configuration in the doc. Report
  honestly any configuration that got fewer games.
- `tests/app_soak/` has file names unique in the whole repo. It holds a short deterministic soak (under 30 seconds) and the
  regression tests. Longer soaks and the browser games stay behind an environment variable. Skip cleanly when a checkpoint
  or Chromium is missing.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options, and
  `packaging/build.py --dry-run` still works.
- Look at the screenshots from the three browser games yourself. Keep at most six in `docs/img/app_soak/`.

## Done when
`docs/app_soak.md` states how to run both soaks, games played per configuration, each defect found (cause, fix, test), defects
left open with reproductions, and what is unverified. If few defects turn up, say so; do not invent work. End with a
one-paragraph summary.

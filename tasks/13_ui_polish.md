# Task: ui_polish

Read `AGENTS.md`, `docs/ui.md` and `docs/trading.md` (if present). You own `web/`, `catan/server/` (UI-facing endpoints only),
`tests/ui_polish/` and `docs/ui_polish.md`. Do not change engine rules or RL code.

## Goal
Make the local "play against the AI" app feel like a finished, premium product, for desktop and phone.

## Build
1. **Review the current app:** start the server and build, then use Playwright (install `playwright` in the venv and the
   Chromium browser) to screenshot a full game flow at 1440×900, 768×1024 and 390×844.
   List the problems you see (layout, contrast, hierarchy, confusing states, slow feedback).
2. **Fix them.** Include:
   - Clear turn and phase guidance and highlighting of legal placements.
   - Readable resource hands and costs.
   - Smooth but restrained animation for dice, builds and robber moves, honouring `prefers-reduced-motion`.
   - AI "thinking" feedback.
   - A readable game log.
   - An end-of-game summary with per-player stats.
   - Difficulty labels that say what each AI is (Easy = random, Medium = strategy bot, Hard = trained AI with search).
   - Full keyboard play, visible focus states, ARIA labels, and contrast at AA or better.
3. **No regressions:** existing tests pass. Add Playwright tests in `tests/ui_polish/` that play an opening and a few turns
   headlessly against bots and check there are no console errors.
4. **Docs:** before and after screenshots saved under `docs/img/ui_polish/` (small PNGs), plus what changed.

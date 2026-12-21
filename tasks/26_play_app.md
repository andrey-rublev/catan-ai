# Task: play_app

Read `AGENTS.md`, `docs/ui.md`, `docs/ui_polish.md`, `docs/coach_ui.md` and `docs/trading.md`. You own `web/`, `catan/server/`,
`tests/play_app/` and `docs/play_app.md`. Another agent is editing `catan/rl/` search code in parallel. Do not edit `catan/rl/`,
`catan/engine/` or `catan/bots/`. Use their public APIs only. All existing tests (including `tests/coach_ui/`) must pass.

## Goal
The end goal of this project is a local app where people play against our AI. Make it easy for a newcomer to start and
pleasant to keep playing:

1. **First-game tutorial:** an optional guided game for new players. Short steps in our own words (never the official rulebook
   text) explain placing settlements, rolling and production, building, the robber, development cards, trading and winning,
   each pointing at the relevant part of the board. It can be skipped, resumed and reopened from a help menu, plus a compact
   rules reference sheet (costs, VP sources) available any time.
2. **Hot-seat play:** 2-4 humans on one device, with the remaining seats filled by AI picked from the difficulty ladder. Hide the
   previous player's hand behind a "pass the device" screen between human turns. Saved games and replays from coach_ui keep working.
3. **Player profile and stats:** from the saved games under `runs/games/`: games, wins and win rate per difficulty, average VP,
   longest win streak, and a simple rating that moves with wins and losses against each ladder level. Local only, no accounts.
4. **Settings:** game speed for AI moves, animation level (respecting `prefers-reduced-motion`), optional sound effects made with
   the Web Audio API (no downloaded assets), a colour-blind-friendly player palette, and confirmation before ending a turn with
   unspent resources. Persist settings in `localStorage`.
5. **One-command launch:** a documented command (for example `.venv\Scripts\python.exe -m catan.server --open`) that builds or
   serves the web bundle and opens the browser.
6. **Quality:** the same bar as ui_polish and coach_ui:
   - Playwright review at 1440x900, 768x1024 and 390x844, with screenshots in `docs/img/play_app/`.
   - Keyboard and ARIA support, contrast at AA or better, no console errors.
   - AI responses stay within the existing time budget.

Tests in `tests/play_app/` cover:
- Hot-seat turn hand-off hides private information between humans.
- Stats and rating computed correctly from saved games.
- Settings persistence and the server endpoints you add.
- A headless Playwright run through the tutorial's first steps and one hot-seat turn.

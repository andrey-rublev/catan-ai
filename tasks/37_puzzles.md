# Task: puzzles

Read `AGENTS.md`, `docs/ui.md`, `docs/coach_ui.md`, `docs/play_app.md`, `docs/portable_app.md`, `docs/game_feel.md` and
`docs/access_mobile.md`.
You own `web/`, `catan/server/`, `packaging/`, `tests/puzzles/` and `docs/puzzles.md` (plus `docs/img/puzzles/`). Do not edit
anything under `catan/rl/`, `catan/engine/` or `catan/bots/`; use their public APIs only. All existing tests (including
`tests/access_mobile/`, `tests/game_feel/`, `tests/play_app/`, `tests/coach_ui/` and `tests/portable_app/`) must pass, and
`packaging/build.py --dry-run` must still work.

## Goal
Players can play full games, get coached and review replays. Give them a short daily way to get better: **puzzles** — real
positions where one move is clearly best, with a plain explanation of why.

1. **Puzzle generator** (`python -m catan.server.puzzles build --games N --seed S --out <file>`): play Hard AI (v3a-combined)
   self-play games with a fixed seed, and at decision points score the legal moves with the serving search. Keep a position
   only when the best move beats the second best by a clear margin in estimated win chance (pick a threshold and document
   it), the move is not forced, and the position is not a near-duplicate of one already kept. Tag each puzzle with a theme:
   opening placement, robber placement and steal victim, city vs settlement vs development card, road race / longest road,
   trade with the bank or a port, and endgame (win this turn or stop a rival win). Store the state, the legal moves, the
   best move, each shown move's estimated win chance, a difficulty (from the margin and how often the Medium bot finds it),
   and a one- or two-sentence explanation built from concrete facts (pips, resources gained, VP, rival threat), never
   generic filler. Ship a pack of at least 150 puzzles covering every theme (at least 15 each) as a JSON file served by the
   app, so puzzles work in the portable build without torch.
2. **Puzzle screen:** a Puzzles entry in the lobby. Show the board, hands that the player would know, scores and the
   question ("Red to move: where should the robber go?"). The player answers on the board with the normal controls
   (mouse, keyboard and touch from `access_mobile` all work). Then reveal: correct or not, the best move highlighted, a
   small bar chart of win chance for the best move, the player's move and one or two others, and the explanation.
   "Next puzzle", "Try again" and "Show me" (play the best move with the normal turn playback).
3. **Daily set and progress:** a daily set of 5 puzzles chosen deterministically from the date (same set for everyone on
   a day, mixed themes, rising difficulty), a streak, a puzzle rating that moves with each solved/failed puzzle, per-theme
   accuracy, and a "practice a theme" picker. Store progress in the existing profile storage. Puzzles solved count on the
   profile screen.
4. **Quality:** screen readers announce the question and the reveal; all colours meet WCAG AA in both themes and in the
   colour-blind and high-contrast modes; phone portrait at 390x844 and 360x740 works with bottom sheets as elsewhere.
   Playwright review at 1440x900, 768x1024, 390x844 and 360x740, screenshots in `docs/img/puzzles/`, no console errors,
   axe-core with zero serious or critical violations on the puzzle screen before and after the reveal. Rebuild the web
   bundle; record bundle size before and after (keep growth under 10%).

Tests in `tests/puzzles/` cover:
- The generator on a tiny run (a few games, fixed seed) is deterministic and every kept puzzle has a non-forced best move
  whose margin is above the threshold.
- Every puzzle in the shipped pack loads into a valid state where the stored best move is legal, and every theme has at
  least 15 puzzles.
- The daily set is deterministic for a date and differs between two dates; rating and streak updates round-trip through
  profile storage.
- Server endpoints: list themes, fetch the daily set, fetch a puzzle, submit an answer (returns correct, best move, win
  chances, explanation).
- A Playwright test (skip cleanly if browsers are missing) that opens the daily set, answers one puzzle with the mouse and
  one with only the keyboard, and checks the reveal appears and focus moves to it.

When done write `docs/puzzles.md` (how the generator picks and explains positions, the threshold, the pack's theme
counts, how to rebuild the pack, screenshots) and end with a one-paragraph summary.

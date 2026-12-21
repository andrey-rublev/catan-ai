# Task: coach_ui

Read `AGENTS.md`, `docs/ui.md`, `docs/ui_polish.md`, `docs/trading.md` and `docs/search_v2.md`. You own `web/`, `catan/server/`,
`tests/coach_ui/` and `docs/coach_ui.md`. Another agent is editing `catan/rl/` search code in parallel. Do not edit `catan/rl/`,
`catan/engine/` or `catan/bots/`. Use their public APIs only (`NeuralBot`, the policies in `catan/server/policies.py`, the engine's public
view). All existing tests must pass.

## Goal
The end goal of this project is a local app where people play against our AI. Make it a great place to play and to learn:

1. **Coach mode (toggle):** on a human's turn, show the Hard AI's suggested move with a short plain-language reason:
   - Its top 2–3 candidate moves and its estimated win chance for each, taken from the policy and value and search scores.
   - Highlighting on the board.

   It must be computed only from that human's public view. It must never reveal hidden information.
2. **Win-chance graph:** for each player across the game, from the value net run on each player's own public view, shown on the
   end-of-game screen. Add a "key moments" list for the biggest swings.
3. **Game history:**
   - Finished games are saved locally (JSON under `runs/games/`).
   - A replay viewer steps through moves with the board state, the log and the coach's view at each step.
   - Games can be exported and imported.
4. **Difficulty ladder in the lobby:** Easy (random), Medium (strategy bot), the bot styles from `catan/bots/styles.py` as named
   personalities, Hard (current champion, the newest best checkpoint with its search), and **Trading on/off** for the game.
   Show a short one-line description for each.
5. **Quality:** the same bar as ui_polish:
   - Playwright review at 1440×900, 768×1024 and 390×844, with before and after screenshots in `docs/img/coach_ui/`.
   - Keyboard and ARIA support, contrast at AA or better, and `prefers-reduced-motion`.
   - No console errors.
   - AI responses stay within the existing time budget. The coach runs asynchronously and never blocks play.

Tests in `tests/coach_ui/` cover:
- Coach suggestions are legal and use only public info.
- Save and replay round trip.
- The server endpoints.
- A headless Playwright game that uses coach mode.

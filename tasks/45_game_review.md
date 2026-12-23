# Task: game_review

Read `AGENTS.md`, `docs/coach_ui.md`, `docs/game_feel.md` and `docs/app_soak.md`. Skim other docs only when needed.
You own `web/`, `catan/server/`, `packaging/`, `tests/game_review/` and `docs/game_review.md`. Do not edit anything under
`catan/rl/`, `catan/engine/`, `catan/bots/`, `checkpoints/` or `tasks/`. Do not contact the PC, and do not work on the Colonist
bridge. **Keep this small: only about 10% of this week's Codex budget is left.** Reuse the coach, puzzle comparison and recap
code; no redesign and no new dependencies.

## Why
The coach helps during a move, and the recap shows the three largest swings of the whole game. Neither tells players which of
their **own** decisions cost them most. That is the most useful thing to learn from a finished game.

## Build
1. **Your decisions**, a section in the end-of-game recap for each local human seat: up to five of that seat's decisions with the
   largest estimated loss in win chance. Each shows the turn, the move played, the better move, both estimates, and one plain
   sentence of reason from the existing coach explanations. Selecting one opens that position on the board with both moves
   marked. Also show how many decisions were compared and how many matched the coach's first choice.
2. **Honest estimates.** Compare the played move and the alternatives on the same paired simulations, from the acting seat's
   view only. Screen every non-forced decision cheaply, then re-estimate only the shortlist with more, fresh simulations, and
   report the fresh numbers (choosing the largest of many noisy gaps overstates it). List a decision only if its fresh gap is
   clearly above its own noise. State the rule in the doc, and label the figures as estimates. If nothing qualifies, say
   that no clear mistakes were found.
3. **Privacy.** The analysis uses the player's own hand, so it is available only to that seat's token, while the server still has
   the room. It must never enter the public archive, its export, another seat's view or the spectator view. In hot-seat, keep it
   behind the existing pass screen.
4. **Never in the way.** Run it in the background after the game ends, below live games in priority, with visible progress and a
   bounded total time. Leaving or starting a new game cancels it. With Medium-only analysis (no usable checkpoint), hide the
   section with a one-line explanation instead of inventing percentages.

## Verify
- `tests/game_review/` has file names unique in the whole repo and takes under 30 seconds in total. Cover: seat isolation and
  absence from archive and export, changing hidden opponent cards leaves the result unchanged, repeatable results for a fixed
  seed, cancellation, no checkpoint, and a game where nothing qualifies. Skip cleanly when a checkpoint or Chromium is missing.
- Measure the analysis time for one full game with Torch and with the portable Hard AI, and give both in the doc.
- Rebuild `web/dist`. Play one game to the recap in Playwright at 1440x900 and 390x844: no console errors, no horizontal
  overflow, keyboard reachable, axe clean if available. Look at the screenshots yourself and keep at most four in
  `docs/img/game_review/`.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options, and
  `packaging/build.py --dry-run` still works.

## Done when
`docs/game_review.md` states how to use it, the selection rule, timings, test results and what is unverified. End with a
one-paragraph summary.

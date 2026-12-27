# Task 68 (name `own_mistakes`): practise the decisions you got wrong

Read `AGENTS.md`, `docs/game_review.md`, `docs/habits.md`, `docs/puzzles.md`, `catan/server/game_review.py`, `catan/server/habits.py`, `catan/server/puzzle_api.py`,
`web/Puzzles.tsx`, `web/GameReview.tsx` and `web/Habits.tsx` first.

## The idea
After a game, **Your decisions** shows up to five costly moves, and then they are gone. Puzzles are always other people's positions. Join the two: keep the player's own
costly decisions and bring them back later as puzzles, so that a mistake is seen again until it is answered well.

## Build
1. **Keep them.** When a finished review counts for habits (the same rules: one local human, no invited seats, not imported), also save its listed decisions as practice
   positions. Save only what the player could see: their own observation, the legal moves, the move they played, the better move, both estimates and the reason text.
   Never a rival's hand, the deck, the random state, the game's seed, its code or a token. Test this by swapping hidden hands: the saved position must be identical.
2. **Bring them back.** A **Your mistakes** card on the Puzzles screen, next to the daily set, with how many are due. It uses the existing puzzle view. After an answer show the
   move played in the game, the better move and the estimates already stored. An answer that was not compared in the review must say so honestly, not count as wrong for sure:
   compare it with the stored better move on fresh worlds if Hard is available, using the review's own margin rule, and otherwise say it was not measured.
3. **Simple schedule.** Wrong: due again the next day. Right: after 3 days, then 10, then finished. State the rule on screen in one short sentence. At most 60 positions are kept per
   browser, oldest finished ones dropped first. These answers do not change the daily streak or the puzzle rating.
4. **Control.** Same cookie owner, same file safety and same privacy rules as habits. Deleting habit records also deletes these, and the confirmation text says so. A position can
   be removed on its own.
5. An empty state that says how to get the first one, and a link from the recap's **Your decisions** to the card.

## Rules
- You own: new `catan/server/mistakes.py`, new `web/Mistakes.tsx` and `web/mistakes.css`, new `tests/own_mistakes/`, new `docs/own_mistakes.md`, new images under
  `docs/img/own_mistakes/`. You may make small edits to `catan/server/app.py`, `catan/server/game_review.py`, `catan/server/habits.py`, `catan/server/puzzle_api.py`, `web/Puzzles.tsx`,
  `web/GameReview.tsx`, `web/Habits.tsx`, `web/Preferences.tsx`, `web/main.tsx` and `web/types.ts`, and you rebuild `web/dist` as the repo already does.
- Do not touch `catan/rl/`, `catan/engine/`, `catan/bots/`, `catan/table/`, `tools/`, `checkpoints/`, `packaging/` or `tasks/`. Do not contact the PC.
- **A match is running on this laptop with 6 workers.** Use at most 3 processes, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), and no simulations
  beyond what the tests need. If a timing-sensitive test fails, rerun it alone before you treat it as a real failure.
- Check the result in a browser at 1440 x 900, 768 x 1024 and 390 x 844, in the normal and high-contrast palettes, with keyboard only, and with axe-core. No console errors.
  Look at the screenshots and fix what looks wrong. Keep the app's existing style and plain wording.
- Run the full test suite once at the end, in at most three parallel parts. Do not commit or push.
- Finish with `docs/own_mistakes.md`: what was built, what is stored, how to run it, what was checked and what is left.

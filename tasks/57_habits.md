# Task: habits, what a player keeps getting wrong across games

Read `AGENTS.md`, `docs/game_review.md`, `docs/puzzles.md` and `docs/play_app.md`. Skim other docs only when needed.
You own `web/`, `catan/server/`, `tests/habits/` and `docs/habits.md`. Do not edit anything under `catan/rl/`, `catan/engine/`,
`catan/bots/`, `packaging/`, `checkpoints/` or `tasks/`. Do not contact the PC, and do not work on the Colonist bridge. Do not start long
simulations: a release gate may be running on the laptop, and its timing needs a quiet computer. No new dependencies.

## Why
After a game, **Your decisions** shows the player's costliest moves in that game, and then forgets them. One game says little. The same kind of mistake
in five games is a habit, and that is what a player can work on.

## Build
1. **Keep the lessons, not the game.** When a solo player's review finishes, store one small record: date, opponent level, decisions compared, decisions
   that matched the coach, and for each listed decision its kind (opening, road, settlement, city, card, robber, bank trade, player trade, discard,
   ended the turn too early) and its re-estimated loss. No hands, no board, no seed, no opponent cards. One record per game, even if the review is opened
   twice. Store it in a local file beside the history on this computer, never in the exported game or in anything another seat can read.
2. **Your habits**, a section in the player profile: for each kind, the estimated win chance lost per game over the last 20 reviewed games, largest first,
   and whether the later half is better than the earlier half. Name a habit only when it comes from at least 3 games, and call a change a trend only when it
   is clearly above its noise. State both rules in the doc. Below 3 reviewed games, say how many are missing. All figures are estimates; label them so.
3. **Something to do about it.** Each habit links to the puzzle theme that trains it, where one exists, and otherwise to the matching part of the rules
   sheet or guide. Do not invent a link that does not fit.
4. **Control.** One button deletes these records, after a confirmation. Hot-seat and online games are not recorded, as in the profile.

## Verify
- `tests/habits/` has file names unique in the whole repo and takes under 30 seconds in total. Cover: one record per game, no hidden information in the
  file or in any API answer for another seat, the 3-game rule, the noise rule on made-up data with and without a real change, deletion, and a damaged file
  (the profile must still open).
- Rebuild `web/dist`. In Playwright at 1440x900, 768x1024 and 390x844: the empty state, 2 games, and 20 made-up games. No console errors, no horizontal overflow,
  keyboard reachable, axe clean if available. Look at the screenshots yourself and keep at most four in `docs/img/habits/`.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` passes with plain default options.

## Done when
`docs/habits.md` states what is stored and where, both rules, test results and what is unverified. End with a one-paragraph summary.

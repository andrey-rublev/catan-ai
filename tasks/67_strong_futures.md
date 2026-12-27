# Task 67 (name `strong_futures`): rivals who play well in the search's futures

Read `AGENTS.md`, `docs/turn_plans.md`, `docs/offers2.md`, `docs/deep_turns.md`, `docs/action_cards.md`, `docs/rollout_finish.md`, `catan/rl/turn_plans.py`,
`catan/rl/native.py` and `catan/rl/action_cards.py` first.

## Where things stand (2026-12-27)
- Hard is `checkpoints/v11a-offers`. Expert is the same model with a slower trade search and wins 28.29% against three of them.
- Missed since: a learned draft, more generous replies, an adaptive Expert, seeing every hand, and whole turns that start with an action card (24.75%).
  More rollouts alone also stopped helping (`vast_turns`). Do not work on any of these.
- The PC teaches new values until about 2026-12-28. Do not contact it.

## The idea
Hard compares whole turns by playing about one round ahead and judging the position it reaches. In that round every seat plays as HeuristicBot, which wins far fewer games
than Hard. So Hard plans against rivals who miss good builds, and may undervalue taking a spot, a road or an award that a good rival would take next. More rollouts cannot
fix that, because every one of them has the same weak rivals. Let the seats that move after our turn play the best whole turn they can find instead: list turns with
`native.turns`, rank them with Hard's small ranker and take the best by the value network, as `action_cards.finish` does.

## Steps
1. **Count first**, on about 60 fresh games of four Hards. On the same dealt worlds and dice, compare today's futures with the strong ones for the last plans still in the
   running: how often would the chosen turn change? Also measure how often HeuristicBot and the strong rival choose a different turn from what Hard really played next, given
   that rival's own view. If the strong rival is not clearly closer to Hard's real turns, or fewer than one choice per player and game changes, stop and write that down.
2. **Build it opt-in**, in new files. Strong futures only for the final comparison (at most three plans), so that it stays affordable. Rolls, robber moves and discards may stay
   as they are. A rival inside a dealt world may use only its own `PublicView` of that world, never the other dealt hands. Test this by swapping hidden hands, and test
   that the search never reads the real deal.
3. **Do not edit** `native_rollout.c`: the PC and the app use the library built from it. Use the entry points in `native.py`, and batch the networks' work.
4. **Judge by games only.** Offline gains measured with the values themselves have failed to predict a match here five times. Before the first match game, write the rule into
   `docs/strong_futures.md`: one candidate against three v11a-offers with player trades, 600 fresh boards x 4 seats, one look at the end, bar 26.5% (636 wins).
   Freeze one candidate, and choose its settings by time only. No variants on these boards. Aim for a match of at most 5 hours with 6 workers. This first match asks only
   whether the idea is worth anything, so it may be slower than Hard's 50 ms limit; report the p95.
5. If it passes, do not run the release gate. Write down what a compiled version would need and the exact next steps.

## Rules
- You own only new files: `catan/rl/strong_futures*.py`, `tools/strong_futures*.py`, `tests/strong_futures/`, `docs/strong_futures.md`. Edit no existing file.
- One bot per seat in every match, because v11a-offers remembers how each rival answered (`tools/action_cards_match.py` shows how).
- Seeds: 2,840,000,000,000 up to 2,849,999,999,999 only. State every range you use.
- At most 6 worker processes, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Long steps resume from files under
  `runs/strong_futures/`.
- Run the full test suite in parallel parts at the end. Do not commit, push, install a checkpoint or rebuild the library.
- Finish with `docs/strong_futures.md`: every number with its interval, what failed and what is left.

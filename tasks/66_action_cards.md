# Task 66 (name `action_cards`): whole turns that start with a Knight or Monopoly

Read `AGENTS.md`, `docs/turn_plans.md`, `docs/offers2.md`, `docs/side_moves.md`, `catan/rl/turn_plans.py`, `catan/rl/search.py` and `catan/rl/native.py` first.

## Where things stand (2026-12-27)
- Hard is `checkpoints/v11a-offers` (28.31% vs 3x v11a-both, p95 39.3 and 44.3 ms, limit 50).
- What missed since: a learned draft (24.29%), more generous replies (24.04%), an Expert that adapts to its rivals (26.62%), and seeing every rival's hand,
  offers included (597/2,400 = 24.88%). Do not work on hidden cards, replies or more rollouts.
- The PC teaches new values from Hard's own games (`tools/offer_values.py`) until about 2026-12-28. Do not contact it.

## The idea
`turn_plans._plannable` leaves out Knight and Monopoly, because their results depend on hidden hands. The usual planner does consider them, but its rollouts let
HeuristicBot play the rest of that turn, while every plan plays the best rest of the turn we found. So a Knight or Monopoly may be compared unfairly and played too
late, too early or not at all. Give them the same chance: after the card is played in a dealt world, the best turn for the hand that results.

## Steps
1. **Count first**, on about 60 fresh games of four Hards: how often a playable Knight or Monopoly is held in a main phase, how often it is played, how long it waits,
   and how often one is left at the end. If fewer than one decision per player and game could change, stop and write that down.
2. **Build it opt-in**, in new files. For a Knight, use a few robber tiles and victims. For Monopoly, each resource worth asking for. The rest of the turn may depend on
   what the card brought, but only through what the player would then see. It must never use a dealt hand to decide something the player could not know: that would
   be cheating and would look strong offline. Test this by swapping hidden hands.
3. **Do not edit** `native_rollout.c`: the PC and the app use the library built from it. Use the entry points in `native.py`.
4. **Judge by games only.** Offline gains measured with the values themselves have failed to predict a match here five times. Before the first match game, write the rule into
   `docs/action_cards.md`: one candidate against three v11a-offers with player trades, 600 fresh boards x 4 seats, one look at the end, bar 26.5% (636 wins).
   Freeze one candidate. No variants on these boards. If time is over 50 ms p95, say so, but play the match anyway: Expert has no such limit.
5. If it passes, do not run the release gate. Leave the exact steps for it in the doc.

## Rules
- You own only new files: `catan/rl/action_cards*.py`, `tools/action_cards*.py`, `tests/action_cards/`, `docs/action_cards.md`. Edit no existing file.
- One bot per seat in every match, because v11a-offers remembers how each rival answered (`tools/expert_adaptive.py` shows how).
- Seeds: 2,830,000,000,000 up to 2,839,999,999,999 only. State every range you use.
- At most 6 worker processes, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Long steps resume from files under `runs/action_cards/`.
- Run the full test suite in parallel parts at the end. Do not commit, push, install a checkpoint or rebuild the library.
- Finish with `docs/action_cards.md`: every number with its interval, what failed and what is left.

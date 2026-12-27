# Task 69 (name `next69`): find where strength is left, then write and carry out one improvement

Read `AGENTS.md`, the Queue in `tasks/ROADMAP.md`, `docs/weak_spots.md`, `docs/offers.md`, `docs/offers2.md`, `docs/value_probe.md`, `docs/turn_plans.md`,
`docs/strong_futures.md`, `docs/side_moves.md`, `docs/openings.md` and `docs/next63.md` first.

## Where things stand (2026-12-27)
- Hard is `checkpoints/v11a-offers`: 28.31% against three of the Hard before it, 68.6% against three heuristics, p95 39 and 44 ms (limit 50). Expert, a slower offer
  search on the same networks, wins 28.29% against three Hard.
- Closed, do not work on them or on small variants: card counting and seeing hands, more generous replies, planning the order of offers (0.65 points by its own
  estimate), an adaptive Expert, turns that start with an action card, rivals playing well in the look ahead, learned or more careful openings, robber and discard rollouts,
  more rollouts alone, close finals played to the end, board symmetry at play time, negotiator tuning (v8, v10).
- The PC is teaching new values (`rl_v13`) in a queue behind the user's own work. Do not contact it and do not train value networks here.
- Offline gains judged by the bot's own values have failed to predict a match at least five times.

## Step 1: measure what is left before you build
Pick two or three *kinds of decision* that nobody has bounded yet, for example: when to buy a development card or play a knight, saving up against building now, who to trade
with near the end, or playing on when far ahead or far behind. For each, get an upper bound by games and not by the values: let one Hard cheat or think far longer on that
kind of decision only (it may see the dice, the deck or real replies), against three normal Hards on fresh boards. Write each rule down before its first game:
300 boards x 4 seats, one look, and a kind is worth work only at 29% or more. **If none reaches it, stop there.** That is a useful result: write it down and name what
would need new training instead.

## Step 2: write the brief and build it
For the best kind only, write `docs/next69.md` with the honest version, using public information only, then build it opt-in. One frozen candidate against three v11a-offers,
player trades on, 600 fresh boards x 4 seats, one look at the end, bar 26.5% (636 wins). Choose settings by time only. Report p95. If it passes, do not run
the release gate; leave the exact next steps in the doc.

## Rules
- You own only new files: `catan/rl/next69*.py`, `tools/next69*.py`, `tests/next69/`, `docs/next69.md`. Edit no existing file, do not rebuild the library, and do not touch
  `web/`, `catan/server/`, `checkpoints/`, `packaging/` or `tasks/`. Another agent is editing `web/` and `catan/server/`.
- One bot per seat in every match, because v11a-offers remembers how each rival answered (`tools/action_cards_match.py` shows how).
- Seeds: 2,860,000,000,000 up to 2,869,999,999,999 only. State every range you use.
- At most 6 worker processes, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). At most 10 hours of games in all. Long steps resume from
  files under `runs/next69/`. Time on one pinned core, and say so if other work was running.
- Test that hidden hands, the deck and the dice never reach the honest version. Run the full test suite at the end in parallel parts. Do not commit or push.
- Finish with `docs/next69.md`: every number with its interval, what failed and what is left.

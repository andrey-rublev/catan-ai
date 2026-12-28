# Task 71 (name `regret_map`): which kinds of decision still lose games?

Read `AGENTS.md`, the Queue and the last Log lines in `tasks/ROADMAP.md`, `docs/buy_or_wait.md`, `docs/next69.md`, `docs/side_moves.md`, `docs/opening_values.md`, `docs/offers.md`,
`docs/offers2.md` and `docs/settings_screen.md` first.

## Where things stand (2026-12-28)
- Hard is `checkpoints/v11a-offers`: 28.31% against three of the Hard before it, 68.6% against three heuristics. Its compiled network leaves room: p95 is about 23 ms (limit 50).
- `docs/buy_or_wait.md` compared two choices from one public position in **finished games**: 28,160 finishes in seven hours on six laptop workers. Buying at a better moment gains
  0.48 wins per 100 decisions (95% 0.07 to 0.91), too little. The method works; only one kind of decision has been measured with it.
- Offline gains judged by the bot's own values have failed to predict a match at least five times. Here **only finished games count**.
- The PC measures 18 of Hard's settings and then plays two against two until about 2026-12-29. **Do not contact it and do not deploy to it.** Its 26 threads are for the full run of
  this task afterwards; the orchestrator queues that.

## Goal
A table with one row per kind of decision: how often it comes up per player and game, how often Hard's second choice is really better, and how many wins per 100 games a careful
player could recover there. It decides what is built or trained next. No playing bot in this task.

Kinds to cover: first and second starting settlement, robber tile with its victim, knight before the roll or not, what to build in MAIN, where a road goes, answering an offer
(accept or refuse), making an offer or not, discards. Leave out buying a development card (done). Merge or drop a kind only with a reason written before results are seen.

## Method, to be fixed in `docs/regret_map.md` before the first game
1. Source games between four v11a-offers, trades on. Sample decisions of each kind at random, spread over games and seats, and record how many there were.
2. At each, compare Hard's move with **one** alternative chosen without looking at results: the best other move by Hard's own ranking for that kind.
3. Play both on in worlds dealt again from the acting seat's observation. A pair shares its deal and dice, and four fresh v11a-offers finish both. Reuse `tools/buy_or_wait.py`
   (`branches`, `step`, `finish`) by importing it; do not edit it.
4. The best of noisy results looks good by luck. So choose on one half of the deals and measure on the other half, both ways, and average. Report this honest gain per 100 decisions and,
   times the number of decisions per player and game, per 100 games. The latter assumes that gains add up; say so.
5. Intervals by resampling whole source games. Correct for looking at several kinds.
6. Work out from the variance in `docs/buy_or_wait.md` how many pairs each kind needs to see 1.5 wins per 100 games, and divide the full run's games accordingly.

## What to build
- A collector that works in blocks, saves each block to a file, resumes after being stopped at any moment, takes `--workers`, `--hours` and `--out`, and works from the PC's queue
  (`AGENTS.md`, "Heavy jobs on the PC"). It must stop with an error if its inputs or `catan/rl`, `catan/engine` or `catan/bots` change between blocks.
- An analysis that refuses to print results of an unfinished run, with a rule fixed now for what counts as worth building: the corrected interval above 0 **and** at least 1.5 wins per 100 games.
- A **pilot on the laptop of at most 90 minutes**, on its own seeds, only to check speed, record shapes and variance. Its results are not used to choose kinds or pairs of moves.
- The exact queue command for the full run, with threads, memory and hours from measured speed (at most 20 hours on 26 threads), in the doc.

## Rules
- You own only new files: `tools/regret_map*.py`, `tests/regret_map/`, `docs/regret_map.md`. Edit no existing file, do not rebuild the library, and do not touch `catan/`, `web/`,
  `checkpoints/`, `packaging/` or `tasks/`. Another session is editing `web/` and `catan/server/`.
- One bot per seat in every game, because v11a-offers remembers how each rival answered.
- Seeds: 2,890,000,000,000 up to 2,899,999,999,999 only, the pilot and the full run in separate parts. State every range you use.
- At most 5 worker processes on the laptop, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Files go under `runs/regret_map/`.
- Test that both branches share their deal and dice, that hidden hands, the deck and the dice never reach the choice of the alternative, that a stopped run resumes to the same files, and
  that planted effects of known size are found and pure noise is not. Run the full test suite at the end in parallel parts. Do not commit or push.
- Finish with `docs/regret_map.md`: the method, the pilot's speed, the queue command and what is left.

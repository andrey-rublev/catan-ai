# Task 70 (name `buy_or_wait`): is there anything to learn about when to buy a development card?

Read `AGENTS.md`, the Queue and the last Log lines in `tasks/ROADMAP.md`, `docs/next69.md`, `docs/offers2.md`, `docs/side_moves.md`, `docs/strong_futures.md`,
`docs/offer_values.md` and `docs/settings_screen.md` first.

## Where things stand (2026-12-27)
- Hard is `checkpoints/v11a-offers`: 28.31% against three of the Hard before it, 68.6% against three heuristics. Its compiled value network leaves room: p95 is about 23 ms (limit 50).
- `docs/next69.md`: knowing the next card won 342 of 1,200 games (28.50%), six short of its bar. It could not separate *when* to buy from *what* is drawn, and says what would
  settle it: paired branches from one public decision, played to the end, with the unseen cards dealt again.
- Closed, do not work on them or on small variants: everything listed as missed in the roadmap, including card counting, city sites, wider offer searches (`offers3`), value
  networks from more games (`rl_v12`, `rl_v13`), stronger futures, action cards, robber and discard rollouts, openings, more rollouts alone.
- The PC tests a deeper Expert and 18 of Hard's settings until about 2026-12-28. Do not contact it.
- Offline gains judged by the bot's own values have failed to predict a match at least five times. Here **only finished games count**.

## Step 1: count, before you train anything
1. From games between four v11a-offers, take decisions in MAIN where a development card is affordable, no offer is pending, and Hard's own choice is a card or a plan without one.
   At most two per game, at random.
2. At each, make two branches: buy now, or the best plan without a purchase this turn. Deal the unseen cards and hands again from the acting seat's observation, share that deal and
   the later dice between the branches, and let four fresh v11a-offers finish both. Choose the number of deals per decision by time, before looking at results.
3. Write down first: split by source game into halves. On one half fit the simplest rule that could work (a few public features, for example knights played by each, points, cards left,
   what the hand is missing for a city or settlement; a small regularised linear model). On the other half measure once, in actual wins per 100 games, what following it instead of Hard gains.
4. **Go on only if** the whole 95% interval of that gain, resampled by game, is above 0 **and** the estimate is at least 1.5 wins per 100 games. Otherwise stop. That is a useful
   result: write down how often Hard's choice was wrong, in which positions, and what it costs.

## Step 2: only after a pass
Build the rule opt-in in new files. One frozen candidate against three v11a-offers, player trades on, 600 fresh boards x 4 seats, one look at the end, bar 26.5% (636 wins).
Report p95 on one pinned core. If it passes, do not run the release gate; leave the exact next steps in the doc.

## Rules
- You own only new files: `catan/rl/buy_or_wait*.py`, `tools/buy_or_wait*.py`, `tests/buy_or_wait/`, `docs/buy_or_wait.md`. Edit no existing file, do not rebuild the library, and do not
  touch `web/`, `catan/server/`, `checkpoints/`, `packaging/` or `tasks/`. Another session is editing `web/` and `catan/server/`.
- One bot per seat in every game, because v11a-offers remembers how each rival answered.
- Seeds: 2,880,000,000,000 up to 2,889,999,999,999 only. State every range you use.
- At most 6 worker processes, one math thread each (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). At most 10 hours of games in all. Long steps resume from files
  under `runs/buy_or_wait/`.
- Test that hidden hands, the deck's order and the dice never reach the rule, and that both branches share their deal. Run the full test suite at the end in parallel parts. Do not commit or push.
- Finish with `docs/buy_or_wait.md`: every number with its interval, what failed and what is left.

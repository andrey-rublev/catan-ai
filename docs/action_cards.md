# Whole turns starting with Knight or Monopoly

**Missed on 2026-12-27.** The frozen candidate won **594/2,400 (24.75%)**,
42 wins short of the predeclared 636. The 95% interval was **23.875–25.625%**
resampling 600 whole boards 10,000 times (573–615 wins on the same
scale), or **23.06–26.52%** by Wilson over individual games. The board
interval keeps shared openings, dice and all four rotations together.
The result is consistent with the 25% equal-seat baseline. It does not
establish a loss of strength or isolate the effect of either card.

The match finished in one run with one end-of-stage tally. The 600 board
files and summary are in `runs/action_cards/match/` and
`runs/action_cards/match.json`. These seeds are spent. The search stays
opt-in. No release gate, checkpoint installation or native rebuild.
Hard remains v11a-offers. Build latency also missed Hard's limit.
Whether changing pre-roll decisions would help remains untested.

## Rule fixed before play

One frozen candidate, the installed v11a-offers trader with only
`catan.rl.action_cards.enable(trader)` applied, faces three unchanged
v11a-offers traders. Use player trades, the room opening restriction and
a separate bot history for each seat. Play 600 fresh boards at seeds
2,830,000,100,000 through 2,830,000,100,599 inclusive, rotating the
candidate through all four seats. Count focal wins only, including draws
in the denominator. **Pass at 636 wins out of 2,400 (26.5%).** One look
after all boards are saved. No variants on these boards. Report a 95%
Wilson interval and a second 95% interval resampling whole boards with
all rotations together. Neither interval adds another selection rule.
Play even if pinned p95 exceeds 50 ms. No release gate in this task.

Freeze code, compiled library, offer data and portable weights with
`runs/action_cards/rule.json` before timing. No changes to hidden-card
sampling, pre-roll policy, negotiation, networks or rollout budgets.
Only real games judge strength. The timing field plays against three
heuristics, solely to measure latency.

## Opportunity count

On 60 fresh four-Hard games, 419 eligible decisions in 240 player-games
give 1.746 per player-game (95% interval 1.404–2.117). Even counting at
most once per own turn, 269 turns give 1.121 (0.913–1.346). The point
estimate clears the one-decision stop rule.

All intervals below are 95% percentile intervals unless marked Wilson.
The count uses 10,000 resamples of whole games, keeping all four seats
together and recomputing ratios of totals. A main turn means a turn
that reached MAIN, even if the only action was to pass. A card must be
legal now, so new purchases and cards blocked by another play do not
count. Exclude pending negotiations. Eligible decisions also exclude
offers actually made and moves protected by the tactical search.

| Measure | Knight | Monopoly | Either |
|---|---:|---:|---:|
| Playable turns out of 4,406 main turns | 39 · 0.89% (0.50–1.35) | 235 · 5.33% (4.36–6.34) | 270 · 6.13% (5.06–7.26) |
| Playable decisions per player-game, including proposal opportunities | 123 · 0.51 (0.26–0.82) | 822 · 3.43 (2.68–4.23) | 935 · 3.90 (3.12–4.76) |
| Eligible decisions per player-game | 73 · 0.30 (0.16–0.47) | 350 · 1.46 (1.14–1.80) | 419 · 1.75 (1.40–2.12) |
| Distinct eligible turns per player-game | 39 · 0.16 (0.09–0.25) | 234 · 0.98 (0.79–1.18) | 269 · 1.12 (0.91–1.35) |
| Played in MAIN per playable turn | 1/39 · 2.56% (0–7.90) | 78/235 · 33.19% (27.90–39.57) | 79/270 · 29.26% (24.73–34.54) |
| Played at any time per purchase | 638/671 · 95.08% (93.19–96.76) | 85/104 · 81.73% (73.08–89.11) | 723/775 · 93.29% (91.15–95.20) |
| Own turns waited after first possible turn, per play | 0.11 (0.08–0.15) | 2.05 (1.59–2.53) | 0.34 (0.27–0.41) |
| Played later than first possible turn | 62/638 · 9.72% (7.17–12.40) | 60/85 · 70.59% (59.42–80.77) | 122/723 · 16.87% (14.02–19.76) |
| Cards left per player-game | 33 · 0.14 (0.09–0.19) | 19 · 0.08 (0.05–0.12) | 52 · 0.22 (0.16–0.28) |
| Finished with at least one in hand | 29/240 · 12.08% (8.33–16.25) | 19/240 · 7.92% (4.58–11.67) | 45/240 · 18.75% (14.17–23.75) |

“Either” counts a simultaneous opportunity once. Match identical cards
oldest first. Playing on the next own turn gives zero wait. The wait
includes turns occupied by other cards and excludes unplayed copies.
End holdings include purchases with no subsequent turn. Most Knight
plays came before the roll, leaving very little scope to change them
in MAIN. Monopoly supplied most of the opportunities.

## Frozen search

The input digest in `rule.json` is
`5f129f9aad098bd01fe028ac02d476d99b9996e3633186fc0cd1d7e59c56bfba`.
Pass a fresh portable v11a-offers trader to `enable` for one seat. The
negotiator keeps its original planner. On an eligible build decision
reuse the policy and adaptive race, then allocate some of Hard's 12
whole-turn slots to the new options. Preserve wins and blocks. Use the
usual 12 paired worlds per halving round and 48 in the final, stopping
on the usual lead and uncertainty rules.

* Ask for each resource with a positive public total outside the bank
  and our hand. For Knight, rank legal tile/victim pairs with Hard's
  public robber rule and keep up to three, respecting a forced block.
  The incumbent also gets a planned continuation if it starts with one
  of these cards. The target is fixed across deals.
* Apply each prefix on a copy of the evaluation world. Only its resulting
  acting-seat `PublicView` reaches the continuation selector. Check for
  a winning line, otherwise list up to 400 turns of at most four further
  actions with `native.turns`. Use Hard's small ranker above 64 leaves,
  then the top value-network choice. This is an approximation to the
  best suffix. Cache by the complete observation for this search only.
  Replaying with `native.rollouts` from the untouched world and RNG
  reproduces the same theft. No maximization over hidden outcomes.
* Commit only the first move and, for Knight, its chosen target if the
  next observation matches. After the result, ordinary Hard replans
  from the actual hand, including any legal offers.

The screen shares identical opening and play histories across rotations
until the candidate diverges. Four separate traders track the four
seats. A split copies the engine, random stream and each trader's reply
history. Even a shared Knight play splits before robber placement.
There is no decision cache keyed only by the current position.

## Pinned latency

One pinned core, 20 games against three heuristic seats, rotating the
candidate. Same non-forced decision groups as the release timer, with
setup included and overlap allowed. Resample 4,000 whole games,
repooling their calls for each percentile.

| Group | Calls | p95 ms (95% interval) |
|---|---:|---:|
| Trade | 1,316 | 36.70 (33.94–42.68) |
| Build | 1,520 | **54.13 (40.70–97.60)** |

Build time exceeded Hard's 50 ms limit on this run. The interval is
wide and crosses the limit. Expert has no such cutoff.

## Reproduction and seeds

All ranges are inclusive. Retain the checkpoint's internal search
streams and the existing suite's fixture seeds.

| Purpose | Seed range |
|---|---|
| Count | 2,830,000,000,000–2,830,000,000,059 |
| Timing | 2,830,000,002,000–2,830,000,002,019 |
| Screen | 2,830,000,100,000–2,830,000,100,599 |
| Count, screen and timing bootstrap, respectively | 2,830,000,300,000–2,830,000,300,002 |
| New test fixtures and RNG checks | 2,830,000,400,000–2,830,000,400,002 |
| Public search streams, base and base + 4 × turn + seat, through turn 500 | 2,830,000,500,000–2,830,000,502,003 |

From the repo root with the existing library and portable Hard, these
commands resume interrupted stages under `runs/action_cards/`. Keep the
machine quiet for timing. Do not reuse the boards for another candidate.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv\Scripts\python.exe tools/action_cards_count.py
.venv\Scripts\python.exe tools/action_cards_match.py time
.venv\Scripts\python.exe tools/action_cards_match.py match
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/action_cards
```

## Verification

After the match, all hashes in the frozen input manifest still matched.
The full suite ran in four parallel parts with one math thread each.
The parts passed 141, 151, 211 and 227 tests, respectively. Five tests
skipped in the third part and one in the fourth. **730 passed, 6 skipped,
0 failed.** Exact arguments and logs are under
`runs/action_cards/testlogs-20261227-070739/`.

All six new tests ran. They cover equal-size hidden-hand swaps with
different deck and RNG states, identical observable outcomes, agreement
between native prefix replay and stepping the engine first, matching
the chosen Knight target to the next snapshot, an immediate army win,
independent reply histories after a split, and ordinary Hard play before
the roll or with only fresh cards.

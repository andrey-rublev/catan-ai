# Robber placement and knight timing

**Keep v3a-combined.** The frozen tile rule gained 27 wins on balance,
15 short of promotion. Only the head-to-head gate failed. The five
experimental modes remain opt-in. No checkpoint was installed.

## Fresh confirmation

The [audit](robber_pressure.json) covers boards 9,500,000,000 through
9,500,000,599 with all four seat rotations in each field. No draws
occurred. Player trades were off. The planner and source checkpoint
digests matched the frozen screen.

| Gate | Observed | Required | Result |
| --- | --- | --- | --- |
| Three champions | 627/2,400 (26.125%), 95% Wilson lower bound 24.41% | Lower bound >25% (642 wins) | Failed |
| Three heuristics | 1,200/2,400 (50.00%) | At least 46% | Passed |
| Serving p95 | 31.23 ms | Below 50 ms | Passed |
| First settlement p95 | 300.33 ms | Below 600 ms | Passed |

The nominal per-game Wilson interval against champions was 24.41% to
27.92%. Rotations correlate. The candidate won zero rotations on 71
boards, one on 435, two on 90 and three on four. The winner changed
in 415 rotations. The candidate gained 122 wins and lost 95. By seat,
wins went from 139 to 159, 135 to 137, 166 to 162 and 160 to 169.

After league workers exited, one pinned CPU timed 1,039 non-forced
NeuralBot.act calls in 20 games against heuristics from 9,500,002,400.
Mean latency was 16.00 ms and the maximum was 301.14 ms. The first-pick
subsample has only 20 observations, five per seat. Both measurements
exclude model loading and transport.

## Where losing seats fell behind

The [loss analysis](robber_pressure_losses.json) used 1,200 four-champion
games on distinct boards starting at 8,921,000,000. A second 1,200 games
rotated one champion through every seat on the first 300 boards against
three heuristics. The champion won 615/1,200 there. Both fields used
CPU inference without player trades. Every recorded action sequence
reproduced its terminal result. Only champion seats enter the analysis.

For each seat and category, take the first position where the diagnostic
alternative differed. Compare the logged move with that alternative on
clones of the actual state, retaining hands and deck. Play both to the
end with four heuristic bots, six times with paired dice and separate
theft streams. The public decision rules never see the hidden state.
Include winning seats to charge the alternative for wins it gives up.

Each delta sums the paired win differences divided by six, in wins over
all 4,800 champion seats or all 1,200 seats facing heuristics. Zero
opportunity contributes zero. SE is the standard error of that sum
clustered by board, including all rotations. Rank by the champion delta.
The loss columns count distinct losing seats with an opportunity, out of
3,600 and 585 respectively.

| Rank | Alternative | Losses vs champions | Delta (SE) | Losses vs heuristics | Delta (SE) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Block more production, same victim | 2,000 | +3.33 (6.23) | 373 | -3.83 (3.96) |
| 2 | Play knight before rolling while blocked | 1,045 | +2.17 (4.84) | 170 | +0.50 (2.47) |
| 3 | Steal from highest safe visible scorer | 834 | +1.50 (6.08) | 115 | +2.50 (3.18) |
| 4 | Play knight instead of ending turn | 1,435 | -5.83 (8.80) | 254 | -5.67 (4.80) |
| 5 | Use heuristic Year of Plenty selection | 704 | -18.83 (5.32) | 117 | -5.33 (3.13) |
| 6 | Maximize Monopoly haul of at least three | 620 | -19.00 (6.74) | 110 | -6.67 (3.50) |
| 7 | Change road route or take available award | 3,173 | -28.83 (11.95) | 509 | -4.17 (6.43) |
| 8 | Use heuristic bank/port exchange or save | 3,054 | -33.67 (10.96) | 507 | -10.83 (6.02) |
| 9 | Bring city or settlement forward | 546 | -45.50 (6.47) | 96 | -16.50 (3.90) |

The top three estimates are smaller than their standard errors.
Opportunities overlap and the deltas cannot be added. These comparisons
measure specific alternatives under cheap continuations. They cannot
attribute individual losses to a mistake or estimate the value of
perfect play. No opening change was tested.

| Observed event on a losing champion seat | vs champions | vs heuristics |
| --- | ---: | ---: |
| Robber moves / successful steals | 20,908 / 20,854 | 3,681 / 3,662 |
| Rolls while blocked / with legal knight | 28,385 / 2,242 | 4,780 / 361 |
| Blocked production units / idle turns after a hit | 21,550 / 6,906 | 3,317 / 1,074 |
| End turns with playable knight / Monopoly / Plenty | 4,005 / 1,123 / 776 | 735 / 207 / 115 |
| Monopoly plays / cards taken | 1,213 / 7,721 | 205 / 1,311 |
| Plenty plays | 1,342 | 249 |
| Bank / port trades | 9,488 / 8,666 | 1,551 / 1,358 |
| Turns ending after trade with no subsequent purchase or build | 4,035 | 631 |
| Road awards taken / lost | 1,156 / 812 | 172 / 62 |
| Cities / settlements after setup | 4,072 / 5,266 | 714 / 783 |
| Decisions with both city and settlement legal | 116 | 24 |

Blocked units count building levels on a rolled, blocked tile before
bank limits. An idle turn ends after such a hit with no intervening
placement or purchase. Activities such as playing a knight can still
occur. This is a proxy for lost tempo. An idle turn could have occurred
even with the missing cards. Winners also suffer blocks. In self-play
they averaged 7.32 blocked units each versus 5.99 for losers.

The build probe prioritizes an available city over a settlement or
either build over buying a card, building a road or ending the turn.
The road probe uses the existing connection planner. The trade and
Plenty probes use the heuristic's goal priorities on trade, Plenty and
end-turn decisions. The victim probe uses the heuristic to break ties
among the highest visible scorers. The deployed experiment keeps the
champion tie break and tactical defenses.

## Opt-in search and screen

[Task 33](../tasks/33_robber_pressure.md) fixed the selection order and
gates before implementation. Use presets from catan.rl.pressure_audit
with the v3a-combined weights. Only the endgame setting changes. The
existing endgame tactics have priority, including urgent robber defense.
All new modes use public information and keep the same opening, adaptive
rollouts and weights. The v6 teacher does not implement these new modes.

- **tile** keeps the victim and considers legal thefts that avoid
  blocking our own buildings. Switch only for a strictly higher product
  of dice pips and total adjacent building levels.
- **unblock** plays a legal knight when the planner chose to roll and
  the robber is on our production.
- **victim** redirects a missed theft or lower-scoring target to a safe
  theft from a rival with the highest eligible visible score. The
  champion's robber scorer breaks ties.
- **tile_unblock** combines the first two. **pressure** combines all
  three, choosing the victim before the tile.

On 80 reused boards from 8,921,000,000 each mode faced three champions
in all four seats. All 80 baseline winners matched the diagnostic logs.
The evaluator shares identical moves, cloning the game and RNG at
disagreements. Playing all 20 rotations independently on the first
screen board reproduced all 20 winners.

| Mode | Wins / 320 | Gained / lost | Serving p95 ms | First pick p95 ms |
| --- | ---: | ---: | ---: | ---: |
| tile | 86 | 19 / 13 | 34.90 | 321.59 |
| unblock | 77 | 14 / 17 | 31.42 | 303.34 |
| victim | 77 | 9 / 12 | 29.20 | 333.89 |
| tile_unblock | 86 | 27 / 21 | 33.08 | 301.23 |
| pressure | 81 | 31 / 30 | 31.51 | 313.46 |

All five met both screen latency limits. The predeclared tie order
selected **tile**. The [frozen record](robber_pressure_frozen.json)
includes all five screens and the source and planner digests.

## Next experiment

On [replaying the original 1,200 champion boards](robber_pressure_tiles.json),
tile would change 4,976 of 28,446 placements. Of these changes, 2,518
reduce blocked production for the actual theft target and 2,116 raise it.
For the 15,261 subsequent rolls before the robber next moved or play
ended, the new tiles would block 4,950 production units versus 4,026.
The intended victim's share falls from 2,980 to 2,679. This calculation
holds later moves, buildings and dice fixed and ignores supply limits.
Try maximizing total denial subject to preserving the chosen victim's
blocked production. Compare it against the same matched baseline with
new confirmation seeds.

## Reproduce

Use the repo venv with the test and RL extras and unused output paths.
The commands reuse known seeds. They cannot establish a fresh promotion.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -u -m catan.rl.loss_replay --output runs/next32-loss-repeat
.venv\Scripts\python.exe -u -m catan.rl.loss_analysis --output runs/next32-loss-repeat
.venv\Scripts\python.exe -m catan.rl.loss_analysis --output runs/next32-loss-repeat --tiles
.venv\Scripts\python.exe -u -m catan.rl.pressure_audit screen --output runs/next32-pressure-repeat
.venv\Scripts\python.exe -u -m catan.rl.pressure_audit confirm --output runs/next32-pressure-repeat
.venv\Scripts\python.exe -m pytest -q tests/next32 tests/robber_pressure tests/rl_v6 tests/portable_app tests/game_feel
~~~

The original run used runs/next32-loss and runs/next32-pressure with
six single-thread workers. Confirmation used --publish. It requires a
new confirmation directory, rechecks the frozen settings and source
digests, and recomputes promotion from the counts and timings. Installation
requires a new destination and verifies reloaded weights and settings
before renaming the pending file to best.pt.

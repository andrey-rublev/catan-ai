# Rival replies in the opening forecast

**Keep v3a-combined.** The frozen `rival_blend` candidate missed the
champion threshold by five wins. It passed the heuristic and serving
checks. No checkpoint was installed. Both modes remain opt-in.

## Fresh confirmation

The [audit](rival_opening.json) covers boards 9,200,000,000 through
9,200,000,599 with all four candidate seats in each field. Six CPU
workers used one thread each and player trades were disabled. Draws
count as non-wins. Neither field had any draws. The source checkpoint
digest matched before and after evaluation.

| Three opponents | Wins | Rate | 95% Wilson interval | Gate |
| --- | ---: | ---: | ---: | --- |
| v3a-combined | 637/2,400 | 26.54% | 24.81% to 28.34% | Lower bound must exceed 25%, requiring 642 wins |
| HeuristicBot | 1,184/2,400 | 49.33% | 47.34% to 51.33% | Passed the 46% minimum |

After the league workers exited, the pinned serving timer measured
1,011 non-forced `NeuralBot.act` calls over 20 games against heuristics
from 9,200,002,400. Mean latency was 24.42 ms, **p95 was 29.07 ms**
against the strict 50 ms limit, and the maximum was 1,118.58 ms.
Loading and transport are excluded.

A separate pinned comparison timed just the first settlement in each
of the 20 screen timing positions from 8,921,000,320. Heuristics played
until the candidate seat, cycling through seats zero to three. I timed
the champion then the blended candidate on the same position. **First
pick p95 rose from 294 ms to 1,099 ms.** Median milliseconds by seat
rose from 283, 250, 253, 246 to 1,095, 848, 612, 248. The overall
serving gate does not constrain these rare calls individually.

## When a changed opening mattered

The candidate changed 513 of 1,800 eligible first picks (28.5%).
Of those, 348 changed the winning seat. Compared with the shared
all-champion game, the candidate won 105 rotations it would have lost
and lost 68 it would have won. In the other 175 winner changes, one
rival replaced another as winner.

| Seat | Changes | Champion wins in that seat | Candidate wins | Net |
| --- | ---: | ---: | ---: | ---: |
| 0 | 171 | 139 | 152 | +13 |
| 1 | 167 | 157 | 169 | +12 |
| 2 | 175 | 144 | 156 | +12 |
| 3 | 0 | 160 | 160 | 0 |

The Wilson interval is the requested nominal per-game calculation.
Rotations on one board are correlated. Across 600 boards, the candidate
won zero rotations on 56, one on 457, two on 81 and three on six.

## Return sites on reused boards

I replayed 40 four-champion setups from 8,922,000,000. After each real
first settlement I simulated the intervening setup moves and the player's
return, then compared the predicted site with the legal moves and actual
pick when that player acted again. For the two original tables the player
uses the draft planner on return. The new table uses the bounded policy for
both the rivals and that return. Two additional replay controls change
only one of those roles at a time relative to the draft table.

| Forecast | Taken directly | Blocked by a neighbor | Still legal | Exact match |
| --- | ---: | ---: | ---: | ---: |
| Draft | 32 | 25 | 63 | 41 |
| Heuristic rivals | 35 | 27 | 58 | 29 |
| Bounded rivals only | 22 | 22 | 76 | 43 |
| Bounded return only | 32 | 25 | 63 | 39 |
| Bounded champion for both | 25 | 22 | 73 | 45 |

Each row covers the same 120 first picks in seats zero through two.
Exact matches are a subset of legal predictions. For the fourth seat
all 40 predictions per model stayed legal since no rival intervenes.
On board 8,922,000,005 seat zero played action 121. A rival took the
draft prediction (94) and a neighboring settlement blocked the heuristic
table's prediction (89). The bounded forecast and actual return both
picked 114. These are engine action IDs.

Changing rival picks alone left 13 more sites legal than the draft
table. Changing only the player's return policy left the count unchanged.
For the policy using both changes, the largest improvement was for the
first seat. Legal predictions rose
from 15/40 with draft rivals to 21/40 and exact matches from 8 to 15.
The next two seats together had 30 exact matches versus 33 for draft.
These replays measure prediction on champion choices. The strength of
alternative first picks needs a full game comparison.

## Search

The [brief](../tasks/28_rival_opening.md) specifies two new values of
`SearchConfig.balanced_opening`. Use either preset in
`catan.rl.rival_audit.PRESETS` with the v3a-combined weights.
Only first settlements in seats zero through two are eligible.

Start with the full champion forecast. Keep its three highest scoring
sites. For each, simulate through the player's return settlement using a
smaller balanced forecast for every subsequent settlement. Each simulated
actor sees its own view. It scores its four highest draft sites with the
first three of the usual twelve paths at each of two tables. These inner
tables still use the old draft and heuristic policies, bounding the work.
The three-path subset loses the full schedule's balance.

Replay that setup prefix at both outer tables, then use their original
policies for any remaining seats. Reuse the original random stream so the
same 24 paths evaluate each finalist. Keep the original draft weight.
`rival_blend` averages the revised and original scores, while
`rival_full` uses the revised scores alone. Real return decisions,
roads and subsequent play retain the champion policy. The new modes are
serving experiments. The v6 teacher has no implementation of these modes.

## Screen and verification

Each mode faced three champions on all four rotations of 80 boards
from 8,921,000,000. The changed counts are relative to the champion
on the same 240 eligible positions. Serving used 20 games against
heuristics from 8,921,000,320 for each mode.

| Mode | Changed first picks by seat | Wins / 320 | Rate | Overall p95 |
| --- | --- | ---: | ---: | ---: |
| rival_blend | 18, 18, 22 | 83 | 25.94% | 40.60 ms |
| rival_full | 28, 32, 38 | 79 | 24.69% | 42.77 ms |

Both met the screen latency limit. The [frozen record](rival_opening_frozen.json)
selects the blended scores by four wins. Only this setting entered confirmation.

Against champions, each seat can deviate only on its first pick. The runner
shares identical play and clones the game with its RNG when a candidate
deviates. From that point on all four players use the champion. The two
screen modes share the same forecasts and can reuse the same branch if
they pick the same site. The screen time in both rows is the joint time.
The heuristic field runs each game independently.

Independent rotations reproduced all four winners for the blended policy
on 8,921,000,002 and all four for full replacement on 8,921,000,000.
On the seat-three rotations the serving choices matched v6 search on
all 438 non-forced decisions across the two games.

## Reproduce on CPU

From the repository root, use the test and RL extras and a readable
`checkpoints/v3a-combined/best.pt`. Choose unused output directories.
These commands repeat known boards and cannot establish fresh evidence
for another promotion.

~~~powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.rival_opening --workers 6 --output runs/rival-diagnostic-repeat
.venv\Scripts\python.exe -u -m catan.rl.rival_audit screen --workers 6 --output runs/rival-repeat
.venv\Scripts\python.exe -u -m catan.rl.rival_audit confirm --workers 6 --output runs/rival-repeat
.venv\Scripts\python.exe -m pytest -q tests/rival_opening tests/next27 tests/rl_v6
~~~

The original league used `runs/rival-opening-9200000000` and added
`--publish` only for confirmation. Confirmation reads the on-disk
selection and requires a new confirmation directory. Publication
recomputes the gate from counts, checks the champion digest and requires
an unused `checkpoints/v3a-rival-opening` directory. It checks the
reloaded settings and all tensors before exposing `best.pt`.

## Next experiment

Try a small setup policy trained on the champion's ranked replies from
separate boards. Use it for the intervening rivals and leave the player's
return on the draft planner. On the 120 replay positions, changing only
the rival model kept 76 predictions legal, compared with 73 for the
combined change. It also lost two exact matches. Screen both metrics,
first-pick latency and game wins before a new independent gate.

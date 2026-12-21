# Combined opening and endgame search

**Installed v3a-combined as the new Hard AI.** Balanced opening, endgame
tactics and adaptive rollouts together passed all three checks. The
champion result cleared the 642-win minimum by one win.

## Fresh confirmation

The [audit](combined_search.json) records 600 fresh boards from
9,000,000,000 through 9,000,000,599 per field, with the candidate in
each seat once per board. Six single-thread CPU workers played without
player trades. Draws count as non-wins. Neither field had any draws.

| Three opponents | Wins | Rate | 95% Wilson interval | Requirement |
| --- | ---: | ---: | ---: | --- |
| v3a-search2 | 643/2,400 | 26.79% | 25.058%–28.600% | Lower endpoint above 25% |
| HeuristicBot | 1,206/2,400 | 50.25% | 48.25%–52.25% | Rate at least 46% |

These are nominal per-game intervals. Rotations of a board may correlate,
so the narrow pass warrants caution. This confirmation estimates the
combined preset's strength and cannot isolate individual contributions.

After the workers exited, one pinned CPU timed 1,055 non-forced
`NeuralBot.act` calls against heuristics in 20 games from 9,000,002,400.
The mean was 15.73 ms, **p95 was 33.78 ms** against a strict 50 ms limit,
and the maximum was 307.17 ms. The timer excludes loading and transport.
Individual opening decisions can exceed the overall p95.

The server's default checkpoint lookup selected
`checkpoints/v3a-combined/best.pt`. All 36 tensors matched v3a-search2,
whose file digest stayed unchanged. In four further games against
heuristics from 9,001,000,000, rotating seats, all 186 non-forced server
choices matched a planner using the source weights and frozen settings.

## Matched screen

The [brief](../tasks/21_combined_search.md) fixed five presets and the
selection rule. Each faced three v3a-search2 bots in all four seats on
boards 8,921,000,000 through 8,921,000,079. The script wrote the
[frozen selection](combined_search_frozen.json) before starting confirmation.
It picked the most wins, with ties going to the earlier row.

| Preset | Draft weight | Defensive overrides | Rollout worlds | Wins / 320 |
| --- | ---: | --- | --- | ---: |
| combined | 0.008 | On | 5 | 86 (26.88%) |
| light | 0.004 | On | 5 | 82 (25.63%) |
| finish | 0.008 | Off | 5 | 86 (26.88%) |
| light_finish | 0.004 | Off | 5 | 82 (25.63%) |
| **adaptive** | **0.008** | **On** | **3 to 10** | **90 (28.13%)** |

All rows used the champion's weights, the [balanced settlement forecast](balanced_opening.md)
and the [four-action finish search](endgame.md). All decisions use the acting
player's public snapshot. The opening weight multiplies the draft score
added to the mean forecast value. Setting `balanced_opening="light_prior"`
halves that weight. Setting `endgame="finish_only"` skips the extra robber
and road defenses when no win is proven. Boolean flags retain their original
behavior.

The selected preset uses both original flags plus `adaptive=True`.
After setup, the adaptive planner starts with three shared worlds. If
multiple moves are within 0.045 of the best score, it adds seven worlds
for those moves. It also separates dice from theft randomness. Its four-win
screen margin is small, and its screen interval of 23.48% to 33.29% includes
parity. Equal counts with and without defense do not imply identical moves.

## Next experiment

Try a short finish search for simulated rivals in late-game rollouts.
First check for wins within two moves, with a per-decision work cap.
Use only each simulated player's own observation and measure the cost
against the same serving budget.

I replayed 40 four-champion games from 8,922,000,000 through 8,922,000,039.
On each turn I took the first non-forced main-phase position where
`winning_line` found a finish. I verified the line on a clone and let
the rollout heuristic play out the turn on a separate clone.

| Actions in verified line | Turns | Heuristic missed the win |
| ---: | ---: | ---: |
| 1 | 8 | 2 |
| 2 | 16 | 6 |
| 3 | 13 | 5 |
| 4 | 1 | 1 |
| Total | 38 | 14 |

On board 8,922,000,004, turn 62, seat 1 had eight points including two
hidden points. The heuristic built edge 47 and ended its turn with a
road length of four. Building edges 46 and 52 instead connected a
seven-edge road, overtook the five-edge leader and won. This replay
measures the heuristic on real positions. How often the same error
changes a rollout ranking remains an open question.

## Reproduce

From the repo root with the RL and test extras installed, use a new
output directory. The command replays the fixed boards, so it cannot
serve as a fresh gate for a future candidate.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.combined_search --workers 6 --output runs/combined-repeat
.venv\Scripts\python.exe -m pytest -q tests/combined_search tests/next20
```

The original command used `--output runs/combined-search-9000000000 --publish`.
The script checks the gate, verifies the v3a-search2 source digest and
requires a new destination directory before installing. It reloads the
pending model and verifies its settings and tensors before exposing
`checkpoints/v3a-combined/best.pt`.

# Endgame tactics

**Keep v3a-search2 as champion.** The candidate needed 642 wins against
three champions and recorded 625. It passed the heuristic and latency checks.
No checkpoint was installed.

## Confirmation

The [saved audit](endgame.json) covers 600 fresh board seeds from
8,319,000,000 to 8,319,000,599, with the candidate playing each seat once
on every board in both fields. Six CPU workers played with player trades
disabled. Draws count as non-wins and neither field had draws. The 95%
Wilson intervals are nominal per-game intervals because rotations of
the same board can correlate.

| Three opponents | Wins | Win rate | 95% Wilson interval | Requirement | Result |
| --- | ---: | ---: | ---: | --- | --- |
| v3a-search2 | 625/2,400 | 26.04% | 24.33–27.83% | Lower bound above 25% | Fail |
| HeuristicBot | 1,197/2,400 | 49.88% | 47.88–51.87% | Rate at least 46% | Pass |

After the league workers exited, the serving timer ran 20 games against
heuristics from seed 8,319,002,400 on one pinned logical CPU with
single-thread BLAS and PyTorch. Over 1,029 non-forced `NeuralBot.act`
calls, mean latency was 10.40 ms, **p95 was 29.46 ms** (below 50 ms)
and the maximum was 160.81 ms. Times exclude model loading and transport.
The p95 is across all decisions and does not bound individual turns.

## Search

The [brief](../tasks/19_endgame.md) fixes the gate and seeds. The candidate
uses the v3a-search2 weights and forecast planner with one change,
`endgame=True`. Existing checkpoints default to false. The opt-in preset is
`catan.rl.balanced_opening.ENDGAME`.

Before policy ranking and the free-road shortcut, look for a win at seven
or more points, counting the acting player's own hidden points. Try one
through four actions with a shared budget of 256 simulated steps per
decision. Rebuild a game from the public view with a separate random stream.
Each branch must finish with an engine win. Replan on the next decision.

The search covers cities, settlements, roads, bank and harbor exchanges,
playable development cards and both awards. It can play a knight last to
win before theft, or take longest road with free placements before rolling.
Monopoly gains are known from the bank and own hand, regardless of which
opponent holds each resource. The search never rolls, draws, steals or
assumes agreement to an offer. The depth and work limits can miss finishes.

If no win is found, consider rivals with eight or more visible points.
When moving the robber, prefer a theft from the highest ranked eligible
rival and use the champion's tile scoring among those moves. Rank by visible
points, then development card count and resource count. For a road threat,
look for a settlement that strips the rival's award or take their only
award-winning edge if they have at least two resources. These are defensive
estimates. A rival can lack the right cards or win another way. Without a
tactical choice the original planner runs unchanged.

## Diagnostic replay

I replayed the 40 four-champion games from 8,316,002,000 through
8,316,002,039. At each non-forced decision with a winning line I checked
the sequence on a clone and separately let the new bot replan on another
clone. Both won within four actions on all 108 such decisions. Multiple
decisions can occur on the same turn.

Counting once per turn in main and free-road phases gave 47 opportunities.
The original champion missed nine, including three two-action and six
three-action finishes. The seat later lost four of these games. On
8,316,002,004, turn 50, seat 1 traded grain for brick then built roads
15 and 21 (actions 223, 20, 26) to win. The original move was action 224,
trading grain for wool. These replays measure conversion from known
positions. The league measures the effect over complete games.

## Next experiment

Estimate how often each rival can finish next turn when comparing moves.
In the same 40 games, one winner gained the road award off-turn and won
without acting. Of the 39 others, 18 started their final turn below eight
visible points. With hidden points included, 25 started at nine. Cities
and settlements accounted for 29 of the 39 winning moves.

Simply changing robber targets has limited room in this sample. In the
three turns before those wins, the eventual winner was a legal theft
target 18 times across 15 games. The champion picked that player 17 times.
The new rule would have picked them 16 times on the same snapshots.
The winner is known only in hindsight, so these counts cannot establish
which theft was best.

Try sampling rival hands and hidden points from the public snapshot,
then use a small finish search after simulated rolls in the existing
one-round forecasts. Compare the same samples across candidate moves.
Measure whether this improves choices about spending, holding or blocking,
then gate the new policy on independent boards.

## Reproduce

From the repo root, with the test and RL extras and the original
`checkpoints/v3a-search2/best.pt`, run the following in PowerShell.
Use a new output path. The example uses another seed range.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m catan.rl.balanced_opening --endgame --seed 8329000000 --workers 6 --output docs/endgame_repeat.json
.venv\Scripts\python.exe -m pytest -q tests/next18 tests/endgame
```

The confirmation used seed 8319000000 and `--publish`. Publication requires
all three checks to pass, an unchanged source digest and a new destination
directory. Omit `--publish` when reproducing measurements.

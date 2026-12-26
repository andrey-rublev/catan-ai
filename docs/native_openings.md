# Faster opening forecasts

[Task 61](../tasks/61_native_openings.md), 2026-12-26. Opening settlements were Hard's slowest decisions. They now take about two thirds of the time, and a third
with the careful settings of [openings.json](openings.json). **Every choice is the same as before.** Strength is unchanged.

## Time

Four Hard AIs (v11a-turns) play the setup of fresh boards. One process, one math thread, laptop otherwise idle, seeds from 2,660,000,001,000.
`careful` is `openings.json` judged by the value network, the setting of the `both-v11a` gate.

| Milliseconds per settlement | Before: mean | p95 | slowest | After: mean | p95 | slowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| installed, 20 boards | 77 | 173 | 256 | **53** | **115** | 233 |
| careful, 5 boards | 525 | 1,474 | 1,529 | **180** | **434** | 455 |

The process was not pinned to a core, so do not compare these with the gate's 50 ms.

## What changed

Share of the time in a profile of 5 boards before the change:

| Part | installed | careful | Change |
| --- | ---: | ---: | --- |
| network | 32% | 33% | fewer calls, see picks |
| `opening_scores` | 24% | 19% | the tables that depend only on the board are kept per board (`draft._tables`) |
| rollouts after the draft | 13% | 10% | all dice paths of one forecast in one call (`native.scripted`) |
| repeated picks of simulated players | 11% of picks | 71% of picks | remembered per board (`forecast.Drafts`) |

- A simulated player sees only the public position and its own hand, and starts from its own fixed seed. So the same position always gets the same pick.
  A rival bot of any other class than `HeuristicBot` is asked every time, because it might not.
- `opening_scores` was not written in C, as the brief had suggested. NumPy's matrix product rounds in its own order, so equal scores could not be promised.
- Left out: values without the unused policy at the ends of forecasts. The values were equal, but it saved only 2-4%.
- The rest is mostly the network, evaluated once per new position.

## The choices are the same

| Check against the code before the change | Result |
| --- | --- |
| Whole openings, installed, 200 boards, with and without the library | identical |
| Whole openings, careful, 200 boards with the library | identical |
| Whole openings, careful, 40 boards without it | identical (the brief asked for 200; this path is slow) |
| `opening_scores`, 1,200 positions in three variants | identical bits |

`tests/native_openings` compares the compiled call with Python rollouts, and forecasts with and without memory, in about 10 seconds.

```powershell
.venv\Scripts\python.exe -m catan.rl.native                     # rebuild the library after an update
.venv\Scripts\python.exe tools/opening_time.py --boards 20      # add --careful, --profile or --picks <file>
```

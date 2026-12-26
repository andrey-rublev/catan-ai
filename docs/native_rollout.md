# Compiled rollouts

`catan/rl/native.py` and `catan/rl/native_rollout.c`, 2026-12-26. Hard's search deals the hidden cards, plays on with HeuristicBot and judges the position it
reaches, hundreds of times per decision. That was pure Python. It is now also a small C library that makes **the same decisions in about half the time**.
The library is optional: without it, or with one built from another version of the source, the Python code plays.

```powershell
.venv\Scripts\python.exe -m catan.rl.native     # needs Visual Studio's C++ tools; takes a few seconds
```

The result, `catan/rl/native_rollout.dll`, is not in git. **Build it again after changing the C file, and stop programs that use it first.** It needs no other
files, so it can be copied to the PC. `packaging/build.py` builds and bundles it. `TIDEHOLD_NATIVE=0` turns it off.

## What is compiled

| Part | Python original |
| --- | --- |
| Rules after setup, without player trades | `catan/engine/game.py`, `roads.py` |
| HeuristicBot's choices | `catan/rl/fast_rollout.py` |
| Dealing the hidden cards, with Python's random generator | `determinize` in `catan/rl/search.py` |
| The network's inputs | `catan/rl/encode.py` |

The planner, whole-turn plans, trade replies and opening forecasts use it. Networks still run in NumPy. The Python versions stay as the reference: change a rule or
HeuristicBot there first, then here, and the tests show any difference.

## Same decisions

- `tests/native_rollout/` compares winners, every input of the network and the state of the random generator, exactly, on positions with 30% random moves
  mixed in. Some rollouts run to the end of the game.
- v11a-turns played 27 whole games with trades. On all 9,098 decisions, 432 of them in the setup, it chose the same move with and without the library.
  The first 2,743 were checked before the dealing was compiled, the other 6,355 after.

## Time

`tools/quick_turns.py`: the release gate's timing games (20 games, one pinned laptop core, seeds from 2,601,000,000,000), p95 in ms.

| Whole-turn budget | Trades | Builds |
| --- | ---: | ---: |
| `fast`, as installed, in Python | 39.8 | 48.4 |
| `fast` | 21.8 | 25.7 |
| `wide` (250 turns listed, 10 kept, 4 + 20 worlds) | 31.3 | 35.5 |
| **`large`** (400, 10, 8 + 32) | 32.9 | **44.1** |
| `deep` (400, 12, 12 + 48) | 37.5 | 51.4 |
| `huge`, the Expert level (400, 16, 16 + 64) | 53.0 | 60.1 |

The rule, fixed before the first timing, sends the largest budget of at most 47 ms to the release gate. A first timing without compiled dealing (seeds from
2,600,000,000,000) gave `large` 57.5 ms, which would have sent `wide`. The dealing was then compiled and everything timed again on new seeds. No strength had been
measured by then.

## Does the larger budget make Hard stronger?

**Not known yet.** The release gate `runs/large-v11a` has been running since 2026-12-26 04:30 (settings `docs/turn_plans_large.json`, seeds from
2,610,000,000,000, log `runs/large-v11a-gate.log`). The usual rule: at least 1,259 of 4,800 wins against three v11a-turns, at most 24 wins behind on 2,400
paired games against heuristics, p95 below 50 ms. Offline, `large` gained 17.9 +- 5.3 win points per 100 decisions over `fast`
([deep_turns.md](deep_turns.md)), but offline gains have failed to predict a match before.

`runs\run-large-gate.cmd` resumes it after a reboot. Do not change `catan/rl`, `catan/engine` or `catan/bots`, and do not rebuild the library, until it ends.

If it passes, a Hard AI with this budget stays under 50 ms only with the library. Without it, it would take about twice as long.

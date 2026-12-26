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

## Listing the turns, 2026-12-26

The table above is from before this step. After it, in the slowest tenth of main-phase decisions with `large` (50 ms on average), 11.9 ms went into listing the
turns, 9.6 into encoding where they end and 19.7 into the network. `reach` in the C file now does the first two in one call: the same plans in the same order,
with the same inputs. `native.turns` returns nothing if more than 4,096 positions come up, and Python lists them.

`tools/quick_turns.py` again, on new seeds from 2,602,000,000,000, with the same rule (at most 47 ms):

| Whole-turn budget | Trades | Builds |
| --- | ---: | ---: |
| `fast`, as installed, in Python | 42.5 | 46.6 |
| `fast` | 14.9 | 18.2 |
| `wide` | 18.4 | 21.9 |
| `large` | 27.1 | 30.2 |
| `deep` | 31.8 | 36.9 |
| **`huge`**, the Expert level | 42.2 | **46.5** |

Two more ranges of 20 games, from 2,621,000,000,000 and 2,621,000,001,000, gave `huge` 47.3 and 43.5 ms for builds.

- The listing matches Python on more than 500 positions at many limits (`tests/native_rollout`).
- v11a-turns chose the same move with and without the library on all 5,187 decisions of 14 whole games, half with `fast` and half with `huge`.
- What is left is mostly the network: 33 of 46 ms in slow decisions with `huge`. A search for repeated work there found nothing worth 5%. The slowest
  decisions of all are now opening settlements, about 76 ms, but they are fewer than 3% of the timed ones.

## Does a larger budget make Hard stronger?

**`large` missed**, 2026-12-26 (`runs/large-v11a`, seeds from 2,610,000,000,000, spent): 1,255 of 4,800 against three v11a-turns, 26.15% (95% 24.92-27.41%,
needed 1,259 wins), and 52.1 ms for builds. Against heuristics it won 59.88% and v11a-turns 59.38%. Not installed, not to be rerun.

**`huge` missed by seven wins**, 2026-12-26 (`runs/huge-v11a` on the PC, seeds from 2,620,000,000,000, spent): 1,252 of 4,800, 26.08% (95% 24.86-27.34%).
Against heuristics it won 64.21% and v11a-turns 62.46% on the same boards. Not installed, not to be rerun.

**`deep` together with judged openings passed**, 2026-12-26 (`runs/both-v11a` on the PC, seeds from 2,640,000,000,000): 1,323 of 4,800 against three
v11a-turns, 27.56% (95% 26.32-28.84%). Against heuristics it won 62.75% and v11a-turns 62.38% on the same boards. **It is the Hard AI `v11a-both`.** Judged openings missed their own gate by two wins ([opening_values.md](opening_values.md)) and change other decisions than the budget does.
`huge` with them took 52.6 ms on the laptop. `deep` with them took 39.8 and 37.9 ms (20 games each from 2,621,000,002,000 and 2,621,000,003,000), so `deep`
was chosen, before any game. The gate on the PC measured 17.7 ms for trades and 20.7 ms for builds.

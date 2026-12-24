# Large turn plans as a teacher: not worth a PC run

Idea behind `rl_v11`: teach the policy the first moves that large-budget turn plans find, so its shortlist stops missing them.
`tools/turn_teacher_probe.py` tests this offline. The rule was fixed in that file before the first judged position.

**Result: it can be learned a little, but it gains almost nothing on top of today's Hard AI (`v7a-turns`).**

## Learning

400 games by the Hard AI (seeds from 2,460,000,000,000), 42,877 training and 5,934 validation decisions, split by game.
The teacher changes 24.7% of the validation decisions. The value network is never touched.

| Validation | Loss | Teacher's move first | In the top 3 | In the top 3, changed moves only |
| --- | ---: | ---: | ---: | ---: |
| Policy today | 1.105 | 70.4% | 91.3% | 66.0% |
| `head`: policy layers refitted | 0.903 | 72.0% | 92.4% | 72.9% |
| `full`: separate ranking network | 0.848 | 72.3% | 92.7% | 73.3% |

`full` overfits after two passes, so more games might help a little.

## Value

753 positions from 119 fresh games (seeds from 2,461,000,000,000). Each bot plays its own whole turn, then HeuristicBots continue on 64 shared
fresh worlds, scored by the unchanged value network. Gains in win points per 100 turns against today's Hard AI, 95% intervals by game:

| Policy | Without turn plans | With `fast` turn plans |
| --- | ---: | ---: |
| today | -130.9 +- 30.6 | 0 |
| `head` | -95.0 +- 25.2 | +1.2 +- 4.1 |
| `full` | -91.4 +- 26.1 | **+3.3 +- 3.2** (primary) |

- The primary rule passed, but only just, and the gain is about 1/40 of what turn plans themselves are worth on this scale. Turn plans won 2.7
  points at the gate, so a gain this size would be far below what a 4,800-game gate can see.
- The `large` budget is not better than `fast` here (-3.6 +- 13.5). The teacher has nothing measurable left to teach.
- Without turn plans the lessons are worth about 36-40 points: the policy does learn, but `fast` already finds those moves.

These numbers use the champion's own value network. They show that the search is close to the best it can do *with that network*, and say nothing about
the network's own mistakes. That is the next place to look: `tasks/51_value_probe.md`.

`SearchBot.main_policy` (off by default) lets experiments rank main-phase moves with other weights.

## Reproduce

```powershell
.venv\Scripts\python.exe tools/turn_teacher_probe.py collect --games 400
.venv\Scripts\python.exe tools/turn_teacher_probe.py fit --kind head --lr 0.001
.venv\Scripts\python.exe tools/turn_teacher_probe.py fit --kind full
.venv\Scripts\python.exe tools/turn_teacher_probe.py judge --games 120
```

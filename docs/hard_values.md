# Values learned from games between Hard AIs (`rl_v11`)

`tools/hard_values.py` ([task 54](../tasks/54_hard_values.md)). Better values are worth a lot, but values taught by HeuristicBot playouts won no games
([value_probe.md](value_probe.md)). This run teaches them from games that four trading Hard AIs finish. The rules were fixed in the file before the
first training game. **It passed its first check and its match**: 653/2,400 = 27.21% against three Hard AIs.

## How it works

- At each turn of a Hard AI game, one of the turns the search would keep is carried out, HeuristicBots play one round, and that is where the search
  would ask for a value. Four `v7a-trader` seats then finish the game once, on freshly dealt hidden cards.
- The label is simply who won. Each position is turned by a random board symmetry on every pass.
- One turn per position, not several. Nearly all the time goes into finishing games, so more boards cost nothing extra.
- Two starts, today's network and the HeuristicBot-taught one. One training seed in 12 chooses between them.

## When it stops

After 6 hours the new network must have less squared error than today's on held-out games, with the whole 95% interval above zero.

**Today's network is recalibrated first.** The probe found it about 2 points too hopeful. Learning that alone would lower the error, but it raises every
turn alike and chooses no better turns. The rule in the task did not guard against this.

**It must beat today's network without recalibration too** (added 2026-12-24, before any fit was judged). On the 963 held-out games (48,402 positions)
today's network turned out to be well calibrated already: offset -0.03, slope 1.01. Recalibrating it on a few games only adds noise and makes it easier
to beat. With 13 choosing games its error rose by 3.0 thousandths; with 100 it can still rise by 0.3.

It must also have less error than the HeuristicBot-taught network. That one is a possible start, and unchanged it could pass although it already lost
its match (24.5%).

If it goes on, it collects for 19 hours in all, fits again and plays 600 boards x 4 seats against three Hard AIs. Bar: 26.5%.

## First check: passed

After 6 hours: 713,742 training positions, including the laptop's games. Squared error on the 963 held-out games, in thousandths below today's network
(95% by game):

| Network | Against today's, recalibrated (primary) | Against today's as it is |
| --- | ---: | ---: |
| **New** | **+1.79** (1.31 to 2.28) | **+1.69** (1.22 to 2.17) |
| HeuristicBot-taught | +0.36 (-0.04 to 0.75) | +0.26 (-0.13 to 0.64) |

The new network started from the HeuristicBot-taught one, but the start from today's network came out almost equal. This is the first network to
predict Hard AI games measurably better. It does not show that it wins more: earlier networks also passed offline checks and then lost their match.
A copy is on the laptop as `runs/hard_values/value-first.npz`, because the final fit replaces `value.npz`.

## Final match: passed

After 19 hours: 1,917,485 training positions. On the held-out games the final network has 2.32 thousandths less squared error than today's, recalibrated
(95% 1.81 to 2.83), and 2.29 less than today's as it is (1.78 to 2.79).

**653/2,400 = 27.21%** against three Hard AIs (95% Wilson 25.47-29.02%, by board 25.68-28.73%). The bar of 26.5% needed 636 wins. This is the first value network to
pass. The opening was not under test: v7a-turns played it in every seat. It then passed the release gate and is
the Hard AI since 2026-12-25: [serve_values.md](serve_values.md).

The network is `runs/hard_values/value-final.npz` on both computers. The PC goes on collecting games in the meantime, because more games still help.

## Early match with the 6-hour network: just missed

`tools/early_values.py`, on the laptop while the PC went on collecting. The rule was committed before the first game: the match of this run with
`value-first.npz`, twice as many boards (1,200 x 4 seats, seeds from 2,503,000,000,000), the same bar of 26.5%.

**1,267/4,800 = 26.40%** against three Hard AIs (95% Wilson 25.17-27.66%, by board 25.29-27.50%). The bar needed 1,272 wins, so it missed by five.
The interval lies above an even 25%, which no earlier value network managed, so the better values probably do win a little more. It installs nothing,
and it changes neither the PC's match nor its bar.

A separate value network costs no time. All 2,818 builds of 12 fresh games, one laptop core, limit 50 ms:

| Values from | Mean | p95 | Builds changed |
| --- | ---: | ---: | ---: |
| Today's network | 13.9 ms | 41.0 ms | |
| A second copy of today's | 13.9 ms | 40.7 ms | 0% |
| The new network | 13.6 ms | 40.3 ms | 13.6% |

If the final network passes, [task 55](../tasks/55_serve_values.md) describes how to serve it.

## What would teach more: more games, nothing else tried

`tools/value_size.py`, on the PC's graphics card with the 39,837 games collected by 2026-12-25 09:08 (1,816,852 training positions). Every arm had
the same recipe and the same number of steps unless noted. Squared error on the 963 held-out games, in thousandths below today's network (95% by game):

| Arm | Against today's | Against "all" |
| --- | ---: | ---: |
| quarter of the games | +0.61 (0.01 to 1.22) | -1.82 (-2.31 to -1.32) |
| half of the games | +1.56 (1.01 to 2.12) | -0.87 (-1.21 to -0.53) |
| **all** | **+2.43** (1.94 to 2.93) | |
| three times the steps | +2.18 (1.57 to 2.79) | -0.26 (-0.60 to 0.09) |
| the same, with 4 more blocks | +2.09 (1.47 to 2.72) | -0.34 (-0.70 to 0.03) |
| the same, 1,024 units from scratch | +0.17 (-0.44 to 0.79) | -2.26 (-2.79 to -1.72) |

- **Each doubling of the games is still worth about 0.9.** The curve has not flattened, so a second collecting run is worth more than a bigger network.
- A bigger or longer trained network learns the luck in the results instead.
- Looked at afterwards, so only a hint: the average of "all" and "three times the steps" gains +0.27 (0.10 to 0.44) on "all", and of all four networks
  trained on every game +0.47 (0.24 to 0.69). That is at most half a doubling, and it costs more time per value unless one network is taught to copy the average.
- These games have now judged many networks. A network picked here must still win its own match on fresh boards.

## What HeuristicBot playouts taught about Hard AI games

Nothing measurable. On the held-out games `runs/value_gaps/value.npz` has 0.26 +- 0.38 thousandths less squared error than today's network as it is,
although it moves the values by 4.3 points (RMS). That fits its lost match. The lead of 3.2 that `report` shows against the recalibrated network is the
noise described above.

## Cost

One finish takes about 1.5 s on one laptop core, less late in the game, and a game gives about 47 positions.

## Running it

The laptop collects the held-out games (seeds from 2,500,000,000,000) and then training games from 2,501,500,000,000. The PC takes training games
from 2,501,000,000,000. Copy only the `.npz` files from one computer to the other: `clock.json` counts the hours of its own computer.

On the PC, `runs\handover-v11.cmd` waits for the value refit's match, unpacks `runs\staged-v11.tar` and calls `runs\run-v11a.cmd`. If that finds no better
network it calls `runs\run-v10a.cmd` ([rl_v10.md](rl_v10.md)) for `v7a-turns`. After a reboot start `handover-v11.cmd` again. Every step resumes.

```powershell
.venv\Scripts\python.exe tools/hard_values.py collect --check --hours 2.5
.venv\Scripts\python.exe tools/hard_values.py report
.venv\Scripts\python.exe tools/hard_values.py run --workers 28
```

# Values from twice the games (`rl_v12`)

`tools/more_values.py` ([task 56](../tasks/56_more_values.md)). `rl_v11` gave the Hard AI `v11a-turns` its value network ([hard_values.md](hard_values.md)),
and more games were the only thing that still helped. The rules were fixed in the file first.

**Missed, 2026-12-26.** 1,204 of 4,800 against three v11a-turns, 25.08% (95% 23.88-26.33%, needed 1,272 wins): no better than an equal
player. It learned from 80,594 games and had 0.81 thousandths less squared error than v11a-turns' network on held-out games (95% 0.56 to 1.05).
Less error on held-out games was not enough to win more. Nothing was installed. More games for this recipe are not worth a PC run.

## How it works

1. The PC collects Hard AI games until it has 38 hours of them, about 2026-12-26 06:00 laptop time.
2. Three networks learn from all of them, from different starts. A fourth learns the average of those three instead of the results.
3. One game in 12 is kept out of training, and those games alone choose one of the four.
4. The run goes on only if that network has less error than v11a-turns' on the 963 held-out games, with the whole 95% interval above zero.
5. One v11a-turns with the new values plays three v11a-turns, 1,200 boards x 4 seats from seed 2,540,000,000,000. The bar is 26.5%, 1,272 wins.

A network that learned nothing comes out unchanged, so its lead is exactly zero and the run stops.

The match uses the release gate's own bot. `turn_plan_match.build` and `SharedPlanner` must not be used for v11a-turns: they know only one network and
would rank moves with the value network.

## On the PC

`runs\handover-v12.cmd` waits for the collecting to end, unpacks `runs\staged-v12.tar` once and calls `runs\run-v12a.cmd`. After a reboot start
`handover-v12.cmd` again. Every step resumes, including unfinished collecting. Then:

- **Passed:** the release gate runs by itself as `runs\values-v11a` (seeds from 2,550,000,000,000, log `runs\values-v11a-gate.log`). If that passes
  too, the PC collects more games, up to 90 hours in all, until someone stops it.
- **Missed, here or in the gate:** `runs\run-v10a.cmd` tunes the settings of `v11a-turns` for 20 hours ([rl_v10.md](rl_v10.md)).

After a passed gate, time its `best.pt` on one pinned laptop core before installing. The limit is 50 ms p95, and v11a-turns takes 48.1 ms for builds.

## Checked

- The match's bot and the model that the gate would release choose the same moves in the first 150 steps of a game, and the opening never changes.
- A smoke run with 60 games on the laptop, and one with 2,500 games on the PC's graphics card. They show that it runs, not that it is stronger.
- The positions stay in memory, because twice the games no longer fit on the card. The full amount, about 13 GB, has not been tried.

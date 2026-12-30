# A value network that knows the island's shape

`tools/board_values.py`. The rules are at the top of that file, fixed before the first full fit.

Hard's value network reads the board as one flat list of 1,684 numbers, so it has to learn every corner separately. More games of the same kind stopped
winning ([more_values.md](more_values.md)), and a bigger flat network learned the luck in the results ([hard_values.md](hard_values.md)). The new network
passes messages between hexes, corners, edges and the table, with the same weights everywhere on the island. Turning the board changes nothing.

## Trial on the laptop: it learns more from the same games

Every network here started from scratch and learned from the same 154,425 positions of the laptop's first 3,400 games. Squared error on the 963 held-out
games, in thousandths below the better of two flat networks (learning rates 1e-3 and 2e-4; 95% by game):

| Network | Lead over the flat one |
| --- | ---: |
| small, 32 units, 3 rounds | **+2.19** (1.58 to 2.80) |
| medium, 64 units, 4 rounds | **+2.78** (2.14 to 3.43) |

This is 4% of the games, so all of them are still 7 to 8 thousandths behind Hard's own values. It shows only that the shape helps with few games. With all
of them the flat network may have caught up.

## The full run: PC queue job `catan-board-values`

All 80,594 games, 5 passes, both sizes. It goes on only if the network that the choosing games pick beats the best flat network from the same games (whole
95% interval) and leads Hard's own values by at least 1.6 thousandths. Exit code 3 means it did not. Results: `runs/board_values/result.json`.

If it goes on, it still needs compiled code, a speed check on the laptop (45 ms p95) and its own match against three Hard AIs.

## Result: it passed (2026-12-29), but it is too slow to play

Held-out games, in thousandths of squared error (95% by game). "+ flat" is averaged with v12's values in log-odds:

| Network | Lead over the best flat one (v12) | Lead over Hard's own values |
| --- | ---: | ---: |
| small | -0.34 (-0.82 to 0.15) | +0.47 (-0.03 to 0.97) |
| small + flat | +0.76 (0.51 to 1.00) | +1.56 (1.25 to 1.87) |
| medium | +0.41 (-0.07 to 0.89) | +1.22 (0.71 to 1.72) |
| **medium + flat**, picked by the choosing games | **+1.08** (0.84 to 1.32) | **+1.88** (1.57 to 2.20) |

**Speed.** With the settings of `runs/settings-v11a`, Hard judges up to 790 positions for an offer and 840 for a build (p95, four games). On one PC core in
PyTorch the medium network takes 0.27 ms for each and the small one 0.08 ms: about 230 and 65 ms for one decision, of 45 allowed for everything. Compiled code
would have to be more than ten times faster than PyTorch, so it was not written.

**Next:** `tools/value_lesson.py` teaches the judgement of medium + flat to a network of today's shape, which costs no time. Its rules are at the top of that
file, fixed before the first fit. PC queue job `catan-value-lesson`, results in `runs/value_lesson/result.json`. The slow network could also be tried in
Expert, which has more time.

## Teaching it to a fast network: works (2026-12-29)

`catan-value-lesson` started from v12's values and learned the answers of medium + flat instead of the results. Leads on the held-out games, in thousandths:

| Network of today's shape | Over v12 | Over Hard's own values |
| --- | ---: | ---: |
| 5 passes at 2e-4 | +0.44 (0.20 to 0.68) | +1.25 (0.96 to 1.53) |
| 5 passes at 6e-4 | +0.59 (0.33 to 0.86) | +1.40 (1.10 to 1.70) |
| **20 passes at 1e-3**, picked by the choosing games | **+0.87** (0.58 to 1.16) | **+1.67** (1.36 to 1.99) |
| its teacher, for comparison | +1.08 | +1.88 |

It keeps about 80% of the teacher's lead over v12 at no cost in time. The bar was 0.4 with the whole interval above zero. The error was still falling on the
last pass, so before any match a third start was added: 20 passes at 1e-3. The choosing games picked it among the three.

**One match decides** (`tools/lesson_match.py`, rules at its top): the stronger Hard of `runs/settings-v11a` with these values against three without them, 40,000
games on fresh boards. PC queue job `catan-lesson-match`, results in `runs/lesson_match/result.json`. Predicting better has often failed to win more games here.

**It passed.** One seat with the taught values won 10,286 of 40,000 = **25.7%** (95% 25.3 to 26.1, boards resampled) against three stronger Hards with v12's values,
where an equal player wins 25%. Small, but the whole interval is above 25%.

**The release gate passed too** (`catan-lesson-gate`, `runs/settings-lesson/result.json`, 9,600 games on boards from seed 2,879,000,000,000): 1,356 of 4,800 = 28.3%
against three of today's Hard (27.0% to 29.5%), 1,689 against 1,657 wins of the same 2,400 games against HeuristicBots, 32 more, and 1.49 times today's p95 thinking time
for offers and 1.48 for builds, of at most 1.9. So `runs/settings-lesson/best.pt` replaces `runs/settings-v11a/best.pt` as the candidate for the next Hard. That it is the
better of the two rests on the 40,000 games above: the two gates used different boards and are too small to tell them apart.

**Installed** on 2026-12-29 as `v12a-taught`, after Expert's own check and the laptop's timing (docs/settings_screen.md).

## A better teacher (2026-12-29)

`tools/board_teacher.py` (rules at its top, PC queue job `catan-board-teacher`, 3 hours on the graphics card, results in `runs/board_teacher/result.json`) trained three
more board networks and averaged each with the flat values. Leads on the checking games, in thousandths:

| Teacher, each with + flat | Over the old teacher (medium + flat) | Over the next Hard's values |
| --- | ---: | ---: |
| twin: medium's shape, 5 passes | -0.10 (-0.23 to 0.02) | +0.11 (-0.07 to 0.28) |
| **long: medium's shape, 12 passes**, picked by the choosing games | **+0.52** (0.35 to 0.69) | **+0.73** (0.51 to 0.95) |
| big: 128 wide, 6 rounds, 8 passes | +0.39 (0.23 to 0.54) | +0.60 (0.40 to 0.79) |
| all of them | +0.34 (0.25 to 0.43) | +0.55 (0.39 to 0.72) |

Hard's fast network then learned from long + flat: +0.44 (0.30 to 0.58) over the next Hard's values after 20 passes and **+0.47** (0.32 to 0.61) after 60, the one picked.
The bar was 0.4 with the whole interval above zero, so it goes on.

**One match decides**, as before: `tools/lesson_match.py --teacher`, one seat with these values against three of the next Hard, 40,000 games on fresh boards. PC queue job
`catan-teacher-match`, results in `runs/teacher_match/result.json`.

**Missed.** It won 10,112 of 40,000 games = 25.3% (95% 24.9 to 25.7), so an equal player is not ruled out. v12a-taught stays Hard. Two better teachers in a row judged
positions better, and only the first won more games: with these games to learn from, teaching the same fast network has little left to give. Next come new games between four of the
best Hards (`tools/strong_games.py`, PC queue job `catan-strong-games`).

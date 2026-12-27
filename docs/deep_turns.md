# Expert: Hard with a longer whole-turn search

**Expert is no longer stronger than Hard**, 2026-12-26. `tools/expert_gap.py` put one seat of each arm against three v11a-both, on the same 600 fresh
boards x 4 seats (seeds from 2,670,000,000,000, spent). The bar, fixed before the first game, was 26.5% with a 95% lower bound above 25%.

| Arm | Won | 95% Wilson | p95 per decision after the opening | Slowest opening pick |
| --- | ---: | ---: | ---: | ---: |
| `today`: Expert as it is | 598/2,400 = 24.9% | 23.2-26.7% | 57 ms | 1.0 s |
| `slow`: four times the rollouts, much more careful openings | 627/2,400 = 26.1% | 24.4-27.9% | 260 ms | 2.1 s |

Neither passed. `slow` won 1.2 +- 1.7 points more than `today` on the same boards, which may be chance, so it did not replace Expert and is not to be rerun.
More time was the wrong advantage. Later that day Expert got another one, a search for its own trade offers, and won 30.7% against three Hard AIs
([offers.md](offers.md)). The budget on this page is now used only when player trades are off.
The times are from three games on a laptop that was also doing other work.

**Hard was v11a-both when that was measured, and is v11a-offers since the end of 2026-12-26**, with the same whole-turn search. It compares whole turns on the `deep` budget (400, 12, 12, 48), close to `huge`. Everything below was measured
against v11a-turns on its small budget.

Hard (`v11a-turns`) must decide within 50 ms at the 95th percentile, so it compares whole turns on a small budget. `tools/deep_turns.py` asked whether
a larger budget makes it stronger. It does, so the app has a level above Hard. Hard and its limit are unchanged.

## Result, 2026-12-25

| Budget | Positions listed | Plans kept | Rollouts per round | Final rollouts | Gain over Hard's budget, offline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `large` | 400 | 10 | 8 | 32 | +17.9 +- 5.3 |
| `huge` | 400 | 16 | 16 | 64 | +23.8 +- 5.9 |

The gain is in win points per 100 decisions, on 1,239 positions from 60 games. There the values judge themselves, so it only chose the budget for the match.

**Match:** one `huge` against three v11a-turns won **698 of 2,400 games, 29.1%** (95% Wilson interval 27.3-30.9%) on 600 fresh boards x 4 seats.
The bar, fixed before the first position, was 26.5% with a lower bound above 25%. Neither level has been measured against people.

**Time:** on one pinned laptop core, 231 Expert choices over 3 games took 48 ms on average, 184 ms at the 95th percentile and 252 ms at most. Hard's 710 choices in
the same games took 14, 44 and 194 ms. The app pauses 1,100 ms between moves by default.

**A second match was less kind**, 2026-12-26: the release gate for `huge` won 1,252 of 4,800 against the same three opponents, 26.08%
([native_rollout.md](native_rollout.md)). Both together give **1,950 of 7,200, 27.1%** (26.1-28.1%). That is the better estimate: Expert is stronger than Hard,
but by less than the first match said. With the compiled library its p95 is now about 47 ms instead of 184.

**Still more time does not help enough**, 2026-12-26: `tools/vast_turns.py` gave one v11a-turns 800 positions, 24 plans, 48 rollouts per round and 192 at the end,
against three with `huge`. It won 615 of 2,400, 25.6% (23.9-27.4%), below the 26.5% bar. Expert keeps `huge`. Seeds from 2,630,000,000,000 are spent.

## In the app

- `Policy("expert")` in `catan/server/policies.py` loads the same model as Hard. It applies `EXPERT` when player trades are off, and searches its own offers when they are on.
- It follows `HARD_ORDER`, so a new Hard AI also changes Expert. The match above holds for v11a-turns only. Play it again after an install.
- Expert needs four seats. Without a usable model it plays as Medium. A model that compares no whole turns plays as Hard. Players marks both as a fallback.
- The coach and the game review still use Hard.
- In the profile a win against Expert adds 28 points and a loss subtracts 8.

| Lobby | On a phone | Bot guide |
| --- | --- | --- |
| ![Lobby with three Expert seats](img/expert_level/lobby-1440.jpg) | ![The same lobby on a phone](img/expert_level/lobby-390.jpg) | ![The bot guide with Expert](img/expert_level/bots-390.jpg) |

## Run it

```powershell
.venv\Scripts\python.exe tools/deep_turns.py offline --games 60
.venv\Scripts\python.exe tools/deep_turns.py match --budget huge --boards 600
```

Both resume from `runs/deep_turns/`. Move the old results away before measuring another model. The match took about 45 minutes with 7 workers.

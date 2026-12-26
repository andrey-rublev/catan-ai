# Robber targets and discards by rollouts

**Missed, 2026-12-25. Not installed, not to be rerun.** Hard stays v11a-turns. The search is opt-in and off by default.

Hard places the robber with a formula that uses no network, and discards the first pick of a network's move ranking. Since v11a-turns that ranking
comes from the value network, which never learned to rank moves. Both take almost no time, so `catan/rl/side_moves.py` compares the options on shared
hidden worlds, with the same method and budget as whole turns. The rules were fixed in `tools/side_moves.py` before the first position.

## Offline: looked better

3,050 decisions from 70 v11a-turns games, rescored with v11a-turns' own values. Gains are win points per 100 decisions against today's choice.

| Decision | Per seat and game | Hard's budget | `large` | First network's ranking | HeuristicBot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robber | 5.8 | +10.0 +- 3.2 | +16.2 +- 4.0 | | |
| Discard | 5.0 | +28.6 +- 8.2 | +35.3 +- 9.4 | -4.4 +- 8.0 | +3.7 +- 5.1 |

Added up over a game, Hard's budget promised about 2 more wins per 100 games. The last two columns show no sign that the value network's ranking
hurts discards.

## Match: no gain

One v11a-turns with both searches against three v11a-turns won **598 of 2,400 games, 24.9%** (95% Wilson interval 23.2-26.7%) on 600 fresh boards x
4 seats. An equal player wins 25%, and the bar was 26.5% with a lower bound above 25%.

The two searches were not measured separately, and the match does not show why the forecast failed. Offline, the values and HeuristicBot's
continuation judge their own choices, so a shared mistake counts as a gain. Do not choose robber or discard rules by them again without a match.

On one pinned laptop core over 10 games, p95 for builds was 48.4 ms with the search and 45.7 ms without.

## Run it

```powershell
.venv\Scripts\python.exe tools/side_moves.py offline --games 70
.venv\Scripts\python.exe tools/side_moves.py match --robber fast --discard fast --boards 600
```

Seeds from 2,570,000,000,000 and 2,571,000,000,000 are spent. `release_gate --sides` can still judge a candidate with this search, and
`SideSearch` in a checkpoint turns it on. No released checkpoint has it.

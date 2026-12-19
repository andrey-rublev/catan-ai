# Bot styles and mixed fields

`catan.bots.STYLES` maps names to stateless factories. Use `STYLES["road"]()` as an arena bot or `Player(style="road")` from `catan.rl.league` in an RL opponent list. All five use the acting player's public view and legal moves. The default heuristic and training mix are unchanged.

- **city** favors ore and wheat and delays development purchases when one card short of a city.
- **road** favors wood and brick, joins road ends and keeps extending while chasing longest road.
- **army** trades for and buys development cards until it holds enough knights to claim largest army.
- **port** values harbor sites more highly and trades surplus at the best available bank or harbor rate to fund purchases.
- **raider** uses knights even when ahead on army and targets the highest visible score among legal victims. It breaks ties using the heuristic's safety and production scores.

## Reproduce

From the repository root with the test and RL extras installed, run in PowerShell.

```powershell
.venv\Scripts\python.exe -m pytest -q tests/bot_styles
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
foreach ($style in 'city','road','army','port','raider','heuristic') {
    .venv\Scripts\python.exe -m catan.rl.league --field "$style,heuristic,heuristic,heuristic" --profile --workers 4 --games 1200 --seed 6200000000
}
foreach ($style in 'city','road','army','port','raider') {
    .venv\Scripts\python.exe -m catan.bots.arena --bots "$style,random,random,random" --workers 4 --games 1000 --seed 6400000000
}
.venv\Scripts\python.exe -m catan.rl.league checkpoints/v3a-plus/best.pt --field styles --workers 6 --games 2000 --seed 6300000000
```

The league also accepts fixed fields such as `--field candidate,city,road,port`. Supply a checkpoint when using `candidate`. For `--field styles`, the first entry is the candidate. For each board seed the league samples three distinct opponents uniformly from the ordered registry using a separate seeded stream. The board seed starts at `--seed` and advances once per four games. Each entry rotates through all four seats against the same lineup. Use a positive multiple of four games and reuse the same seed, game count and registry order to compare checkpoints.

The JSON `table` gives wins per occupied seat (`rate`), 95% Wilson bounds (`low`, `high`) and wins divided by all games (`share`). Draws count in denominators. Unsampled styles have no row. Intervals are nominal because rotations of the same board may correlate.

## Style benchmarks

The final league runs used the same 300 fresh boards per style after tuning on separate seeds. Each arena run against three RandomBots used 1,000 independently seeded games with 250 games per seat. No games ended in draws.

| Style | Wins vs 3 heuristics / 1,200 | Win rate | 95% Wilson | Wins vs 3 random / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| city | 292 | 24.33% | 21.99–26.84% | 1,000 |
| road | 280 | 23.33% | 21.03–25.81% | 999 |
| army | 228 | 19.00% | 16.88–21.32% | 1,000 |
| port | 232 | 19.33% | 17.20–21.66% | 999 |
| raider | 313 | 26.08% | 23.68–28.64% | 1,000 |

`--profile` records raw counts for the first entry in `first_entry_counts`. These are means per game against three heuristics, including setup roads. Awards are the percentage of games holding the award at the end. Harbor trades use a discounted rate. Leader thefts are the fraction of steals from a rival tied for or holding the highest visible opponent score immediately before the steal.

| First entry | Cities | Roads | Longest road | Dev buys | Largest army | Trades | Harbor trades | Leader thefts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| heuristic | 1.47 | 7.12 | 22.17% | 4.84 | 23.58% | 6.76 | 3.54 | 89.55% |
| city | **1.80** | 6.32 | 14.33% | 4.73 | 22.08% | 6.46 | 3.13 | 89.95% |
| road | 1.04 | **8.22** | **46.75%** | 4.50 | 19.17% | 6.19 | 3.15 | 89.78% |
| army | 0.78 | 6.43 | 14.17% | **6.68** | **42.58%** | 5.83 | 2.63 | 89.70% |
| port | 1.35 | 6.85 | 21.25% | 4.91 | 22.92% | **8.10** | **6.26** | 90.37% |
| raider | 1.47 | 7.11 | 21.50% | 4.87 | 23.83% | 6.79 | 3.54 | **95.48%** |

## Hard against the mixed field

Hard won **882/2,000 (44.10%, 95% Wilson 41.94–46.29%)** on 500 boards with zero draws. The run used `checkpoints/v3a-plus/best.pt` with its saved opening forecasts and five-sample rollout planner. The checkpoint SHA-256 was `f93faa0835fd7d9011467517f38c0313a34ef943b826704cdb31bbca591695f3`.

Each row covers games containing that style. The last two columns use `candidate_against`. Each game contributes to three rows, so these rates describe overlapping four-player fields and cannot isolate the effect of one opponent.

| Style | Games | Style wins (rate) | 95% Wilson | Hard wins (rate) | 95% Wilson |
| --- | ---: | ---: | ---: | ---: | ---: |
| city | 1,192 | 219 (18.37%) | 16.28–20.67% | 521 (43.71%) | 40.92–46.54% |
| road | 1,260 | 253 (20.08%) | 17.96–22.38% | 554 (43.97%) | 41.25–46.72% |
| army | 1,144 | 173 (15.12%) | 13.16–17.31% | 519 (45.37%) | 42.50–48.26% |
| port | 1,196 | 223 (18.65%) | 16.54–20.95% | 516 (43.14%) | 40.36–45.97% |
| raider | 1,208 | 250 (20.70%) | 18.51–23.07% | 536 (44.37%) | 41.59–47.19% |

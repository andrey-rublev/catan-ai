# Task 63 • Learn who wins from the completed draft

## Goal and evidence

Improve v11a-both's two settlement choices. Learn a four-seat win distribution **at the end of setup, before anyone rolls**. The existing evaluator learned on positions reached after playing out a round from ordinary turns. Opening search uses it after roughly three rounds of simulated play. It never learned to judge the drafted board directly.

Hard finishes supplied the labels for the [successful value run](../docs/hard_values.md) (653/2,400). [Doubling that data](../docs/more_values.md) reduced prediction error but won only 25.08%. [Judged openings](../docs/opening_values.md) changed about half the drafts and reached 1,257/4,800 against v11a-turns. Combined with deep search they reached 1,323/4,800. There is leverage here, though the incremental effect could easily be small. The [side moves](../docs/side_moves.md) and [finish](../docs/next59.md) results argue for screening by actual wins. No evaluator scores select this candidate.

## Design fixed before implementation

* On each fresh board, four unmodified v11a-both bots play one full game with room trades. Record only the public setup features and the winner. Fit one regularized conditional logistic model across the four seats per board. Use shared coefficients on production by resource, complementary inputs, scarcity, number coverage, ports, expansion routes and seat order. Standardize within-board contrasts across training games. Use a fixed L2 penalty of 100 on standardized coefficients (summed negative log likelihood plus 50 times squared norm). Omit draws from fitting.
* Preserve Hard's shortlist and careful forecast, including its rival replies on early picks. Take the best four remaining sites by that score. Finish each draft twice with the forecast's cheap draft planner for our seat, once with that planner and once with the heuristic for rivals. Blend the mean learned chance of winning on these boards equally with the existing forecast score including its prior. Pick the largest, ties to the earlier Hard rank. No real hidden cards or future dice. Keep road choices, negotiation, both networks and deep turn search intact.
* Only one recipe. Fit first on 12,000 games, then, if the screen passes, refit once on 48,000 including the first 12,000. No search for the best epoch, blend or variant.

## Seeds, budget and decision

Use consecutive board seeds within each field. All match games use player trades, one candidate against three v11a-both, every seat once per board. Count draws as no win. Keep every board together for uncertainty estimates.

| Stage | First seed | Boards | Rule |
| --- | ---: | ---: | --- |
| Self-play | 2,701,000,000,000 | 12,000 then 48,000 total | Actual winners only |
| Early match | 2,702,000,000,000 | 600 | Stop below 612 wins in 2,400 games (25.5%) |
| Deciding match | 2,700,000,000,000 | 2,400 | Send to the separate release gate only at 2,496/9,600 (26%) or better, with both 95% lower bounds above 25% |
| Smoke | 2,703,000,000,000 | Tiny disjoint slices | Exercise both fits and matches, always fail promotion |
| Tests | 2,704,000,000,000 | Reserved | No production boards |

Report two-sided Wilson and mean ± 1.96 sample standard errors of board win fractions. A smaller effect than the earlier 26.5% bar is worth checking on this larger sample. The pilot is a resource decision only. Never pool its results with the final. A miss closes the run. No automatic release or installation.

Budget 28 CPU workers, one math thread each, no GPU required. At an estimated 1–4 games/s in aggregate, 14,400 games take 1–4 hours and 60,000 take 4.2–16.7 hours. This extrapolates from prior native match estimates and is unmeasured. Stop incomplete without promotion at 5 h 50 min for the pilot or 23 h 45 min overall, including downtime on resume. Reserve 1 GiB of disk.

## Files

* `catan/rl/next63*.py` for the feature model and opt-in opening search.
* `tools/next63*.py` for one-command collection, fits, matches, atomic journals, input locks and summary.
* `tests/next63/` and `docs/next63.md` for checks and handover. Use the existing compiled library. Leave all installed models and serving code alone.

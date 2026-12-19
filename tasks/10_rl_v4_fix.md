# Task: rl_v4_fix

Read `AGENTS.md`, `docs/rl_v3.md` and `docs/rl_v4.md` first. You own `catan/rl/`, `configs/`, `scripts/train_v4.ps1`,
`tests/rl_v4/` and `docs/rl_v4.md` (rewrite it). Same rules as rl_v4: don't touch engine, bots, web, server or bridge.
All existing tests keep passing, and the v1/v2/v3a checkpoints still load and behave the same.

## What happened on the training PC (run `v4a`, 4.2 h, 28 workers + RTX 3060)
- **53 generations, none accepted.** Every challenger, playing against 3×v3a, won only **154–189 of 800 games
  (19.3–23.6%)** in its gate. There was no upward trend. The champion therefore stayed v3a (gen 0) throughout.
- `policy_ce` levelled off at about 1.38 from generation 3, and `value_mse` at about 0.168. Each generation produced about 680k examples at about
  220 s of self-play (~74k games/h). The replay window was about 2.05M examples, trained for 1 epoch.
- Evidence copied to this machine (gitignored): `runs/v4a-pc/generations.csv`, `runs/v4a-pc/train.log`,
  `runs/v4a-pc/gen-1.pt`, `runs/v4a-pc/gen-53.pt`, `runs/v4a-pc/play-53/000000.npz` and `000016.npz` (replay shards).
- Your own earlier CPU check: on v3a weights, the v4 tree search scored **39–40%** vs 3×HeuristicBot. The v3 `SearchBot`
  scored **43%**. Against 3×v3a+search it scored **25.6%**, about break-even.

## Job 1: diagnose (measure, don't guess)
Find out with small CPU experiments, using the evidence above, why the challengers lose. At minimum, answer:
1. In the gate, which planner and settings does each side use? Is the comparison fair (same planner family and budgets)?
2. Is the *raw network* of gen-1/gen-53 weaker than raw v3a (no search on either side, same seeds)? Or is it only the planner?
3. Are the self-play targets worse than v3a's own policy? For example, does training v3a on the replay shards lower its
   play against HeuristicBot, and how far do the weights or the KL move per generation?
4. Do the value targets or perspective have bugs (seat, sign, terminal handling, draws), or do the leaf values come from the wrong perspective?
Write the findings, with numbers, at the top of `docs/rl_v4.md`.

## Job 2: fix it so a generation can actually beat v3a
Use the diagnosis. Likely directions (pick what the measurements support):
- **Better teacher.** Generate targets with a planner that measurably beats v3a's serving `SearchBot` on the same weights. For example:
  - the v3 `SearchBot` with a bigger budget,
  - v3 rollouts combined with value-net scoring,
  - or the tree search after fixing it.

  Prove the teacher is stronger before using it: ≥ 300 games, teacher vs 3×v3a+SearchBot, with the same network.
- **Conservative updates.** Start every generation from the champion with a KL penalty to the champion policy, a lower LR
  and early stopping on a held-out validation slice of fresh games. Train only on the newest data where that helps.
- **Gate fairness.** The challenger and the champion each use their own *serving* planner. Report raw versus raw as an extra column.
- **Cheaper failure detection.** Before the full gate, run a quick 160-game pre-gate. If the challenger is clearly worse, skip the
  full gate, keep the data, and continue.
- **Search budget for serving.** The current planners take about 4 ms per move, far below the limits (mean ≤ 150 ms, p95 ≤ 400 ms,
  max ≤ 2 s on one core). Find the strongest serving search setting within those limits for v3a's weights and for any new
  champion. Measure its win rate vs 3×HeuristicBot and vs 3×v3a+SearchBot (default settings) on ≥ 1000 fresh games. If a bigger
  budget on v3a alone already wins clearly (lower 95% bound > 25% vs 3×v3a default), add a publish path for that as
  `checkpoints/v3a-plus/best.pt` (the same weights with embedded search settings). It must be produced by a script, not by hand.

## Acceptance before handing back
- A local mini-run (CPU, 6 workers, small budget, about 30–60 min total) shows the fixed loop working: either a generation that
  passes a reduced gate against v3a, or clear numbers explaining why not and which knob to turn on the GPU run.
- `configs/v4.yaml` is updated for the PC with your best settings. It uses a new run name (do not reuse `v4a`). The total budget stays about 20–24 h.
  Gate and pre-gate seeds stay held out.
- Tests in `tests/rl_v4/` cover the new pieces (KL anchor, pre-gate, teacher choice, serving-budget publish path).
  The full suite passes.
- `docs/rl_v4.md` covers the diagnosis, what you changed, the mini-run numbers, the serving-budget table, and launch and monitoring steps.

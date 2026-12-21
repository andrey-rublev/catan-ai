# Task 25 — Short finishes in simulated turns

## Goal

Improve late move rankings against v3a-combined without changing its weights.
Task 21 found that the heuristic missed eight of 24 verified one- or
two-action wins. Measure whether correcting such misses changes game results.

## Design

Add an opt-in rollout transition budget, default zero. At seven or more
points including own hidden points, try deterministic one- then two-action
finishes before the heuristic. Use the acting simulated seat's observation
and legal moves only, a separate reconstruction RNG, and the existing
endgame move filter. Require an engine win. Replan after each action.
Keep the champion's root tactics, opening and adaptive sampling. Share the
observation with the fallback and skip impossible routes before simulation.
Screen caps of 12 and 36 transitions per simulated decision to compare cost.

Before freezing, the initial filter spent both budgets before finding
the two-road win on turn 62 of board 8,922,000,004. Stop that partial
screen, prioritize bridges and repeat both caps on the same reused
boards. The rollout budgets are new endgame modes so historical settings
serialize unchanged. No edits to earlier audit modules are needed.

## Ownership

Own this brief, catan/rl/{search,endgame,rollout_finish}.py, compatibility
for prior audit dictionaries in catan/rl/{balanced_opening,combined_search}.py,
tests/{rollout_finish,next24}/, docs/rollout_finish* and docs/next24.md,
new runs/rollout-finish-* output and only a new checkpoints/v3a-rollout-finish/
on success. Leave the engine, serving adapter, UI, v5/v6 and existing runs
and checkpoints untouched. The orchestrator handles Git commits.

## Selection and gate

Play each cap against three v3a-combined seats on boards 8,921,000,000
through 8,921,000,079 with all four rotations. Measure pinned serving
latency on reused screen seeds. Prefer the most wins among rows below
50 ms p95, then the smaller cap. If both miss latency, take the faster
one. Write settings, source digest and screen results to frozen.json
before starting a single confirmation. Use single-thread CPU workers
without player trades. Draws count as non-wins.

Play 600 fresh boards from 9,100,000,000 in all four seats per field,
against three champions and separately three HeuristicBots. After the
workers exit time non-forced NeuralBot decisions in 20 games on one
pinned CPU from 9,100,002,400. Install by script into a new directory
only with a 95% Wilson lower bound above 25% against champions, at least
46% wins against heuristics and p95 strictly below 50 ms. Verify settings,
source digest and tensor identity.

## Acceptance

Test short wins, work bounds, private information, fallback, opt-in
compatibility, selection and gate checks. Run the entire pytest suite
including tests/rl_v6. Preserve the opt-in implementation on a miss.
Record measured results, decision, reproduction and next idea.

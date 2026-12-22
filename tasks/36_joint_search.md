# Task 36 — Joint serving search on the laptop

Find a faster-than-budget combination that improves on v3a-combined with
the same model. Use public observations, CPU inference, no player trades.
Leave the serving default, v6 teacher and all old settings untouched.

## Planner inventory and search space

| Control | Installed value | Experiment |
| --- | --- | --- |
| Search RNG | 7301 + 100 × turn + 4 × setup index + seat, board-mixed in balanced setup | fixed |
| Tree worlds, simulations, exploration, clock | 0, 6 unused, no active UCT constant or deadline | fixed |
| Root shortlist | top 3 policy moves plus heuristic if missing | 2–4 |
| Softmax temperature, additive prior, heuristic bonus | 1, .08, .5 × prior | .75–1.25, .045–.115, same multiplier |
| Adaptive count | samples 5, ceil(samples/2) to 2 × samples shared worlds | 3–6, smaller for rollout finishes |
| Close score tolerance | .045 inclusive | .025–.065 |
| Depth | 1 round (4 turns to own main phase) | fixed for latency |
| Leaf value, VP margin, direct root value | 1 × mean rollout win estimate (terminal 0/1 or leaf network), 0, 0 | no margin head in these weights |
| Setup | 7 draft + 3 production sites, 2 tables × 12 paths to turn 13 + seat, .008 draft score | .004–.012 |
| Rival blend | off, when enabled setup indices 0–2, top 3, 50% revised, inner 4 sites × 3 paths per table | off or on, also try 2 finalists, 2 sites × 1 path |
| Tactics | own 7 VP, depth 4, 256 transitions, immediate fallback at 8, rival defense at 8 visible VP (road threat needs 2 resources) | defense 7–9 |
| Tile redirect, simulated finish | off, 0 extra steps | tile on/off, include 12 steps at depth 2 from 7 VP |

Draft, forecast, balanced opening, endgame and adaptive are on. Routes,
economy and connect are off. Keep fixed scoring coefficients in draft.py,
forecast._widen and tree._robber, and the heuristic rollout policy.

## Protocol decided before implementation

Use 12 midpoint Latin-hypercube rows (independent seeded permutations,
seed 35) with successive halving. Include two additional protected pairs
of controls, tile + rival_blend and that combination + rollout_12, each
with original and reduced reply budgets. Use samples 2 for the reduced
triple. Time every row first on the same 20 games from 8,921,000,320
with one pinned worker. Reject serving p95 >=50 ms or first-pick p95
>=600 ms before spending league CPU. If neither reduced control fits,
use tile plus the light opening prior as an additional timed fallback.

Use successive prefixes of 24, 48, 96 and 160 boards from 8,921,000,000
against three champions with all four rotations and a shared all-champion
baseline. Reuse results and add only new boards. Halve eligible Latin
rows (round up) by cumulative wins after each stage. Keep eligible
controls through the final stage. Ties prefer controls then declaration
order. Pick the best finalist if it improves by at least two percentage
points over baseline, otherwise the best eligible control. Record if
there is no such improvement. A noisy screen cannot prove optimality.
Budget about six CPU hours for search (roughly 4,000 games at 4–5 CPU
seconds each plus timing), six single-thread workers, then confirmation.

Write settings, trace and source hashes to disk before one confirmation.
Use 600 fresh boards from 9,600,000,000 with four rotations per board
against each of three champions and three heuristics. Draws are non-wins.
After workers exit time 20 games from 9,600,002,400 as on screen.
Publish via script to a new checkpoints/v3a-joint/best.pt only with
two-sided 95% Wilson lower endpoint >25% vs champions, >=46% wins vs
heuristics, serving p95 <50 ms and first-pick p95 <600 ms. Verify model
and settings on reload. Otherwise retain opt-in code and report failure.

## Ownership and acceptance

Own this brief, catan/rl/{joint*,search,adaptive,forecast,endgame,model}.py,
new runs/joint-* output, the conditional new checkpoint, tests/joint_search/,
tests/next35/, docs/joint_search* and docs/next35.md. Test legacy parity,
paired play, selection, freezing and gate safeguards. Run the full venv
pytest suite. Report the settings, trace, confirmation and next idea.
Leave commits and pushes to the orchestrator per AGENTS.md.

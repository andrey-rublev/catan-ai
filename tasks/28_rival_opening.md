# Task 28 — Rival replies in the opening forecast

## Goal

Measure how often v3a-combined counts on a return site that other
champions take or block. Improve its first settlement without changing
the weights, existing settings, setup roads, return policy or later play.

## Design

1. Replay champion setup on 40 reused boards from 8,922,000,000.
   At each actual first pick, finish setup separately with the two old
   rival models. Track the draft planner's chosen return site in each.
   Compare to legality at the real return, counting direct occupation and
   neighbor blocks separately. Exclude seat three from the main denominator
   since nobody can intervene. Use it as a negative control.
2. On seats zero through two, retain the three best moves from the
   champion's full balanced forecast. Re-evaluate them against a bounded
   version of the champion's own settlement policy through our return.
   Use the top four draft candidates and three shared paths per rival
   table inside each reply, without recursive reply search. Use only the
   simulated actor's observation. Retain both sets of 12 shared paths at
   the root. Compare equal blending with the old forecast and full
   replacement on the finalists. Record choice changes and setup cost.
3. Screen both modes against three v3a-combined on the same 80 boards
   from 8,921,000,000 with all four rotations. Time 20 games per preset
   from 8,921,000,320 on one pinned CPU. Prefer most wins under 50 ms
   overall p95, breaking ties in favor of blending. If neither clears
   latency take the faster one. Save the settings, source digest and
   screen results before playing any fresh boards.

## Ownership

Edit catan/rl/search.py and forecast.py, add rival_opening.py and
rival_audit.py under catan/rl, tests/rival_opening/, tests/next27/,
docs/rival_opening.md, its JSON records and docs/next27.md. Create
new run directories only. Reserve checkpoints/v3a-rival-opening for
scripted publication. Respect all task 27 exclusions.

## Gate and acceptance

Confirm the frozen policy once, CPU only, no player trades. Use 600
fresh boards starting at 9,200,000,000 and four candidate rotations per
board against each of three champions and three heuristics. Count draws
as non-wins. Time 20 games from 9,200,002,400 after workers exit using
the existing pinned serving timer. Require a two-sided 95% Wilson lower
bound above 25% versus champions, at least 46% versus heuristics and
overall p95 strictly below 50 ms. Only publish after all three pass,
checking the original digest, unused destination, settings and weights.

Keep both modes opt-in regardless of outcome. Test determinism, isolation,
legacy parity including v6, selection and gate boundaries. Run the full
pytest suite. Document the decision, measurements, limitations, commands
and next experiment. Leave Git operations to the orchestrator.

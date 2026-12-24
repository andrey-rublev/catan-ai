# Task: value_probe (Claude until Codex resets, then Astra)

Read `docs/turn_teacher.md`, `docs/turn_plans.md`, `docs/rl_v9.md` and `docs/v7_trader_gate.md` first.

## Why
Search is close to the best it can do with the current value network: four times the samples, a larger plan budget and a better
policy all add almost nothing. Any further gain probably has to come from the evaluator. This is a hypothesis; test it offline first.

## Probe
- Take about 1,000 leaves where the Hard AI's search really asks for a value (after a whole turn and one round), from fresh Hard AI games.
- Estimate each leaf's true win chance with many playouts by the strongest affordable bot, on worlds sampled from the acting seat's view.
  Compare HeuristicBot playouts with Hard AI playouts on a subset first: a value for games between HeuristicBots may be the wrong target.
- Measure the network's error beyond playout noise, by stage, own points, longest road or army races, and cards held.
- What matters is ranking turns: on the plans kept in the last rounds, how often would the better estimate choose another plan, and what is that worth in
  held-out playouts to the end? If this is under about 20 win points per 100 turns, stop and write it down.

## If there is room
Refit the value on averaged playout targets (a separate value network is allowed; time it, p95 has under 2 ms to spare), judge it on fresh games
the same way, and only then write the PC brief for `rl_v11`. Check v9a's result first: it already trains values on games with trades.

## Rules
- Fix the pass rule before the first judged position. Public information only. Use fresh seeds from 2,470,000,000,000.
- Do not deploy to the PC while v9a or its release gate is running. Old checkpoints must behave exactly as before.
- Write `docs/value_probe.md` whatever the result.

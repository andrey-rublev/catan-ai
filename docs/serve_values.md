# A Hard AI with a separate value network

[Task 55](../tasks/55_serve_values.md). Built on 2026-12-25, after the final `rl_v11` network won its match ([hard_values.md](hard_values.md)). It is
installed only if its release gate passes.

## What is stored

- `best.pt` may hold `values`, a second state dict with exactly the arrays of `model`. It needs a trader with a planner.
- `hard.npz` holds the same arrays under `values/`, and its manifest is version 2. Models without a second network keep version 1, byte for byte.
- Missing, extra, misshapen or non-finite arrays are refused, and so is a manifest whose version does not match the arrays.

## Who does what

| Decision | Network |
| --- | --- |
| Everything in the opening | first (today's) |
| Ranking of main-phase moves | first |
| Every value after the opening, including exchanges with players | second |
| Ranking of the few other choices, such as discards | second |

**The opening stays with the first network on purpose.** In the match the opening was played by v7a-turns and "not under test", and the second network
learned only from positions after it. Task 55 did not mention this: wired as it says, an untested network would have chosen the opening settlements.

The coach, the win-chance graph and the game review use the second network after the opening. The saved puzzles are unchanged.

`cpu_weights()` refuses a model with two networks, so code that knows only one cannot silently serve another AI than the one measured. Use
`networks()`. League players refuse such files too.

## Checked

- Torch, portable and the gate's own worker choose the same move as the match's bot (`value_refit.trader`) on all 1,607 decisions of five whole games.
  The second network changes 250 of them.
- `v7a-turns` exports to the same files as before.
- `hard.npz` grows from 8.5 to 17.0 MB.

## Release gate

`--values` puts the network on the candidate, and its SHA-256 goes into the rule. Fresh seeds from 2,530,000,000,000:

```powershell
$sha = "a2d7f88906948c2400b28895d84bf6f4f73ca751e157ad1e292107e820454f35"
.venv\Scripts\python.exe -m catan.rl.release_gate --name values-v7a --candidate checkpoints/v7a-turns/best.pt --candidate-sha $sha --champion checkpoints/v7a-turns/best.pt --champion-sha $sha --values runs/hard_values/value-final.npz --seed 2530000000000 --workers 28
```

The network's SHA-256 is `a6b1f4756eb9d2d1a477117b2642b52e05b756aeb4db77853a4da198f512eb97`. The games run on the PC, whose cores are faster than the
laptop's, so both p95 times must also be below 50 ms on one pinned laptop core before anything is installed.

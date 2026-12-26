# Openings judged by the new values

`tools/opening_values.py`, 2026-12-26. An opening forecast plays the draft and about three rounds, then asks a network for a value. v11a-turns still
asks its first network there. This lets the second one, which predicts Hard AI games better, judge those ends. The draft inside a forecast keeps the
first network. The rule was fixed in the file before the first game.

## Screen: passed

One seat opens the new way against three v11a-turns, which also play on in its place. 500 fresh boards x 4 seats, seeds from 2,580,000,000,000 (spent).
The better arm goes to the release gate if it gains at least 1.5 wins per 100 games and its whole interval is above zero.

| Opening | Changed | Losses turned into wins | Wins turned into losses | Extra wins per 100 games (95% by board) |
| --- | ---: | ---: | ---: | ---: |
| `values`: today's opening, judged by the second network | 796/2000 | 160 | 120 | +2.00 +- 1.53 |
| **`deep`: the same with the settings of `openings.json`** | 1003/2000 | 204 | 160 | **+2.20 +- 1.70** |

- The two arms cannot be told apart. `deep` goes on only because the rule takes the larger gain.
- `deep` was the better of two, so expect less than +2.2. With the first network it gained +2.33 in its screen and then missed its gate
  ([openings.md](openings.md)).
- `deep` is slow: the slowest pick of a game took 3.9 s at p95 with seven games running at once (`values`: 0.4 s).

## Release gate: missed

`runs/openings-v11a`, 2026-12-26, seeds from 2,590,000,000,000 (spent): **1,257 of 4,800 games = 26.19%** against three v11a-turns (95% Wilson 24.96-27.45%).
The rule needs 1,259 wins, so it missed by two. Not installed, and not to be run again.

The gate was stopped after that. All three checks must pass, so the rest could not change the answer. Up to then, on 274 of the 600 paired boards against heuristics,
it had won 663 games and v11a-turns 645 of 1,096. The time per decision was not measured.

This is the second opening change that looked like +2 wins per 100 games in a screen and like +1 in its gate ([openings.md](openings.md)). An effect that
small needs about 20,000 games to show, so it is only worth trying again together with something else.

The command was:

```powershell
$sha = "1c7844e0278aeca0f615ab6e7b8a3db5d993c407fbbd29862f088665e89da9e2"
.venv\Scripts\python.exe -m catan.rl.release_gate --name openings-v11a --candidate checkpoints/v11a-turns/best.pt --candidate-sha $sha --champion checkpoints/v11a-turns/best.pt --champion-sha $sha --opening docs/openings.json --judged --seed 2590000000000 --workers 7
```

`JudgedOpeningSearch` in a checkpoint turns it on. It is off by default, and older checkpoints load as before.

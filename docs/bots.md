# Baseline opponents and arena

From the repo root in PowerShell, with the engine and test dependencies installed, run

```powershell
.venv\Scripts\python.exe -m pytest -q tests/bots
.venv\Scripts\python.exe -m catan.bots.arena --bots heuristic,random,random,random --games 2000 --workers 8 --seed 0
```

```python
from catan.bots import Bot, HeuristicBot, HeuristicWeights, RandomBot
from catan.bots.arena import play_match

if __name__ == "__main__":
    policy = HeuristicBot(HeuristicWeights(scarcity=2.5))
    match = play_match([policy, RandomBot(), RandomBot(), RandomBot()], 200, seed=0)
    print(match.bots[0].win_rate, match.bots[0].ci95)
```

## Policy contract

Implement `name: str` and `act(game, legal_actions) -> int`. Return one ID from the acting seat's list. Policies receive a live game and must leave it unchanged. Use only `game.state.public_view(game.current_player)` and legal IDs for decisions. The arena reads full scores after the game ends.

- `RandomBot(seed)` samples uniformly with a private RNG. The arena combines the optional bot seed with a separate stream for each game and entry.
- `HeuristicBot()` is deterministic. Its `choose(view, legal_actions)` also accepts a precomputed public snapshot. It scores sites by weighted pips, diversity, scarce production and useful ports. Roads look up to two edges ahead. It prioritizes cities, settlements, development cards and then roads, reserving materials for connected sites. Trades use surplus to complete a purchase. Discards protect the nearest build. Knights unblock production or pursue largest army. Robber targets favor safe tiles, productive buildings and visible leaders. Monopoly uses aggregate public bank counts. Tune `HeuristicWeights` in engine resource order.

## Reading results

`play_match(bots, n_games, seed=0, workers=1)` takes two to four instances. Rows stay in input order even for repeated names. Entry j occupies seat (j + game index) modulo the number of seats. Each row includes games and wins per seat, overall wins, win fraction, a 95% Wilson interval and mean final VP including hidden points. The match includes total wins by seat, draws and mean turns. Draws count in all denominators.

For reproducible evaluation use stateless policies or provide `for_game(seed)` returning a fresh policy. Seeds depend on the game index and entry, independent of scheduling. Multiple workers require pickleable policies and a guarded main entry point. Use one worker for in-process inference.

## Measured results

With the default weights and seed 0, the heuristic won **200/200** regression games (95% interval 98.12%–100%, mean 69.34 turns). The larger eight-worker run below includes those games. It averaged **69.47 turns** with zero draws. Each entry played 500 games in each seat.

| Entry | Wins / 2,000 | Win rate | 95% interval | Mean VP |
| --- | ---: | ---: | ---: | ---: |
| 0 heuristic | 2,000 | 100% | 99.81%–100% | 10.13 |
| 1 random | 0 | 0% | 0%–0.19% | 2.46 |
| 2 random | 0 | 0% | 0%–0.19% | 2.48 |
| 3 random | 0 | 0% | 0%–0.19% | 2.49 |

As a cross-check, four copies of the heuristic played 400 games with seed 17 and four workers. Each entry played 100 games per seat. Entries 0–3 won 23.50%, 23.25%, 25.75% and 27.50% respectively. Seats 0–3 recorded 97, 107, 82 and 114 wins. No games ended in a draw.

## Engine issues

No engine bugs observed.

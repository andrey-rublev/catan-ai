# Trading with other players

Build the client and run the server from the repository root.

```powershell
npm.cmd --prefix web run build
.venv\Scripts\python.exe -m catan.server
```

Open http://localhost:8000 and start a game. After rolling and resolving any robber move, choose **Trade → Players**. Select what you give and get, then send the offer. **Bank** still uses the existing harbor rates. Tab moves between controls, arrows change a selection and Enter activates a button. Incoming offers show the exchange from your perspective. The game log records the terms, replies and outcome.

## Rules and public information

Each side supplies one or two matching resource cards. The two resource types must differ. A player can make three proposals per turn, including rejected or withdrawn proposals. They can build or trade with the bank between proposals.

An offer suspends other moves in `Phase.MAIN`. The owner must hold the offered cards. Each other player responds once clockwise, including a forced decline if they cannot pay. An offer is legal even if nobody can pay, so the proposer's menu cannot reveal opponents' hands. If everyone declines, normal play resumes immediately. Otherwise the owner picks one accepter or cancels. Only confirmation moves cards, directly between the two hands. The bank and random stream are unchanged.

`turn_player` remains the proposer. With a nonempty `pending_offer`, `current_player` is the responder or, once it equals the owner, the player choosing a partner. Public views include this turn's `offers` (IDs), `accepted` seats for the pending proposal and the latest completed `last_trade` (turn, proposer, partner, offer ID). These are immutable public facts. Hand totals update on exchange. No extra hand contents are exposed.

WebSocket frames carry `offer` (a move or null), `accepted`, `offers_left` and a one-move `trade_result`. Submit a listed action with the current revision. Only the acting seat gets actions. Saves replay every reply. New web rooms enable trades unless the create request sets `player_trades` to false. Saves predating the option keep the old rules.

## Policy and action compatibility

`Game.new(player_trades=True)` and `play_match(..., player_trades=True)` opt in. Both default to the original rules for existing simulations. `ACTION_SPACE_SIZE` stays 330. Opted-in game masks use `TRADE_ACTION_SPACE_SIZE` (418). Use `encode(Action(...))` and `decode(i)` for both vocabularies.

| IDs | Meaning |
| --- | --- |
| 0–329 | Unchanged, including maritime trades at 210–229 |
| 330 | Reserved invalid legacy boundary |
| 331–410 | OFFER(a, b), ordered by give then receive, skipping identical resource types |
| 411–413 | DECLINE, ACCEPT, CANCEL respectively |
| 414–417 | CONFIRM(a) with absolute seat a from 0 to 3 |

Bundle codes 0–4 mean one wood, brick, sheep, wheat or ore respectively. Add five for two cards. For example, `Action(ActionType.OFFER, 5, 4)` offers two wood for one ore. `bundle(code)` returns resource and quantity.

HeuristicBot and its five styles try at most one even exchange per turn using surplus to cover a missing build cost. They check aggregate supply using the public bank. They accept only if the exchange improves their weighted proximity to builds and costs no more cards than they receive. They avoid partners at eight visible points or more and anyone tied for first when the table has unequal scores. They prefer the eligible accepter with the fewest points. Use `trades=False` for no proposals and automatic declines, or `HeuristicBot(propose=False)` to answer only.

In web games, Medium and Hard answer from turn one and wait through three opening rounds before initiating offers to reduce interruptions. Easy replies randomly and never initiates. The configured pause before bot replies and confirmations is capped at 150 ms in human games. Spectators retain their playback speed.

## Measured effect

Each row used the same 1,000 games with seed 718 and four workers. Entry zero rotated through every seat 250 times. No games drew. Intervals are 95% Wilson intervals for that entry's win rate.

| Entry zero vs. three heuristic opponents | Wins | Win rate | Interval | Mean turns |
| --- | ---: | ---: | ---: | ---: |
| Trading disabled for everyone | 261 | 26.1% | 23.47–28.91% | 82.28 |
| Trading enabled vs. three disabled | 261 | 26.1% | 23.47–28.91% | 82.28 |
| Trading enabled vs. three who only respond | 313 | 31.3% | 28.50–34.24% | 81.25 |

The requested matchup had zero completed trades because every opponent declined. That produced the same aggregate result as the control. Allowing opponents to accept yielded a 5.2 percentage point increase for the sole proposer in this sample. This does not estimate a gain in a field where everyone initiates trades.

```powershell
.venv\Scripts\python.exe -m catan.bots.arena --games 1000 --workers 4 --seed 718 --bots heuristic,heuristic,heuristic,heuristic
.venv\Scripts\python.exe -m catan.bots.arena --games 1000 --workers 4 --seed 718 --player-trades --bots heuristic,disabled,disabled,disabled
.venv\Scripts\python.exe -m catan.bots.arena --games 1000 --workers 4 --seed 718 --player-trades --bots heuristic,responder,responder,responder
```

For timing, a rotating server policy faced three HeuristicBots in 20 four-player games per policy, seeds 81000–81019, with single-thread BLAS and OpenMP. Timing covered `Policy.choose` including forced replies, excluding load, playback pauses and networking. Medium took 0.33 ms at p95 and 1.34 ms maximum over 653 pending-offer decisions. Hard with v3a-plus took 0.34 ms at p95 and 2.63 ms maximum over 693. Hard proposed 158 offers and confirmed 24. These local timings depend on hardware and load.

## Verification and RL work remaining

Run `.venv\Scripts\python.exe -m pytest -q tests/trading` after building the UI. The tests cover 2,000 random games with two to four seats, legality, conservation, public information, bot choices, checkpoint inference, saved games, WebSockets and keyboard/touch browser play. The browser test uses Chromium and writes screenshots in pytest's temporary directory. Checkpoint tests use local full-v1, v2a, v3a and v3a-plus files when present and generate small compatible fixtures on clean checkouts.

The existing encoder remains unchanged at 1,684 inputs and 330 policy outputs. `NeuralBot` strips offer IDs before inference or search and declines by default. Web rooms opt in with `NeuralBot(..., trades=True)`, which uses the heuristic for replies, confirmations and possible offers when the model would end its turn. Pending negotiations bypass the network entirely.

Learning to negotiate still requires a versioned observation and policy head, relative partner IDs, negotiation examples in training, and search that tracks public evidence about holdings and predicts responses. The current planner simulates ordinary play only. Existing checkpoints have no learned trade parameters.

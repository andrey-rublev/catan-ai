# Against other people's bots

Our AIs against three open-source Catan bots we could run, each in its own engine, 26 December 2026.
One of ours plays three copies of the bot, so an equal player would win 25%. Player trades are off unless the row says otherwise.

| Ours | Three of | Wins | Rate | 95% range |
| --- | --- | --- | --- | --- |
| Expert | JSettlers SMART | 255/400 | 63.8% | 58.9-68.3% |
| Expert | JSettlers SMART, player trades on | 292/400 | 73.0% | 68.4-77.1% |
| Medium | JSettlers SMART | 95/200 | 47.5% | 40.7-54.4% |
| Expert | Catanatron AlphaBeta, depth 2 | 284/400 | 71.0% | 66.4-75.2% |
| Hard | Catanatron AlphaBeta, depth 2 | 270/400 | 67.5% | 62.8-71.9% |
| Expert | Catanatron ValueFunction | 316/400 | 79.0% | 74.7-82.7% |
| Medium | Catanatron ValueFunction | 254/400 | 63.5% | 58.7-68.1% |
| Medium | Catanatron AlphaBeta, depth 2 | 27/40 | 67.5% | 52.0-79.9% |
| Expert | Charlesworth's network | 365/400 | 91.3% | 88.1-93.6% |
| Medium | Charlesworth's network | 167/200 | 83.5% | 77.7-88.0% |

Hard and Expert here are `v11a-both`; the code now uses `v11a-offers`. Two against two: docs/two_vs_two.md. Catanatron rows with 400 games use 100 boards, with ours in each seat once; Expert, Hard and the bots met on
the same boards. The ranges treat games as independent. The gap between Expert and Hard there is too small to call.

**What this does not show:** strength against people. None of these bots is a strong human, and there may be better ones we have not found.

**Trading.** With trades on, Expert gained about 9 points against SMART. It made 3,014 offers and accepted 1,027 of the 6,537 it was asked
about; 303 more proposals, with mixed cards or more than two of a kind, it had to decline because our AI only knows one or two cards of one
kind for the same. SMART was written to trade, so this is its own setting. The order of play decides who gets a contested trade.

**Charlesworth's search player is not tested.** The same author also has a stronger player that searches ahead with this network; he
reports 47 wins in 100 against three plain networks, with up to 10 seconds a decision and as many processes as there are cores. In our trial it had one
process on a busy PC and finished only 4 to 5 simulations a decision, too few to say anything (Expert won all 4 games). A fair match needs
the whole PC for a few hours: `--bot search --processes 8 --workers 4`, first with `--level search --bot network` to reproduce his 47%.

## How it works

`tools/rivals/` holds the connections. The bots themselves are GPL-3.0 and are not in this repository. Each match runs in the other
project's engine, which is the referee. At our decisions the public position and our own cards are rebuilt in our engine, our AI answers, and
the move goes back. A move the referee would refuse stops the game with an error.

- **Catanatron** (commit `82aae93`): `catanatron_match.py`. Our legal moves must all be legal there. Its own bot in our seat won 99/400 (24.8%),
  so the seat itself gives no advantage.
- **JSettlers** (2.6.10): `jsettlers_match.py` with `RivalServer.java`, which seats our AI in JSettlers' own server without the network.
  All robots use SMART settings. Our possible roads and settlements must equal the server's list.

- **Charlesworth** (commit `62a1c04`): `charlesworth_match.py`. Our legal roads, settlements and cities must equal the simulator's. The
  network plays by sampling, as in its author's own evaluation. The network in our seat won 88/400 (22.0%, range 18.2-26.3%), so the seat
  gives no advantage. The repository has no licence, so nothing of it is copied here.

House rules that differ from ours, the same for every seat unless noted:

- Catanatron: cards lost to a 7 are drawn at random; numbers lie in the official spiral. Its bots may extend a road through a rival's
  building, which ours never does. AlphaBeta searches a copy of the real game, hidden cards included. Both favour the bots.
- JSettlers: the bank never runs out. Three of the first servers stopped because more than 19 of one card were out, which our search takes to
  be impossible; 12 games were lost with them and replaced by 12 new ones after the fix (248/388 before, 7/12 after). SMART sometimes tries a
  bank trade it cannot pay for, about once in five games; the server refuses and play goes on.

- Charlesworth: discards go down to 7 cards, not to half; victory-point cards count only once played, one development card a turn; roads are
  not limited to 15. Our AI plays its point cards at the end of its turns, or at once when they win. Rivals' shown point cards are passed
  on as hidden ones, which makes our AI slightly underrate them.

## Run it again

```powershell
$env:CATANATRON = "...\catanatron-<commit>\catanatron"   # needs numpy, pyyaml, networkx
python tools/rivals/catanatron_match.py --bot ab2 --level expert --boards 100 --workers 10 --out runs/catanatron
javac -cp jsettlers-2.6.10-full.jar -d bridge tools/rivals/RivalServer.java
python tools/rivals/jsettlers_match.py --java java --jar jsettlers-2.6.10-full.jar --classes bridge --games 400 --workers 20 --out runs/jsettlers  # and --trades
$env:CHARLESWORTH = "...\settlers_of_catan_RL-<commit>"   # needs numpy and torch
python tools/rivals/charlesworth_match.py --level expert --boards 100 --workers 5 --out runs/charlesworth
```

A JSettlers game takes about two minutes because its robots pace themselves, but little processor time. On the PC everything is in
`Downloads\GitHub\catan-bots`. `tests/rivals/` checks the JSettlers connection without JSettlers.

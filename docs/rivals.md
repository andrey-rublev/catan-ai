# Against other people's bots

Our AIs against the two strongest open-source Catan bots we could run, each in its own engine, 26 December 2026.
One of ours plays three copies of the bot, so an equal player would win 25%. Player trades are off everywhere.

| Ours | Three of | Wins | Rate | 95% range |
| --- | --- | --- | --- | --- |
| Expert | JSettlers SMART | 255/400 | 63.8% | 58.9-68.3% |
| Medium | JSettlers SMART | 95/200 | 47.5% | 40.7-54.4% |
| Expert | Catanatron AlphaBeta, depth 2 | 284/400 | 71.0% | 66.4-75.2% |
| Hard | Catanatron AlphaBeta, depth 2 | 270/400 | 67.5% | 62.8-71.9% |
| Expert | Catanatron ValueFunction | 316/400 | 79.0% | 74.7-82.7% |
| Medium | Catanatron ValueFunction | 254/400 | 63.5% | 58.7-68.1% |
| Medium | Catanatron AlphaBeta, depth 2 | 27/40 | 67.5% | 52.0-79.9% |

Hard and Expert are `v11a-both`. Catanatron rows with 400 games use 100 boards, with ours in each seat once; Expert, Hard and the bots met on
the same boards. The ranges treat games as independent. The gap between Expert and Hard there is too small to call.

**What this does not show:** strength against people, or with player trades. SMART was written to trade, and neither bot is a strong human.

## How it works

`tools/rivals/` holds the connections. The bots themselves are GPL-3.0 and are not in this repository. Each match runs in the other
project's engine, which is the referee. At our decisions the public position and our own cards are rebuilt in our engine, our AI answers, and
the move goes back. A move the referee would refuse stops the game with an error.

- **Catanatron** (commit `82aae93`): `catanatron_match.py`. Our legal moves must all be legal there. Its own bot in our seat won 99/400 (24.8%),
  so the seat itself gives no advantage.
- **JSettlers** (2.6.10): `jsettlers_match.py` with `RivalServer.java`, which seats our AI in JSettlers' own server without the network.
  All robots use SMART settings. Our possible roads and settlements must equal the server's list.

House rules that differ from ours, the same for every seat unless noted:

- Catanatron: cards lost to a 7 are drawn at random; numbers lie in the official spiral. Its bots may extend a road through a rival's
  building, which ours never does. AlphaBeta searches a copy of the real game, hidden cards included. Both favour the bots.
- JSettlers: the bank never runs out. Three of the first servers stopped because more than 19 of one card were out, which our search takes to
  be impossible; 12 games were lost with them and replaced by 12 new ones after the fix (248/388 before, 7/12 after). SMART sometimes tries a
  bank trade it cannot pay for, about once in five games; the server refuses and play goes on.

## Run it again

```powershell
$env:CATANATRON = "...\catanatron-<commit>\catanatron"   # needs numpy, pyyaml, networkx
python tools/rivals/catanatron_match.py --bot ab2 --level expert --boards 100 --workers 10 --out runs/catanatron
javac -cp jsettlers-2.6.10-full.jar -d bridge tools/rivals/RivalServer.java
python tools/rivals/jsettlers_match.py --java java --jar jsettlers-2.6.10-full.jar --classes bridge --games 400 --workers 20 --out runs/jsettlers
```

A JSettlers game takes about two minutes because its robots pace themselves, but little processor time. On the PC everything is in
`Downloads\GitHub\catan-bots`. `tests/rivals/` checks the JSettlers connection without JSettlers.

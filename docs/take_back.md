# Taking back a move

A wrong tap on a phone used to be final. When you are the only person at the table, **Take back your last move** now appears under the turn prompt. Ctrl+Z (Cmd+Z on a Mac) does the same. You can go back
several moves in a row.

![The button after placing a settlement](img/take_back/1440.jpg)

## What can be taken back
Only a move that showed you nothing new, and only while nobody has moved since:

| Yes | No |
|---|---|
| roads, settlements and cities, also the starting ones | rolling the dice, ending the turn |
| bank and harbor trades | buying a development card |
| playing a Knight (before the robber moves), Road Building or Year of Plenty | moving the robber, Monopoly |
| a discard | offers to other players and the answers to them |

Your starting road ends your turn, so it is final unless you also place next. A winning move ends the game. Tables with a second person, on the same screen or by invitation, have no take-backs. A game taken up again
after a restart keeps them. Replays, reviews and habits only know the moves that stood.

## For developers
`Room.take_back` in `catan/server/room.py` puts back a copy of the game from before the move, generator included, so the coming dice and cards stay the same. `REVERSIBLE` lists the kinds, and a test fails if the
engine gets a new kind that nobody has decided on.

A position's `rev` used to be the number of moves. It now also grows with a take-back, so late coach advice or a second press for the old position is refused. Saves hold the number of take-backs in `undone`; older
saves load as before.

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/take_back
```

The tests play six games in which every move that can be taken back is, and compare the whole state, the hidden cards and the generator with those before it. `tests/take_back/review_ui.py` checks the button and
the shortcut in a browser at three sizes, also with high contrast and 130% text. It needs `PYTHONPATH` set to the repository, and `PLAYWRIGHT_BROWSERS_PATH` if the browsers are in `web/.review/browsers`.

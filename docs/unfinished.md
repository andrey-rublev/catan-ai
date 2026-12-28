# Continuing a game

Every game is saved on the host's computer after each move. If you close the tab, the app or the computer, the lobby offers **Continue your last game** the next time, with
the opponents, the turn and the points on the board. **All unfinished games** lists the rest, newest first, and deletes the ones you no longer want after a second press.

![The lobby with a game to continue](img/unfinished/lobby-1440.jpg)

- It has to be the same browser on the same computer: the browser holds the secret key to your seat. A bookmark of the game page works too, as before.
- A friend who joined by invitation can also continue in their own browser while the host's app is running. Only the host can delete the game.
- Games in which nobody has moved yet are not listed. Finished games are under **History**.
- The dice and cards go on exactly as they would have. Only the AI's notes are lost: Hard and Expert start again at learning how each player answers their offers.

## For developers
Saves are in `runs/saves`, or `%LOCALAPPDATA%\Tidehold\runs\saves` for the Windows app; `TIDEHOLD_SAVES` names another folder. Before this, games were saved only when that was set. They hold every
secret of a game, tokens and random seed included, and are read only by the server.

`catan/server/saves.py` loads a game when somebody opens it, not when the app starts, so old saves cost no time and a damaged one harms nothing else. The lobby sends the games and keys it has to
`POST /api/games/unfinished` and gets back only public facts of the games it has a seat in.

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/unfinished
```

The tests restart the server in the middle of a game, once in a browser. `tests/unfinished/review_ui.py` checks the lobby and the list at three sizes, also with high contrast and 130% text:
no console errors, sideways scrolling or axe-core violations in 12 screens.

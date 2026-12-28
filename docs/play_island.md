# Play this island

Every saved game keeps its island. Open one from **History**, or import a game a friend exported, and choose **Play this island** in the replay. The lobby opens with that island in place, so you can choose
who plays before you start.

![The lobby with the island from a replay](img/play_island/lobby-1440.jpg)

The dice and the development cards are dealt again: only the board is the same. The lobby also takes over whether 6s and 8s may touch, because that rule changes the board. A note says that this is the island
from the replay, until you pick another seed or change that rule.

Straight after a game, **Same island** is still quicker: it keeps the whole table.

## For developers
The replay already held `seed` and `separate_red`, so the server and the file format did not change, and games saved before this work too. The seed field takes up to 12 digits, so the button is hidden for an
imported game with a negative or longer seed (`reusable` in `web/setup.ts`).

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/play_island
```

`tests/play_island/review_ui.py` checks the replay and the lobby in a browser at three sizes, also with high contrast and 130% text. It needs `PYTHONPATH` set to the repository, and
`PLAYWRIGHT_BROWSERS_PATH` if the browsers are in `web/.review/browsers`.

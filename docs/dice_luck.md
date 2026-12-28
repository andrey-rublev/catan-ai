# Dice luck

The game recap shows whether the dice were kind. Under **From rolls** are two new rows:

- **Average dice:** the cards the same sites would have earned with average dice.
- **Dice luck:** the cards that rolls really paid, minus that average.

![The recap of a game with unusual dice](img/dice_luck/unusual-1440.jpg)

Each roll is averaged over all 36 results, with the buildings and the robber as they stood just before it. So a better site raises the average and not the luck, and a blocked tile is not bad luck.
The note under the table names the players whose luck was **unusual**, more than two standard deviations from their average. In 283 games between four Medium bots that was 6% of players, and the
mean luck was −0.3 cards, close to the zero it should be.

It counts cards only: not which resources they were, cards lost to a seven, steals or trades. If the bank runs out, the missing cards count as bad luck.

## For developers
`catan/server/luck.py` works it out from the public steps whenever `GET /api/history/{id}` is read, as `luck: [{expected, spread}]` per seat. Nothing is added to saved or exported games, so games saved
before this show it too, if they have a recap.

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/dice_luck
```

`tests/dice_luck/review_ui.py` finishes two games in a browser and checks the recap at three sizes, also with high contrast and 130% text: no console errors, sideways scrolling or axe-core violations
in 12 screens. It needs `PYTHONPATH` set to the repository, and `PLAYWRIGHT_BROWSERS_PATH` if the browsers are in `web/.review/browsers`.

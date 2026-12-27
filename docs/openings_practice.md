# Fresh islands

**Puzzles → Fresh islands → Start practice** asks where to settle on a new random island, as often as you like. The puzzle pack has 30 opening positions; this never runs out.
You may be any of the eight settlements of the draft. Medium places everything before yours.

![The answer to an opening](img/openings_practice/answer-1440.jpg)

## How an answer is judged
1. Hard's network judges every free site over 8 dealt worlds: each is played on by a fast bot until your next turn to build, then the network estimates your win chance.
2. The best four and your own site are compared again over 40 new worlds, with the same dice for all of them.
3. The site with the highest average is shown as the best. Your site is **Correct!** if it is that one, **Close enough** if the best leads by no more than four points or three standard
   errors, whichever is larger (the rule of the [game review](game_review.md)), and otherwise **Not quite**.

These are the network's estimates and do not prove which site is best. As a check on 36 new islands, the grading accepted 81% of Hard's own choices, 56% of Medium's and 8% of
random ones. Hard's own choices are not all accepted because it plans its opening with a different search.

An answer takes about a quarter of a second to 1.2 seconds. Nothing is stored: the rating, the streak and the daily set stay as they are. Without the Hard AI the practice says that it cannot start.
Only the settlement is asked, not the road after it. The Players panel calls the other seats Hard, as in all puzzles, although Medium placed their pieces.

## For developers
`catan/server/openings.py`. The ID, for example `31-4`, is the island's seed and the number of settlements already placed, so the server can rebuild the position from it.

| Request | Result |
| --- | --- |
| `GET /api/puzzles/openings/new` | A new ID, or 503 without Hard |
| `GET /api/puzzles/openings/{id}` | The question and the board |
| `POST /api/puzzles/openings/{id}/answer` with `{"action":77}` | Whether it was right, the best site, the estimates and the reason |

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/openings_practice
```

`tests/openings_practice/review_ui.py` plays it by keyboard in a browser with the real Hard AI, at three sizes and in two palettes: no console errors, no sideways scrolling and no axe-core
violations in 18 screenshots. It needs `PYTHONPATH` set to the repository, and `PLAYWRIGHT_BROWSERS_PATH` if the browsers are in `web/.review/browsers`.

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from catan.bots import STYLES, HeuristicBot
from catan.rl.evaluate import wilson
from catan.rl.league import Player, _lineup, match


def test_player_builds_registered_styles() -> None:
    assert type(Player().build()) is HeuristicBot
    for name, factory in STYLES.items():
        assert type(Player(style=name).build()) is factory
    with pytest.raises(ValueError):
        Player(style="unknown")
    with pytest.raises(ValueError):
        Player(Path("model.npz"), style="road")


def test_mixed_matches_individual_rotations() -> None:
    players = {"candidate": Player(), **{name: Player(style=name) for name in STYLES}}
    field = list(players)
    seats, wins, against = Counter(), Counter(), Counter()
    with ThreadPoolExecutor(3) as pool:
        result = match(pool, 3, players, field, 24, 102, mixed=True, profile=True)
        serial = match(pool, 1, players, field, 24, 102, mixed=True, profile=True)
        for key in ("table", "draws", "candidate_against", "first_entry_counts"):
            assert result[key] == serial[key]
        for seed in range(102, 108):
            names = _lineup(field, seed)
            assert names[0] == "candidate" and len(set(names)) == 4
            fixed = match(pool, 1, players, names, 4, seed)
            for name in names:
                seats[name] += 4
                wins[name] += fixed["table"][name]["wins"]
                if name != "candidate":
                    against[name] += fixed["table"]["candidate"]["wins"]

    assert len(seats) > 4
    assert sum(wins.values()) + result["draws"] == 24
    assert sum(against.values()) == 3 * wins["candidate"]
    assert result["first_entry_counts"]["BUILD_SETTLEMENT"] >= 48
    for name, n in seats.items():
        row = result["table"][name]
        assert row["seats"] == n and row["wins"] == wins[name]
        assert row["rate"] == wins[name] / n and row["share"] == wins[name] / 24
        assert (row["low"], row["high"]) == wilson(wins[name], n)
        if name != "candidate":
            row = result["candidate_against"][name]
            assert row["seats"] == n and row["wins"] == against[name]
            assert (row["low"], row["high"]) == wilson(against[name], n)


def test_mixed_rotation_symmetry_and_unsampled_styles() -> None:
    # Four identical policies on one board must win once per entry.
    players = {name: Player() for name in ("candidate", *STYLES)}
    with ThreadPoolExecutor(2) as pool:
        result = match(pool, 2, players, list(players), 4, 17, mixed=True)
    assert len(result["table"]) == 4
    assert len(result["candidate_against"]) == 3
    for row in result["table"].values():
        assert row["wins"] == 1 and row["seats"] == 4


@pytest.mark.parametrize("field,games", [
    (["candidate", "city", "port"], 4),
    (["candidate", "city", "road", "city"], 4),
    (["candidate", "city", "road", "port"], 5),
])
def test_invalid_mixed_schedule(field: list[str], games: int) -> None:
    with ThreadPoolExecutor(1) as pool, pytest.raises(ValueError):
        match(pool, 1, {}, field, games, 0, mixed=True)

import pytest

from catan.bots import HeuristicBot, RandomBot
from catan.bots.arena import play_match


def test_heuristic_beats_three_random_opponents() -> None:
    bots = [HeuristicBot(), RandomBot(), RandomBot(), RandomBot()]
    match = play_match(bots, n_games=200, seed=0, workers=1)
    assert match.bots[0].wins >= 180
    assert match.bots[0].win_rate >= 0.9
    assert all(row.games_by_seat == (50, 50, 50, 50) for row in match.bots)


def test_replay_is_independent_of_worker_count_and_seeded_bot_state() -> None:
    bots = [RandomBot(5), HeuristicBot(), RandomBot(5)]
    result = play_match(bots, 11, seed=45)
    assert result == play_match(bots, 11, seed=45)
    assert result == play_match(bots, 11, seed=45, workers=2)
    assert result != play_match(bots, 11, seed=46)
    assert 1 <= result.mean_turns <= 500
    assert result.draws + sum(result.wins_by_seat) == 11
    assert tuple(row.games_by_seat for row in result.bots) == (
        (4, 4, 3), (3, 4, 4), (4, 3, 4)
    )
    for seat, wins in enumerate(result.wins_by_seat):
        assert wins == sum(row.wins_by_seat[seat] for row in result.bots)
    for row in result.bots:
        assert row.wins == sum(row.wins_by_seat)
        assert row.win_rate == row.wins / 11
        assert 0 <= row.ci95[0] <= row.win_rate <= row.ci95[1] <= 1
        assert row.mean_vp >= 2


@pytest.mark.parametrize(("size", "games", "workers"), [(1, 1, 1), (5, 1, 1), (2, 0, 1), (2, 1, 0)])
def test_bad_configuration(size: int, games: int, workers: int) -> None:
    with pytest.raises(ValueError):
        play_match([RandomBot() for _ in range(size)], games, workers=workers)

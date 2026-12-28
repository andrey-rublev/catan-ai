"""The review of a finished game and the coach of the next one use the same loaded bot, so they must take turns."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
from threading import Lock
from time import sleep
from types import SimpleNamespace

import pytest

from catan.engine import Game
from catan.server import coach


def test_one_search_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    busy, overlaps = Lock(), []

    def act(game: Game, legal: list[int]) -> int:
        free = busy.acquire(blocking=False)
        overlaps.append(not free)
        sleep(.02)
        if free:
            busy.release()
        return legal[0]

    policy = SimpleNamespace(bot=SimpleNamespace(act=act))
    monkeypatch.setattr(coach, "network", lambda policy, views: ([0.] * 1000, None))
    game = Game.new(4, seed=3)
    view, legal = game.state.public_view(0), game.legal_actions()
    with ThreadPoolExecutor(6) as pool:
        picks = list(pool.map(lambda _: coach.shortlist(policy, view, legal), range(12)))
    assert len(overlaps) == 12 and not any(overlaps)
    assert all(p[0] == legal[0] for p in picks)


def test_the_same_advice_together_as_alone() -> None:
    policy = coach.advisor(4, True)
    if policy.kind != "neural":
        pytest.skip("needs an installed Hard AI")
    # Middle positions of different games, where the bot may look for an offer.
    spots = []
    for seed in range(40):
        game, rng = Game.new(4, seed=seed, player_trades=True), Random(seed)
        while not game.is_over and len(spots) < 8:
            moves = game.legal_actions()
            if game.state.turn > 20 and any(coach.decode(m).kind.name == "OFFER" for m in moves):
                spots.append((game.state.public_view(game.current_player), moves))
                break
            game.step(rng.choice([m for m in moves if m < coach.ACTION_SPACE_SIZE] or moves))
    assert len(spots) == 8

    def advise(spot: tuple) -> list:
        return coach.compare(policy, *spot)

    with ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(advise, spot) for spot in spots * 2]:
            assert future.result()

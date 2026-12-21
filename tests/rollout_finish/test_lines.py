from random import Random

import pytest

from catan.engine import DevCard, Game, Phase, actions as A, longest_road_length
from catan.rl import endgame
from catan.rl.rollout_finish import BASE, PRESETS
from catan.rl.search import SearchBot, SearchConfig, determinize


def bridge() -> Game:
    """Task 21 replay, turn 62. The heuristic builds edge 47 and stalls."""
    game = Game.new(seed=8_922_000_004)
    s = game.state
    s.current_player = s.turn_player = 1
    s.phase, s.turn, s.setup_index, s.dice_roll = Phase.MAIN, 62, 8, 7
    for p, sites in enumerate(((26, 44), (24, 25, 46, 49), (8, 22), (9, 10, 23))):
        for v in sites:
            s.owners[v] = p
            s.buildings[v] = 2 if v in (25, 49, 9, 10, 23) else 1
    for p, edges in enumerate(((38, 48, 51, 57), (29, 30, 37, 59, 60, 64),
                               (13, 20, 34, 40, 41, 49, 54, 62), (8, 15, 16, 26))):
        for e in edges:
            s.roads[e] = p
        s.road_lengths[p] = longest_road_length(s, p)
    s.longest_road = 2
    for _ in range(2):
        s.dev_deck.remove(DevCard.VICTORY_POINT)
        s.dev_cards[1][DevCard.VICTORY_POINT] += 1
    s.trade_rates[1] = [3] * 5
    s.resources[1] = [2, 2, 3, 0, 1]
    s.resources[2][1] = s.resources[3][2] = 2
    s.bank = [19 - sum(col) for col in zip(*s.resources)]
    return Game(s)


@pytest.mark.parametrize("config", PRESETS.values())
def test_rival_finishes_on_own_observation(config: SearchConfig) -> None:
    game = bridge()
    view = game.state.public_view(1)
    moves = game.legal_actions()
    assert view.my_vp == 8 and view.visible_vp[1] == 6
    assert SearchBot({}, BASE).fast.act(game, moves) == A.ROAD + 47
    twin = determinize(view, Random(7))
    assert twin.state.resources != game.state.resources
    for sim in (game, twin):
        rng = sim.state.rng.getstate()
        line = endgame.rollout_line(sim.state.public_view(1), moves, config.rollout_steps)
        assert line == (A.ROAD + 46, A.ROAD + 52)
        first = sim.clone()
        first.step(line[0])
        assert endgame.rollout_line(first.state.public_view(1), first.legal_actions(),
                                    config.rollout_steps) == line[1:]
        SearchBot({}, config)._advance(sim, 0, 63)
        assert sim.winner == 1 and sim.state.road_lengths[1] == 7
        assert sim.state.rng.getstate() == rng


@pytest.mark.parametrize("limit", [12, 36])
def test_shared_cap_and_no_three_action_finishes(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    s = bridge().state
    # A trade followed by two roads works, but no two-action win exists.
    s.resources[1] = [1, 2, 6, 3, 3]
    s.bank = [19 - sum(col) for col in zip(*s.resources)]
    game = Game(s)
    moves, view = game.legal_actions(), s.public_view(1)
    longer = game.clone()
    for move in (A.TRADE + 8, A.ROAD + 46, A.ROAD + 52):
        longer.step(move)
    assert longer.winner == 1
    calls = []
    step = Game.step

    def count(trial: Game, move: int) -> None:
        calls.append(move)
        step(trial, move)

    monkeypatch.setattr(Game, "step", count)
    assert not endgame.rollout_line(view, moves, limit)
    assert 0 < len(calls) <= limit
    if limit == 12:
        assert len(calls) == limit
    assert A.BUY_DEV not in calls
    assert s.public_view(1) == view


def test_trade_and_immediate_city() -> None:
    s = bridge().state
    s.buildings[24] = 2
    s.resources[1] = [0, 0, 3, 2, 2]
    s.bank = [19 - sum(col) for col in zip(*s.resources)]
    game = Game(s)
    trade, city = endgame.rollout_line(s.public_view(1), game.legal_actions(), 12)
    assert A.decode(trade) == (A.K.TRADE, 2, 4)
    assert city == A.CITY + 46
    game.step(trade)
    assert endgame.rollout_line(s.public_view(1), game.legal_actions(), 12) == (city,)
    game.step(city)
    assert game.winner == 1


def test_opt_in_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    for mode in (False, True, "finish_only"):
        assert SearchConfig(endgame=mode).rollout_steps == 0
    with pytest.raises(ValueError):
        SearchConfig(endgame="rollout_0")
    calls = []

    def no_finish(view, moves, steps):
        calls.append((view.player, steps))
        return ()

    monkeypatch.setattr(endgame, "rollout_line", no_finish)
    original, trial = bridge(), bridge()
    SearchBot({}, BASE)._advance(original, 2, 63)
    assert not calls
    SearchBot({}, PRESETS["rollout_12"])._advance(trial, 2, 63)
    assert calls[0] == (1, 12)
    assert trial.state.public_view(2) == original.state.public_view(2)
    assert trial.state.rng.getstate() == original.state.rng.getstate()

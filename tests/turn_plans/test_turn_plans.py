from random import Random

import pytest

from catan.bots import HeuristicBot
from catan.engine import Game, Phase, actions as A
from catan.rl.search import JointSearch, SearchBot, SearchConfig, TurnSearch, determinize, load_config
from catan.rl.turn_plans import MAX_ACTIONS, plans, play, position


def main_phases(seeds, step=7):
    bot = HeuristicBot()
    for seed in seeds:
        game, count = Game.new(4, seed=seed), 0
        while not game.is_over:
            moves = game.legal_actions()
            if game.state.phase == Phase.MAIN and len(moves) > 1:
                count += 1
                if count % step == 0:
                    yield game
            game.step(bot.act(game, moves))


def test_plans_are_legal_and_distinct_in_every_hidden_world():
    checked = 0
    for game in main_phases(range(3)):
        view = game.state.public_view(game.current_player)
        found = plans(view, limit=60)
        assert found[0] == () and len(set(found)) == len(found)
        world = determinize(view, Random(99))
        reached = set()
        for plan in found:
            assert len(plan) <= MAX_ACTIONS
            sim = world.clone()
            for move in plan:
                if sim.is_over:  # a bought point won
                    break
                assert move in sim.legal_actions()
                sim.step(move)
            else:
                if not sim.is_over:
                    assert sim.state.phase == Phase.MAIN
                    reached.add(position(sim))
                    checked += 1
                    continue
            reached.add(plan)
        assert len(reached) == len(found)
    assert checked > 200


def test_plans_use_only_the_view_and_leave_the_game_alone():
    for game in main_phases([5], step=11):
        p = game.current_player
        view = game.state.public_view(p)
        found = plans(view, limit=60)
        assert game.state.public_view(p) == view
        other = determinize(view, Random(1234))
        assert plans(other.state.public_view(p), limit=60) == found


def test_play_carries_out_the_plan_and_passes():
    game = next(main_phases([8]))
    turn = game.state.turn
    sim = game.clone()
    play(sim, plans(game.state.public_view(game.current_player))[-1])
    assert sim.is_over or sim.state.turn == turn + 1
    assert game.state.turn == turn


def test_plans_need_a_main_phase():
    game = Game.new(4, seed=1)
    with pytest.raises(ValueError):
        plans(game.state.public_view(game.current_player))


def test_knights_and_monopoly_are_never_planned():
    for game in main_phases([2, 3], step=9):
        for plan in plans(game.state.public_view(game.current_player), limit=60):
            assert A.KNIGHT not in plan
            assert not any(A.MONOPOLY <= m < A.PLENTY for m in plan)


SMALL = dict(draft=True, adaptive=True, forecast=True, balanced_opening=True, endgame=True)


@pytest.fixture(scope="module")
def weights():
    import torch
    from catan.rl.model import PolicyValue

    torch.manual_seed(3)
    return PolicyValue(32).cpu_weights()


def test_settings_round_trip_and_older_checkpoints_keep_their_class():
    from dataclasses import asdict

    for config in (SearchConfig(**SMALL), JointSearch(**SMALL), TurnSearch(**SMALL, plan_keep=3)):
        again = load_config(asdict(config))
        assert again == config and type(again) is type(config)
    assert "turns" not in asdict(JointSearch(**SMALL))
    with pytest.raises(ValueError):
        TurnSearch(**SMALL, plan_keep=1)


def test_turn_search_is_legal_repeatable_and_only_changes_main_phases(weights):
    plain = SearchBot(weights, JointSearch(**SMALL))
    # An untrained network barely separates positions, so accept any lead.
    bot = SearchBot(weights, TurnSearch(**SMALL, plan_limit=30, plan_keep=3, plan_worlds=2, plan_final=3,
                                        plan_errors=0., plan_lead=0.))
    strict = SearchBot(weights, TurnSearch(**SMALL, plan_limit=30, plan_keep=3, plan_worlds=2,
                                           plan_final=3, plan_lead=1.))
    game, changed = Game.new(4, seed=4), 0
    while not game.is_over:
        moves = game.legal_actions()
        if len(moves) == 1 or game.state.turn == 0 or game.state.turn > 40:
            game.step(HeuristicBot().act(game, moves))
            continue
        usual, move = plain.act(game, moves), bot.act(game, moves)
        assert move in moves and move == bot.act(game.clone(), moves)
        assert strict.act(game, moves) == usual  # no plan can lead by a whole win
        if game.state.phase != Phase.MAIN:
            assert move == usual
        changed += move != usual
        game.step(move)
    assert changed


def test_turn_search_ignores_hidden_cards(weights):
    bot = SearchBot(weights, TurnSearch(**SMALL, plan_limit=30, plan_keep=3, plan_worlds=2, plan_final=3))
    for game in main_phases([6], step=9):
        view = game.state.public_view(game.current_player)
        other = determinize(view, Random(77))
        assert bot.act(game, game.legal_actions()) == bot.act(other, other.legal_actions())

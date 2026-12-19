from hashlib import sha256

import pytest

from catan.bots import STYLES, HeuristicBot, RandomBot
from catan.bots.arena import play_match
from catan.engine import ActionType as K, Game, Phase, decode


def play(bot: HeuristicBot, seed: int, seats: int = 4) -> list[int]:
    game = Game.new(seats, seed=seed)
    actions = []
    while not game.is_over:
        moves = game.legal_actions()
        action = bot.act(game, moves)
        assert action in moves
        actions.append(action)
        game.step(action)
    assert game.winner is not None
    return actions


def test_registry() -> None:
    assert {"city", "army", "road", "port", "raider"} <= STYLES.keys()
    for name, factory in STYLES.items():
        assert factory().name == name


@pytest.mark.parametrize("name,hand,baseline,style", [
    ("city", [0, 0, 1, 2, 2], K.BUY_DEV, K.END_TURN),
    ("army", [0, 0, 1, 2, 3], K.BUILD_CITY, K.BUY_DEV),
    ("road", [1, 1, 0, 0, 0], K.END_TURN, K.BUILD_ROAD),
])
def test_build_priorities(name: str, hand: list[int], baseline: K, style: K) -> None:
    state = Game.new(seed=12).state
    state.phase = Phase.MAIN
    state.owners[0], state.buildings[0] = 0, 1
    # Two roads already reach a vacant settlement site.
    first = state.board.vertex_edges[0][0]
    end = state.board.vertex_neighbors[0][0]
    second = next(e for e in state.board.vertex_edges[end] if e != first)
    state.roads[first] = state.roads[second] = 0
    state.resources[0] = hand
    state.bank = [19 - n for n in hand]
    moves = Game(state).legal_actions()
    view = state.public_view(0)
    assert decode(HeuristicBot().choose(view, moves)).kind == baseline
    assert decode(STYLES[name]().choose(view, moves)).kind == style


def test_port_opening() -> None:
    game = Game.new(seed=10)
    moves = game.legal_actions()
    harbors = game.state.board.vertex_harbor
    assert harbors[decode(HeuristicBot().act(game, moves)).a] == -1
    assert harbors[decode(STYLES["port"]().act(game, moves)).a] >= 0


def test_raider_targets_highest_visible_eligible_victim() -> None:
    game = Game.new(seed=51)
    bot = STYLES["raider"]()
    thefts = 0
    while not game.is_over:
        moves = game.legal_actions()
        action = bot.act(game, moves)
        if game.state.phase == Phase.ROBBER:
            vp = game.state.public_view(game.current_player).visible_vp
            victims = [decode(i).b for i in moves if decode(i).b != -1]
            if victims:
                assert decode(action).b in victims
                assert vp[decode(action).b] == max(vp[p] for p in victims)
                thefts += 1
        game.step(action)
    assert thefts


@pytest.mark.parametrize("name", STYLES)
@pytest.mark.parametrize("seats,seed", [(2, 42), (3, 102), (4, 17), (4, 315)])
def test_legal_deterministic_games(name: str, seats: int, seed: int) -> None:
    factory = STYLES[name]
    assert play(factory(), seed, seats) == play(factory(), seed, seats)


@pytest.mark.parametrize("name", STYLES)
def test_beats_random(name: str) -> None:
    bots = [STYLES[name](), RandomBot(), RandomBot(), RandomBot()]
    result = play_match(bots, 16, seed=915)
    assert result.bots[0].wins >= 14
    assert not result.draws


@pytest.mark.parametrize("seed,expected", [
    (0, "ffa5be9a3af3e697b64d15a6b9487a83a4a4410f6f7ab2ae79b245fbd613fadf"),
    (17, "1e9792c5edc7c9b7c27dd47b4715bfa31750d79294f5c76961c34c48e1c9ebee"),
    (12345, "225185f4a4734e5983c00034e765ef010117789bdc217fe2a239d1ee978bdb0b"),
])
def test_original_heuristic_trace(seed: int, expected: str) -> None:
    # Complete four-seat action sequences captured before introducing styles.
    actions = play(HeuristicBot(), seed)
    assert sha256(str(actions).encode()).hexdigest() == expected

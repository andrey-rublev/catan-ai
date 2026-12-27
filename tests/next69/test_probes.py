"""The privileged probes must never affect ordinary seats or the real RNG."""
from copy import deepcopy
from math import inf

import pytest

from catan.engine import DevCard, Game, Phase, actions as A
from tools import next69 as exp

SEED = exp.BASE + 400_000
needs_hard = pytest.mark.skipif(
    exp.native._LIB is None or not exp.HARD.exists(), reason="requires installed native Hard"
)


def position() -> Game:
    game = Game.new(4, seed=SEED, player_trades=True)
    while game.state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        game.step(game.legal_actions()[0])
    s = game.state
    s.phase, s.turn, s.dice_roll = Phase.MAIN, 17, 6
    s.resources = [[1, 1, 1, 2, 3], [0, 2, 0, 1, 0], [1, 0, 2, 0, 0], [0] * 5]
    s.bank = [19 - sum(column) for column in zip(*s.resources)]
    for p, card in [(1, DevCard.KNIGHT), (2, DevCard.VICTORY_POINT)]:
        s.dev_cards[p][card] += 1
        s.dev_deck.remove(card)
    return Game(s)


def top(game: Game, card: DevCard) -> None:
    deck = game.state.dev_deck
    deck.remove(card)
    deck.append(card)


@needs_hard
def test_hard_never_gets_the_preview() -> None:
    game = position()
    top(game, DevCard.KNIGHT)
    other = game.clone()
    for hands in (other.state.resources, other.state.dev_cards):
        hands[1], hands[2] = hands[2], hands[1]
    top(other, DevCard.MONOPOLY)
    other.state.rng.seed(SEED + 1)
    assert game.state.public_view(0) == other.state.public_view(0)
    assert game.legal_actions() == other.legal_actions()
    assert game.state.rng.getstate() != other.state.rng.getstate()
    assert game.state.dev_deck != other.state.dev_deck
    outputs = []
    for real in (game, other):
        bots = [exp.hard() for _ in range(4)]
        before = real.state.rng.getstate()
        counts = [[0, 0] for _ in bots]

        def forbidden(*args):
            pytest.fail("An ordinary seat called the oracle")

        outputs.append(exp.decide(real, bots, forbidden, {1}, counts))
        assert counts == [[0, 0]] * 4
        assert real.state.rng.getstate() == before
    assert outputs[0] == outputs[1]


@needs_hard
def test_history_forks_preserve_beliefs_without_sharing() -> None:
    bot = exp.hard()
    bot.act(position(), position().legal_actions())
    beliefs = bot.negotiator.replies.beliefs.hard
    beliefs[1] = .75
    branch = exp.fork(bot)
    assert branch.negotiator.bot is branch.planner
    assert branch.negotiator.previous == bot.negotiator.previous
    assert branch.negotiator.replies.beliefs.hard == beliefs
    branch.negotiator.replies.beliefs.hard[1] = .1
    assert beliefs[1] == .75


@needs_hard
def test_purchase_is_conditioned_on_card_and_preserves_early_city() -> None:
    game = position()
    bot = exp.hard()
    moves = [i for i in game.legal_actions() if i < A.ACTION_SPACE_SIZE]
    city = next(i for i in moves if A.CITY <= i < A.DISCARD)
    for card in (DevCard.VICTORY_POINT, DevCard.MONOPOLY):
        top(game, card)
        assert exp.purchase(game, bot, moves, A.END_TURN) == A.BUY_DEV
        assert exp.purchase(game, bot, moves, city) == city
    top(game, DevCard.KNIGHT)
    assert exp.purchase(game, bot, moves, A.END_TURN) == A.END_TURN
    game.state.knights[1] = 2
    for _ in range(2):
        game.state.dev_deck.remove(DevCard.KNIGHT)
    replacement = exp.purchase(game, bot, moves, A.BUY_DEV)
    assert replacement in moves and replacement != A.BUY_DEV


def test_city_preview_does_not_draw_or_change_the_build_type() -> None:
    game = position()
    moves = game.legal_actions()
    sites = [i for i in moves if A.CITY <= i < A.DISCARD]
    assert len(sites) == 2
    rng = game.state.rng.getstate()
    assert exp.city(game, None, moves, A.END_TURN) is None
    assert exp.city(game, None, moves, A.BUY_DEV) is None
    assert exp.city(game, None, sites[:1], sites[0]) is None
    assert exp.city(game, None, moves, sites[0]) in sites
    assert game.state.rng.getstate() == rng


class Scripted:
    def __init__(self) -> None:
        self.actions = 0

    def act(self, game: Game, moves: list[int]) -> int:
        self.actions += 1
        if A.END_TURN in moves:
            return A.END_TURN
        return moves[self.actions % len(moves)]


def test_rotations_agree_with_four_independent_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    # Small synthetic game for each seat. Force a split on each player's first MAIN.
    real_new = Game.new

    def new(*args, **kwargs):
        game = real_new(*args, **kwargs, max_turns=8)
        for p in range(4):
            game.state.resources[p] = [1, 1, 1, 1, 1]
        game.state.bank = [15] * 5
        return game

    monkeypatch.setattr(Game, "new", new)
    monkeypatch.setattr(exp, "hard", Scripted)
    monkeypatch.setattr(exp, "fork", deepcopy)

    def probe(game, bot, moves, usual):
        return A.BUY_DEV if A.BUY_DEV in moves else usual

    seed = SEED + 2
    shared = exp.rotations(seed, probe, inf)
    for p in range(4):
        table = [Scripted() for _ in range(4)]
        counts = [[0, 0] for _ in table]
        game = new(4, seed=seed, player_trades=True)
        while not game.is_over:
            game.step(exp.decide(game, table, probe, {p}, counts)[1])
        assert shared["winners"][p] == game.winner
        assert shared["counts"][p] == counts[p]
    assert sum(changes > 0 for _, changes in shared["counts"]) >= 2


def test_cutoff_draws_and_board_bootstrap() -> None:
    rows = [dict(winners=[0, None, None, None], counts=[[1, 0]] * 4) for _ in range(300)]
    for row in rows[:48]:
        row["winners"][1] = 1
    result = exp.summarize(rows, SEED + 3, 348)
    assert result["passed"] and result["wins"]["rate"] == .29
    assert result["wins"]["interval"][0] >= .25
    rows[0]["winners"][1] = None
    assert not exp.summarize(rows, SEED + 3, 348)["passed"]

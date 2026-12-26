"""Rerank plausible opening moves by simulating the draft and early production."""
from random import Random
from typing import Sequence, TypeVar

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import ACTION_SPACE_SIZE, Game, Phase, PublicView
from catan.engine.actions import SETTLEMENT
from . import native
from .draft import opening_scores
from .encode import encode
from .rollout import predict
from .search import JointSearch, OpeningSearch, SearchBot, SearchConfig, _income, determinize


T = TypeVar("T")
PATHS = 12


class _Dice(Random):
    """Supply indices into the engine's ordered two-dice outcome table."""

    def __init__(self, indices: list[int]):
        super().__init__(0)
        self.indices = iter(indices)

    def choice(self, seq: Sequence[T]) -> T:
        if len(seq) != 36:
            raise ValueError("Expected the two-dice roll table")
        return seq[next(self.indices)]


def _paths(rng: Random, turns: int) -> list[list[int]]:
    """Spread each group of three adjacent quantiles across three rolls."""
    order = sorted(range(36), key=lambda i: i // 6 + i % 6)
    paths: list[list[int]] = [[] for _ in range(PATHS)]
    for _ in range(0, turns, 3):
        groups = [rng.sample(order[i:i+3], 3) for i in range(0, 36, 3)]
        for column in zip(*groups):
            for path, outcome in zip(paths, rng.sample(column, PATHS)):
                path.append(outcome)
    return paths


def _widen(view: PublicView, moves: Sequence[int], shortlist: np.ndarray) -> np.ndarray:
    """Give productive inland sites a chance even if the draft predicts a bad return."""
    def production(i: int) -> float:
        wood, brick, wool, grain, ore = _income(view, moves[i] - SETTLEMENT)
        return wood + brick + 1.1 * wool + 1.55 * grain + 1.7 * ore

    remaining = sorted((i for i in range(len(moves)) if i not in shortlist),
                       key=production, reverse=True)
    return np.asarray([*shortlist, *remaining[:3]])


class Drafts:
    """Setup moves the simulated players of one bot have already chosen on one board.

    Such a player sees only the public position and its own hand, and starts from its own fixed seed, so the same position
    always gets the same move. Forecasts reach the same positions many times.
    """

    def __init__(self, bot: SearchBot, view: PublicView):
        self.settings = self._settings(bot, view)
        self.moves: dict[tuple, int] = {}

    @staticmethod
    def _settings(bot: SearchBot, view: PublicView) -> tuple:
        return view.board, bot.weights, bot.config, bot.joint, bot.fast, view.num_players

    @classmethod
    def of(cls, bot: SearchBot, view: PublicView) -> "Drafts":
        """The bot's own, or fresh ones if its settings or the board changed."""
        drafts = bot.drafts
        if drafts is None or any(a is not b for a, b in zip(drafts.settings, cls._settings(bot, view))):
            drafts = bot.drafts = cls(bot, view)
        return drafts

    def step(self, game: Game, actor: SearchBot | HeuristicBot, role: str) -> int:
        """Play the move of ``actor``, who fills ``role`` in the forecast."""
        if role == "heuristic" and type(actor) is not HeuristicBot:  # may choose differently each time
            move = actor.act(game, game.legal_actions())
            game.step(move)
            return move
        s = game.state
        p = s.current_player
        key = (role, s.phase, s.setup_index, s.setup_vertex, *s.owners, *s.roads, *s.bank, *s.resources[p],
               *map(sum, s.resources))
        move = self.moves.get(key)
        if move is None:
            move = self.moves[key] = actor.act(game, game.legal_actions())
        game.step(move)
        return move


class _ReplyBot(SearchBot):
    """A smaller balanced forecast. Its inner tables never request another reply."""

    def _opening(self, view: PublicView, moves: Sequence[int], rng: Random,
                 prior: dict[int, float]) -> int:
        return forecast(self, view, moves, rng, prior, reply=True)


def forecast(bot: SearchBot, view: PublicView, moves: Sequence[int], rng: Random,
             prior: dict[int, float], *, reply: bool = False) -> int:
    """Try both draft-aware and greedy tables with shared dice and deck orders."""
    options = opening_options(bot, view, moves, rng, prior, reply=reply)
    mode = bot.config.balanced_opening
    return options[mode] if isinstance(mode, str) and mode in options else options["original"]


def opening_options(bot: SearchBot, view: PublicView, moves: Sequence[int], rng: Random,
                    prior: dict[int, float], *, reply: bool = False) -> dict[str, int]:
    """Expose paired choices to the matched league without repeating shared search."""
    scores = opening_scores(view, moves, prior)
    shortlist = np.argsort(-scores, kind="stable")[:7]
    balanced = bot.config.balanced_opening
    if balanced:
        sites = bot.joint.reply_sites if bot.joint else 4
        shortlist = shortlist[:sites] if reply else _widen(view, moves, shortlist)
        # Change the order of rolls across boards without accessing the game RNG.
        rng.seed(f"{rng.getrandbits(128)}:{view.board.numbers}:{view.board.resources}")
    distilled = balanced in ("distilled_blend", "distilled_full")
    rerank = not reply and view.setup_index < 3 and (
        distilled or balanced in ("rival_blend", "rival_full"))
    if rerank:
        initial = rng.getstate()
    repeats = 1
    if isinstance(bot.config, OpeningSearch) and not reply:
        repeats = bot.config.first_forecasts if rerank else bot.config.later_forecasts
    combined = np.mean([_evaluate(bot, view, moves, rng, scores, shortlist, reply=reply)
                        for _ in range(repeats)], axis=0)
    options = {"original": moves[int(shortlist[combined.argmax()])]}
    if rerank:
        count = bot.joint.finalists if bot.joint else 3
        finalists = np.argsort(-combined, kind="stable")[:count]
        shortlist = shortlist[finalists]
        rng.setstate(initial)
        revised = np.mean([_evaluate(bot, view, moves, rng, scores, shortlist, realistic=True,
                                     distilled=distilled) for _ in range(repeats)], axis=0)
        blended = (combined[finalists] + revised) / 2
        prefix = "distilled" if distilled else "rival"
        options[prefix + "_blend"] = moves[int(shortlist[blended.argmax()])]
        options[prefix + "_full"] = moves[int(shortlist[revised.argmax()])]
    return options


def _evaluate(bot: SearchBot, view: PublicView, moves: Sequence[int], rng: Random,
              scores: np.ndarray, shortlist: np.ndarray, *, reply: bool = False,
              realistic: bool = False, distilled: bool = False) -> np.ndarray:
    p = view.player
    balanced = bot.config.balanced_opening
    budget = PATHS if balanced else bot.config.samples
    samples = (bot.joint.reply_paths if bot.joint else 3) if reply else budget
    estimates = np.zeros(len(shortlist))
    planner = SearchBot(bot.weights, SearchConfig(draft=True))
    drafts = bot.drafts if reply and bot.drafts else Drafts.of(bot, view)
    if distilled:
        from .distilled_rival import DistilledBot
        opponent = DistilledBot(bot.weights, SearchConfig(draft=True))
    elif realistic:
        # Inner forecasts never recurse or run the simulated finish search.
        inner = SearchConfig(seed=bot.config.seed, draft=True, balanced_opening=True)
        if bot.joint:
            inner = JointSearch(seed=bot.config.seed, draft=True, balanced_opening=True,
                                adaptive=True, endgame=True, reply_sites=bot.joint.reply_sites,
                                reply_paths=bot.joint.reply_paths)
        opponent = _ReplyBot(bot.weights, inner)
        if bot.fast.__dict__ == opponent.fast.__dict__:  # The opponent's forecasts use the same simulated players.
            opponent.drafts = drafts
    leaves, indices = [], []
    compiled = balanced and native.ready(bot)
    # Once seated, condition only on the current public snapshot. Future
    # opponents see their own simulated observations, never the real game.
    # Both tables agree through the return. Share that prefix, then keep
    # the original two rival models for seats picking after us.
    prefixes = {}
    for rival in (planner, bot.fast):
        world = determinize(view, rng)
        seeds = [rng.getrandbits(128) for _ in range(budget)][:samples]
        paths = _paths(rng, 13 + p) if balanced else []
        for j, idx in enumerate(shortlist):
            draft = world.clone()
            draft.step(moves[idx])
            if realistic:
                if j not in prefixes:
                    actions = []
                    while True:
                        returning = (draft.current_player == p
                                     and draft.state.phase == Phase.SETUP_SETTLEMENT)
                        own = distilled and draft.current_player == p
                        actions.append(drafts.step(draft, *((planner, "planner") if own else (opponent, "opponent"))))
                        if returning:
                            break
                    prefixes[j] = actions
                else:
                    for action in prefixes[j]:
                        draft.step(action)
            while draft.state.turn == 0:
                own = rival is planner or draft.current_player == p
                drafts.step(draft, *((planner, "planner") if own else (rival, "heuristic")))
            if compiled:
                winners, rows = native.scripted(draft, seeds, paths[:samples], p, 13 + p)
                indices += [j] * len(rows)
                leaves.extend(rows)
                estimates[j] += winners.count(p)
                continue
            for k, seed in enumerate(seeds):
                sim = draft.clone()
                sim.state.rng.seed(seed)
                sim.state.rng.shuffle(sim.state.dev_deck)
                dice = _Dice(paths[k]) if balanced else Random(seed)
                bot._advance(sim, p, 13 + p, dice)
                if sim.is_over:
                    estimates[j] += sim.winner == p
                else:
                    indices.append(j)
                    leaves.append(encode(sim.state.public_view(p)).flat())
    if leaves:
        mask = np.ones((len(leaves), ACTION_SPACE_SIZE), bool)
        _, values = predict(bot.forecast_values or bot.weights, np.stack(leaves), mask)
        np.add.at(estimates, indices, values)
    draft_weight = .004 if balanced == "light_prior" else .008
    if bot.joint:
        draft_weight = bot.joint.draft_weight
    return estimates / (2 * samples) + draft_weight * scores[shortlist]

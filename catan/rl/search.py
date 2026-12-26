"""Public-information planning. Workers need only NumPy and the engine."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Callable, Literal, Sequence

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Board, Game, Phase, PublicView, State, actions as A
from .robber_pressure import MODES, PressureMode, redirect
from .encode import TO_ENGINE, encode
from .rollout import Leaves, Weights, predict

if TYPE_CHECKING:
    from .forecast import Drafts


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 7301
    top_k: int = 3
    samples: int = 3
    rounds: int = 1
    prior: float = 0.08
    # Zero retains the legacy rollout planner and its random stream.
    worlds: int = 0
    simulations: int = 6  # root branches per world
    draft: bool = False
    routes: bool = False
    economy: bool = False
    adaptive: bool = False
    connect: bool = False
    forecast: bool = False
    # True preserves each original preset, including serialized checkpoints.
    balanced_opening: bool | Literal[
        "light_prior", "rival_blend", "rival_full", "distilled_blend", "distilled_full"
    ] = False
    endgame: bool | Literal["finish_only", "rollout_12", "rollout_36"] | PressureMode = False

    @property
    def rollout_steps(self) -> int:
        """Additional simulated transitions per decision, independent of root tactics."""
        return {"rollout_12": 12, "rollout_36": 36}.get(self.endgame, 0)

    def __post_init__(self) -> None:
        if self.balanced_opening not in (False, True, "light_prior", "rival_blend", "rival_full",
                                         "distilled_blend", "distilled_full") or (
                self.endgame not in (False, True, "finish_only", *MODES) and not self.rollout_steps):
            raise ValueError("Unknown opening or endgame mode")
        if self.endgame in MODES and (self.worlds or not self.draft or not self.adaptive):
            raise ValueError("Robber pressure requires adaptive draft search")
        if min(self.top_k, self.samples, self.rounds, self.simulations) < 1 or self.prior < 0 or self.worlds < 0:
            raise ValueError("Invalid search budget or prior")


@dataclass(frozen=True)
class JointSearch(SearchConfig):
    """Opt-in adaptive serving knobs. Legacy SearchConfig serializes unchanged."""

    joint: Literal[True] = True
    temperature: float = 1.
    close_gap: float = .045
    draft_weight: float = .008
    defense_vp: int = 8
    tile: bool = False
    finalists: int = 3
    reply_sites: int = 4
    reply_paths: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.joint is not True or self.worlds or not self.adaptive or not self.draft
                or self.balanced_opening not in (True, "rival_blend")
                or self.endgame not in (True, "rollout_12")):
            raise ValueError("Joint tuning requires adaptive balanced search with tactics")
        if (not 0 < self.temperature < float("inf") or not 0 <= self.close_gap <= 1
                or not 0 <= self.draft_weight <= 1 or not 1 <= self.defense_vp <= 10
                or not 1 <= self.finalists <= 10 or not 1 <= self.reply_sites <= 7
                or not 1 <= self.reply_paths <= 12):
            raise ValueError("Invalid joint search settings")


@dataclass(frozen=True)
class TurnSearch(JointSearch):
    """Opt-in whole-turn comparison after the usual choice. JointSearch serializes unchanged."""

    turns: Literal[True] = True
    plan_limit: int = 120  # distinct positions listed
    plan_keep: int = 6  # plans kept by the network, then halved by rollouts
    plan_worlds: int = 4  # paired rollouts per halving round
    plan_final: int = 8  # further rollouts for the last two plans
    plan_errors: float = 1.5  # standard errors a plan must lead by
    plan_lead: float = .01

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.turns is not True or self.plan_limit < 2 or self.plan_keep < 2
                or self.plan_worlds < 2 or self.plan_final < 2
                or not 0 <= self.plan_errors < float("inf") or not 0 <= self.plan_lead <= 1):
            raise ValueError("Invalid turn plan settings")


@dataclass(frozen=True)
class OpeningSearch(TurnSearch):
    """Opt-in repeated opening forecasts, averaged. TurnSearch serializes unchanged."""

    openings: Literal[True] = True
    first_forecasts: int = 2  # of a first settlement, or of any pick that rivals can still answer
    later_forecasts: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.openings is not True or self.balanced_opening != "rival_blend" or min(
                self.first_forecasts, self.later_forecasts) < 1:
            raise ValueError("Invalid opening settings")


@dataclass(frozen=True)
class JudgedOpeningSearch(OpeningSearch):
    """Opt-in opening forecasts judged by the separate value network. OpeningSearch serializes unchanged."""

    judged: Literal[True] = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judged is not True:
            raise ValueError("Invalid opening settings")


@dataclass(frozen=True, kw_only=True)
class DraftOpeningSearch(JudgedOpeningSearch):
    """Keep the learned vector out of older configs, whose loaders reject unknown keys."""

    draft_coefficients: tuple[float, ...]


@dataclass(frozen=True)
class SideSearch(TurnSearch):
    """Opt-in rollouts for robber targets and discards, on the whole-turn budget. TurnSearch serializes unchanged."""

    sides: Literal[True] = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sides is not True:
            raise ValueError("Invalid side move settings")


def load_config(values: dict) -> SearchConfig:
    """Rebuild the settings class recorded in a checkpoint."""
    if "draft_coefficients" in values:
        from .next63 import check_coefficients
        if values.get("judged") is not True:
            raise ValueError("Draft coefficients require judged openings")
        coefficients = check_coefficients(values["draft_coefficients"])
        return DraftOpeningSearch(**(values | {"draft_coefficients": coefficients}))
    kinds = dict(sides=SideSearch, judged=JudgedOpeningSearch, openings=OpeningSearch, turns=TurnSearch, joint=JointSearch)
    return next((kind for name, kind in kinds.items() if values.get(name)), SearchConfig)(**values)


def determinize(view: PublicView, rng: Random, *, like: Game | None = None) -> Game:
    """Reconstruct a fresh world using only a snapshot and independent entropy.

    ``like`` may be an earlier, unplayed world of the same view. It only saves time.
    """
    p = view.player
    if p != view.current_player or view.phase == Phase.OVER:
        raise ValueError("Expected an acting player's view")
    s = State(view.board, view.num_players, Random(rng.getrandbits(128)), view.max_turns)
    for key in ("current_player", "turn_player", "phase", "turn", "dice_roll", "robber",
                "setup_index", "setup_vertex", "free_roads", "dev_played", "largest_army",
                "longest_road"):
        setattr(s, key, getattr(view, key))
    for key in ("bank", "knights", "owners", "buildings", "roads", "road_lengths",
                "pending_discards", "bought_this_turn"):
        setattr(s, key, list(getattr(view, key)))
    s.trade_rates = list(map(list, view.trade_rates))
    s.resources[p] = list(view.resources)
    s.dev_cards[p] = list(view.dev_cards)
    others = [i for i in range(view.num_players) if i != p]
    cards = [r for r in range(5) for _ in range(19 - view.bank[r] - view.resources[r])]
    if view.turn == 0 or (view.turn == 1 and not view.dice_roll and not view.dev_played):
        # Before the first roll, each nonempty hand came from a single
        # second settlement. Match possible sites to the public bank.
        options = []
        for i in others:
            sites = [v for v, owner in enumerate(view.owners) if owner == i]
            hands = [[view.board.resources[t] for t in view.board.vertex_tiles[v]
                      if view.board.resources[t] >= 0] for v in sites]
            options.append([h for h in hands if len(h) == view.resource_counts[i]]
                           if view.resource_counts[i] else [[]])
        deals = [deal for deal in product(*options) if sorted(sum(deal, [])) == cards]
        for i, hand in zip(others, rng.choice(deals)):
            s.resources[i] = [hand.count(r) for r in range(5)]
    else:
        rng.shuffle(cards)
        for i in others:
            for _ in range(view.resource_counts[i]):
                s.resources[i][cards.pop()] += 1

    # Only knight plays are counted publicly. All missing non-knights must
    # be action cards, never points. A free road proves at least one play.
    remaining = [a - b for a, b in zip((14 - sum(view.knights), 2, 2, 2, 5), view.dev_cards)]
    actions = [r for r in (1, 2, 3) for _ in range(remaining[r])]
    used = sum(remaining) - view.deck_size - sum(view.dev_counts[i] for i in others)
    if view.phase == Phase.FREE_ROAD:
        actions.remove(1)
        used -= 1
    rng.shuffle(actions)
    deck = actions[used:] + [0] * remaining[0]
    # No opponent could already have won on their previous turn. A newly
    # acquired off-turn longest road is the one possible exception.
    caps = {i: min(view.dev_counts[i], max(0, 9 - view.visible_vp[i])) for i in others}
    if sum(caps.values()) + view.deck_size < remaining[4]:
        holder = view.longest_road
        if holder in caps and holder != view.turn_player:
            caps[holder] = min(view.dev_counts[holder], 11 - view.visible_vp[holder])
    # Sample hidden points without replacement, skipping ineligible slots.
    slots = [i for i in others for _ in range(view.dev_counts[i])] + [-1] * view.deck_size
    rng.shuffle(slots)
    points = remaining[4]
    deck_points = 0
    for i in slots:
        if not points:
            break
        if i == -1:
            deck_points += 1
        elif s.dev_cards[i][4] < caps[i]:
            s.dev_cards[i][4] += 1
        else:
            continue
        points -= 1
    rng.shuffle(deck)
    for i in others:
        for _ in range(view.dev_counts[i] - s.dev_cards[i][4]):
            s.dev_cards[i][deck.pop()] += 1
    deck.extend([4] * deck_points)
    rng.shuffle(deck)
    s.dev_deck = deck
    return Game(s, like=like)


def _income(view: PublicView, vertex: int) -> tuple[int, ...]:
    return _pips(view.board, vertex)


def _pips(board: Board, vertex: int) -> tuple[int, ...]:
    pips = [0] * 5
    for tile in board.vertex_tiles[vertex]:
        r = board.resources[tile]
        if r >= 0:
            pips[r] += 6 - abs(7 - board.numbers[tile])
    return tuple(pips)


def _pair(view: PublicView, a: int, b: int) -> float:
    """Value a complementary pair, including the starting hand from b."""
    left, right = _income(view, a), _income(view, b)
    ports = (view.board.vertex_harbor[a], view.board.vertex_harbor[b])
    score = 0.
    for r, (x, y) in enumerate(zip(left, right)):
        total = x + y
        weight = (0.78, 0.78, 1.05, 1.45, 1.55)[r]
        score += weight * (min(5, total) + 0.45 * max(0, total - 5))
        if r in ports:
            score += max(0, total - 2) * 0.65
        if y:
            score += weight * 0.5
    return score + 1.8 * (5 in ports)


class SearchBot:
    name = "search"

    def __init__(self, checkpoint: str | Path | Weights, config: SearchConfig | None = None,
                 *, seed: int | None = None):
        values = None
        if isinstance(checkpoint, dict):
            self.weights = checkpoint
        else:
            from .model import load_model
            model = load_model(checkpoint)
            self.weights, values = model.networks()
            config = config or model.search
        config = config or SearchConfig()
        self.config = replace(config, seed=seed) if seed is not None else config
        self.joint = self.config if isinstance(self.config, JointSearch) else None
        self.fast = HeuristicBot()
        self.rollout_steps = self.config.rollout_steps
        # Experiments may rank main-phase moves with other weights. Values always use self.weights.
        self.main_policy: Weights | None = None
        # Judges where opening forecasts end, if not self.weights. The draft inside a forecast keeps self.weights.
        self.forecast_values: Weights | None = None
        self.leaves: Leaves | None = None  # a faster way to judge whole turns; can change the last bits
        self.ranker: Callable[[np.ndarray], np.ndarray] | None = None  # picks which ends of turns are worth judging
        self.opener: SearchBot | None = None
        self.drafts: Drafts | None = None  # what forecasts of the current board remember
        if values is not None:
            self.use_values(values)

    def use_values(self, values: Weights) -> None:
        """Judge positions with a second network. It learned only from play after the opening, so the opening,
        like the ranking of main-phase moves, stays with the first. ``JudgedOpeningSearch`` lets the second judge where
        opening forecasts end, which is after the opening."""
        self.opener = SearchBot(self.weights, self.config)
        if isinstance(self.config, JudgedOpeningSearch):
            self.opener.forecast_values = values
        if isinstance(self.config, DraftOpeningSearch):
            from .next63 import DraftOpener
            self.opener = DraftOpener(self.opener, np.asarray(self.config.draft_coefficients))
        self.weights, self.main_policy = values, self.weights

    def _opening(self, view: PublicView, moves: Sequence[int], rng: Random,
                 prior: dict[int, float]) -> int:
        p = view.player
        if self.config.forecast or self.config.balanced_opening:
            from .forecast import forecast
            return forecast(self, view, moves, rng, prior)
        if self.config.draft or self.config.economy or self.config.connect:
            from .draft import opening
            return opening(view, moves, prior, economy=self.config.economy,
                           connect=self.config.connect)
        if view.setup_index >= 4:
            first = view.owners.index(p)
            return max(moves, key=lambda i: _pair(view, first, i - 77) + prior[i])
        # Solve the two placements jointly. Opponents follow the baseline
        # between our picks. Roads cannot change eligible setup vertices.
        def score(i: int) -> float:
            sim = determinize(view, rng)
            sim.step(i)
            while sim.current_player != p or sim.state.phase != Phase.SETUP_SETTLEMENT:
                legal = sim.legal_actions()
                sim.step(legal[0] if sim.state.phase == Phase.SETUP_ROAD
                         else self.fast.act(sim, legal))
            return max(_pair(view, i - 77, j - 77) for j in sim.legal_actions()) + prior[i]

        return max(moves, key=score)

    def _advance(self, sim: Game, p: int, end: int, dice: Random | None = None) -> None:
        s = sim.state
        quick = not self.rollout_steps and type(self.fast) is HeuristicBot and not s.player_trades
        while not sim.is_over:
            if quick and s.phase > Phase.SETUP_ROAD:
                from .fast_rollout import advance
                advance(sim, self.fast, p, end, dice)
                return
            if s.turn >= end and s.turn_player == p and s.phase == Phase.MAIN:
                return
            moves = sim.legal_actions()
            if self.rollout_steps and len(moves) > 1:
                from .endgame import rollout_line
                view = s.public_view(sim.current_player)
                line = rollout_line(view, moves, self.rollout_steps)
                action = line[0] if line else self.fast.choose(view, moves)
            else:
                action = self.fast.act(sim, moves)
            if dice is not None and action == 0:
                # Steals may consume a different number of random bits in each
                # branch. Keep the nth roll paired even after such divergence.
                s.rng, dice = dice, s.rng
                sim.step(action)
                s.rng, dice = dice, s.rng
            else:
                sim.step(action)

    def act(self, game: Game, legal_actions: Sequence[int]) -> int:
        if not len(legal_actions) or game.state.num_players != 4:
            raise ValueError("Expected a nonterminal four-player decision")
        if len(legal_actions) == 1:
            return int(legal_actions[0])
        p = game.current_player
        view = game.state.public_view(p)
        if self.opener and view.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
            return self.opener.act(game, legal_actions)
        moves = list(map(int, legal_actions))
        choice = self._usual(view, moves)
        if isinstance(self.config, SideSearch) and view.phase in (Phase.ROBBER, Phase.DISCARD):
            from .side_moves import improve
            return improve(self, view, moves, choice)
        return choice

    def _usual(self, view: PublicView, moves: list[int]) -> int:
        """The choice before robber targets and discards are compared by rollouts."""
        p = view.player
        if self.config.endgame:
            from .endgame import tactic
            choice = tactic(view, moves, defend=self.config.endgame != "finish_only",
                            defense_vp=self.joint.defense_vp if self.joint else 8)
            if choice is not None:
                return choice
        if self.config.worlds:
            from .tree import plan
            return plan(self, view, moves).action
        if self.config.draft and view.phase == Phase.ROBBER:
            from .tree import _robber
            choice = _robber(view, moves)
            if self.joint and self.joint.tile:
                return redirect(view, moves, choice, "tile")
            if self.config.endgame in MODES:
                return redirect(view, moves, choice, self.config.endgame)
            return choice
        route, award = None, False
        if (self.config.routes or self.config.connect) and any(5 <= i < 77 for i in moves):
            from .routes import connection, extension
            route, award = (connection if self.config.connect else extension)(view, moves)
            if view.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD):
                return route
        if view.phase in (Phase.SETUP_ROAD, Phase.FREE_ROAD, Phase.ROBBER):
            return self.fast.choose(view, moves)
        cfg = self.config
        rng = Random(cfg.seed + 100 * view.turn + view.setup_index * 4 + p)
        order = TO_ENGINE[p]
        mask = np.zeros(len(order), dtype=bool)
        mask[moves] = True
        ranker = self.main_policy if self.main_policy and view.phase == Phase.MAIN else self.weights
        logits, _ = predict(ranker, encode(view).flat()[None], mask[order][None])
        if self.joint and self.joint.temperature != 1:
            logits /= self.joint.temperature
        prob = np.exp(logits[0] - logits.max())
        prior = dict(zip(order, (prob / prob.sum()).tolist()))
        if view.phase == Phase.SETUP_SETTLEMENT:
            return self._opening(view, moves, rng, prior)
        ranked = sorted(moves, key=prior.__getitem__, reverse=True)
        if view.phase == Phase.DISCARD:
            return ranked[0]
        candidates = ranked[:cfg.top_k]
        baseline = self.fast.choose(view, moves)
        if route is not None and (5 <= baseline < 77 or award):
            baseline = route
        if baseline not in candidates:
            candidates.append(baseline)
        if cfg.connect and route is not None and route not in candidates:
            candidates.append(route)
        if view.my_vp >= 8:
            # Never prune an immediate deterministic win (including awards).
            world = determinize(view, rng)
            for i in moves:
                if i == 3 or 5 <= i < 185:
                    trial = world.clone()
                    trial.step(i)
                    if trial.winner == p:
                        return i
        scores = np.array([cfg.prior * (prior[i] + 0.5 * (i == baseline)) for i in candidates])
        if route in candidates:
            scores[candidates.index(route)] += .18 if award else .055 if baseline == route else 0.
            if cfg.connect:
                # Prefer extending a useful trail to an arbitrary road, without
                # forcing a purchase instead of saving for a settlement.
                for j, move in enumerate(candidates):
                    if 5 <= move < 77 and move != route:
                        scores[j] -= .14
        if cfg.adaptive:
            from .adaptive import race
            choice = race(self, view, candidates, scores, rng)
            if choice == A.ROLL and cfg.endgame in MODES:
                return redirect(view, moves, choice, cfg.endgame)
            if isinstance(cfg, TurnSearch) and view.phase == Phase.MAIN:
                from .turn_plans import improve
                return improve(self, view, choice, rng)
            return choice
        leaves, indices = [], []
        for _ in range(cfg.samples):
            world = determinize(view, rng)
            for j, i in enumerate(candidates):
                sim = world.clone()
                sim.step(i)
                self._advance(sim, p, view.turn + 4 * cfg.rounds)
                if sim.is_over:
                    scores[j] += (sim.winner == p) / cfg.samples
                else:
                    leaves.append(encode(sim.state.public_view(p)).flat())
                    indices.append(j)
        if leaves:
            _, values = predict(self.weights, np.stack(leaves), np.ones((len(leaves), len(order)), bool))
            np.add.at(scores, indices, values / cfg.samples)
        return candidates[int(scores.argmax())]

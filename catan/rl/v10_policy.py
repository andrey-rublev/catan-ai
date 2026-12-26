"""Released policies and champion-relative v8 probes in spawned workers."""
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from unittest.mock import patch

from . import portable, v8_play
from .search import JointSearch, OpeningSearch, SearchConfig, TurnSearch
from .trader_install_config import PLAN_BOUNDS, TRADE_BOUNDS
from .trading import TradeBot
from .v8_play import board as play_board
from .v8_policy import PLAN, SCALES, TRADE, Scale, parameters
from .v8_spsa import NAMES

PLANNER = SearchConfig(samples=5, draft=True, adaptive=True, forecast=True,
                       balanced_opening=True, endgame=True)
BOUNDS = TRADE_BOUNDS | PLAN_BOUNDS
JOINT = {f.name for f in fields(JointSearch)}
# How far a whole turn must lead before it replaces the usual choice. Only champions with turn plans have it.
LEADS = {"plan_lead": Scale(.01, .005)}
BOUNDS |= {k: (s.decode(-2), s.decode(2)) for k, s in LEADS.items()}


def active(search: SearchConfig) -> tuple[str, ...]:
    """The settings to tune. With turn plans, plan_lead replaces prior, whose low values cost time they do not have."""
    if isinstance(search, TurnSearch):
        return tuple("plan_lead" if k == "prior" else k for k in NAMES[:10])
    return NAMES[:10]


@dataclass(frozen=True)
class Champion:
    name: str
    weights: Path
    search: SearchConfig
    center: dict

    @classmethod
    def export(cls, source: Path, weights: Path) -> "Champion":
        portable.export(source, weights)
        model = portable.PortableModel(weights)
        center = parameters({})
        if model.trade_search == "tuned":
            center.update({k: model.trade_settings[k] for k in TRADE})
            center.update({k: getattr(model.search, k) for k in PLAN})
            expected = planner(center, model.search)
        elif model.trade_search == "selective":
            expected = planner(center, model.search) if isinstance(model.search, TurnSearch) else PLANNER
        else:
            raise ValueError("Expected a selective or tuned trader")
        if model.search != expected:
            raise ValueError("Unsupported champion planner")
        if isinstance(model.search, TurnSearch):
            center.update({k: getattr(model.search, k) for k in LEADS})
        return cls(source.parent.name or source.stem, weights, model.search, center)

    def decode(self, point: dict) -> dict:
        values = self.center.copy()
        for key, offset in point.items():
            if offset != 0:
                low, high = BOUNDS[key]
                value = replace((SCALES | LEADS)[key], center=values[key]).decode(offset)
                values[key] = min(high, max(low, value))
        return values


def planner(values: dict, champion: SearchConfig) -> JointSearch:
    """Tuned values on the stock planner. A champion's whole-turn search keeps its released budget,
    and its released openings, which are not tuned."""
    tuned = asdict(PLANNER) | {k: values[k] for k in PLAN}
    if isinstance(champion, TurnSearch):
        kept = {f.name for f in fields(champion)} - JOINT
        if isinstance(champion, OpeningSearch):
            kept |= {"balanced_opening", "finalists"}
        released = {k: getattr(champion, k) for k in kept}
        return type(champion)(**tuned | released | {k: values[k] for k in LEADS if k in values})
    return JointSearch(**tuned)


def settings(values: dict) -> dict:
    return {"version": 1, **{k: values[k] for k in TRADE}}


def build(player: Champion, point: dict | None) -> TradeBot:
    if point is None:
        return portable.PortableBot(player.weights).trader
    values = player.decode(point)
    model = portable.PortableModel(player.weights)
    weights, judge = model.networks()
    return TradeBot(weights, planner(values, player.search), trade_search="tuned", trade_settings=settings(values),
                    values=judge)


# As in release_gate, bind the constructor inside each spawned process.
def board(player: Champion, seed: int, point: dict | None, opponent: dict | None,
          heuristic: bool) -> list[int | None]:
    with patch.object(v8_play, "build", build):
        return play_board(player, seed, point, opponent, heuristic)


def timing(player: Champion, point: dict, seed: int, games: int) -> dict:
    with patch.object(v8_play, "build", build):
        return v8_play.timing(player, point, seed, games)

"""Stable policy vocabulary. Follow-up choices reuse placement actions."""
from enum import IntEnum
from operator import index
from typing import NamedTuple


class ActionType(IntEnum):
    ROLL = 0
    END_TURN = 1
    BUY_DEV = 2
    PLAY_KNIGHT = 3
    PLAY_ROAD_BUILDING = 4
    BUILD_ROAD = 5
    BUILD_SETTLEMENT = 6
    BUILD_CITY = 7
    DISCARD = 8
    PLAY_MONOPOLY = 9
    PLAY_YEAR_OF_PLENTY = 10
    TRADE = 11
    MOVE_ROBBER = 12
    OFFER = 13
    DECLINE = 14
    ACCEPT = 15
    CANCEL = 16
    CONFIRM = 17


class Action(NamedTuple):
    kind: ActionType
    a: int = -1
    b: int = -1


K = ActionType
ROLL, END_TURN, BUY_DEV, KNIGHT, ROAD_BUILDING = range(5)
ROAD = 5
SETTLEMENT = ROAD + 72
CITY = SETTLEMENT + 54
DISCARD = CITY + 54
MONOPOLY = DISCARD + 5
PLENTY = MONOPOLY + 5
TRADE = PLENTY + 15
ROBBER = TRADE + 20
SINGLE_PLENTY = ROBBER + 19 * 5

ACTIONS = (
    *(Action(K(i)) for i in range(5)),
    *(Action(K.BUILD_ROAD, i) for i in range(72)),
    *(Action(K.BUILD_SETTLEMENT, i) for i in range(54)),
    *(Action(K.BUILD_CITY, i) for i in range(54)),
    *(Action(K.DISCARD, i) for i in range(5)),
    *(Action(K.PLAY_MONOPOLY, i) for i in range(5)),
    *(Action(K.PLAY_YEAR_OF_PLENTY, i, j) for i in range(5) for j in range(i, 5)),
    *(Action(K.TRADE, i, j) for i in range(5) for j in range(5) if i != j),
    *(Action(K.MOVE_ROBBER, t, p) for t in range(19) for p in range(-1, 4)),
    *(Action(K.PLAY_YEAR_OF_PLENTY, i) for i in range(5)),
)
ACTION_SPACE_SIZE = len(ACTIONS)
_INDICES = {action: i for i, action in enumerate(ACTIONS)}

# Preserve the legacy policy width and its invalid sentinel (330).
# Bundle r is one card of type r, r + 5 is a pair of that type.
OFFER = ACTION_SPACE_SIZE + 1
_PLAYER_ACTIONS = (
    *(Action(K.OFFER, a, b) for a in range(10) for b in range(10) if a % 5 != b % 5),
    Action(K.DECLINE), Action(K.ACCEPT), Action(K.CANCEL),
    *(Action(K.CONFIRM, p) for p in range(4)),
)
_INDICES.update((action, i) for i, action in enumerate(_PLAYER_ACTIONS, OFFER))
DECLINE = _INDICES[Action(K.DECLINE)]
ACCEPT, CANCEL, CONFIRM = DECLINE + 1, DECLINE + 2, DECLINE + 3
TRADE_ACTION_SPACE_SIZE = OFFER + len(_PLAYER_ACTIONS)
MAX_OFFERS = 3

# Larger islands have more roads, corners and tiles. Their actions follow all the others, so every action of the standard
# island keeps its number. ROADS[e], SETTLEMENTS[v] and CITIES[v] give the action for any island, as does robber_id.
_MORE = (
    *(Action(K.BUILD_ROAD, i) for i in range(72, 240)),
    *(Action(K.BUILD_SETTLEMENT, i) for i in range(54, 160)),
    *(Action(K.BUILD_CITY, i) for i in range(54, 160)),
    *(Action(K.MOVE_ROBBER, t, p) for t in range(19, 64) for p in range(-1, 4)),
)
_INDICES.update((action, i) for i, action in enumerate(_MORE, TRADE_ACTION_SPACE_SIZE))
MAP_ACTION_SPACE_SIZE = TRADE_ACTION_SPACE_SIZE + len(_MORE)
ROADS = tuple(_INDICES[Action(K.BUILD_ROAD, i)] for i in range(240))
SETTLEMENTS = tuple(_INDICES[Action(K.BUILD_SETTLEMENT, i)] for i in range(160))
CITIES = tuple(_INDICES[Action(K.BUILD_CITY, i)] for i in range(160))
# The first action of each kind, which stands for all of them when a move is carried out.
_FIRST = {K.BUILD_ROAD: ROAD, K.BUILD_SETTLEMENT: SETTLEMENT, K.BUILD_CITY: CITY, K.MOVE_ROBBER: ROBBER}
MORE = {i: (_FIRST[action.kind], action.a, action.b) for i, action in enumerate(_MORE, TRADE_ACTION_SPACE_SIZE)}


def robber_id(tile: int, victim: int = -1) -> int:
    return _INDICES[Action(K.MOVE_ROBBER, tile, victim)]


def bundle(code: int) -> tuple[int, int]:
    """Return resource index and quantity."""
    return code % 5, 1 + code // 5


def encode(action: Action) -> int:
    try:
        return _INDICES[action]
    except KeyError:
        raise ValueError(f"Unknown action {action!r}") from None


def decode(action_int: int) -> Action:
    i = index(action_int)
    if OFFER <= i < TRADE_ACTION_SPACE_SIZE:
        return _PLAYER_ACTIONS[i - OFFER]
    if TRADE_ACTION_SPACE_SIZE <= i < MAP_ACTION_SPACE_SIZE:
        return _MORE[i - TRADE_ACTION_SPACE_SIZE]
    if not 0 <= i < ACTION_SPACE_SIZE:
        raise ValueError(f"Invalid action index {i}")
    return ACTIONS[i]

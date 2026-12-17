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


def encode(action: Action) -> int:
    try:
        return _INDICES[action]
    except KeyError:
        raise ValueError(f"Unknown action {action!r}") from None


def decode(action_int: int) -> Action:
    i = index(action_int)
    if not 0 <= i < ACTION_SPACE_SIZE:
        raise ValueError(f"Invalid action index {i}")
    return ACTIONS[i]

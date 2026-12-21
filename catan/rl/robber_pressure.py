"""Public robber and knight tie breaks for the adaptive champion."""
from typing import Literal, get_args

from catan.engine import Phase, PublicView, actions as A

PressureMode = Literal["tile", "unblock", "victim", "tile_unblock", "pressure"]
MODES = get_args(PressureMode)


def redirect(view: PublicView, moves: list[int], choice: int, mode: PressureMode) -> int:
    """Called only after root tactics have declined to override the planner."""
    board, p = view.board, view.player

    def safe(tile: int) -> bool:
        return all(view.owners[v] != p for v in board.tile_vertices[tile])

    if view.phase == Phase.PRE_ROLL:
        if (mode in ("unblock", "tile_unblock", "pressure") and choice == A.ROLL
                and A.KNIGHT in moves and not safe(view.robber)):
            return A.KNIGHT
        return choice
    if view.phase != Phase.ROBBER or mode == "unblock":
        return choice

    safe_thefts = [m for m in moves if A.decode(m).b >= 0 and safe(A.decode(m).a)]
    if not safe_thefts:
        return choice
    victim = A.decode(choice).b
    if mode in ("victim", "pressure"):
        leader = max(view.visible_vp[A.decode(m).b] for m in safe_thefts)
        if victim < 0 or view.visible_vp[victim] < leader:
            from .tree import _robber
            choice = _robber(view, [m for m in safe_thefts
                                    if view.visible_vp[A.decode(m).b] == leader])
            victim = A.decode(choice).b
    if mode == "victim" or victim < 0:
        return choice

    def production(move: int) -> int:
        tile = A.decode(move).a
        pips = 6 - abs(7 - board.numbers[tile])
        return pips * sum(view.buildings[v] for v in board.tile_vertices[tile])

    # Keep the original resource and opponent weighting on equal denial.
    return max([choice, *(m for m in safe_thefts if A.decode(m).b == victim)], key=production)

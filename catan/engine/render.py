"""Compact debugging view with public information only."""
from .state import PublicView, State


def ascii(state: State | PublicView) -> str:
    s = state
    lines = [f"Turn {s.turn}  P{s.current_player}  {s.phase.name}  dice={s.dice_roll}"]
    for y in range(-6, 7, 3):
        row = []
        for t, (_, ty) in enumerate(s.board.tile_xy):
            if ty == y:
                marker = "*" if s.robber == t else " "
                resource = "WBSGOD"[s.board.resources[t]]
                row.append(f"{t:02}{resource}{s.board.numbers[t]:02}{marker}")
        lines.append(" " * (abs(y) // 3 * 4) + "  ".join(row))
    for p in range(s.num_players):
        buildings = " ".join(f"{'SC'[s.buildings[v]-1]}{v}" for v, q in enumerate(s.owners) if q == p)
        roads = " ".join(str(e) for e, q in enumerate(s.roads) if q == p)
        lines.append(f"P{p}  {buildings}  roads [{roads}]  knights={s.knights[p]}")
    lines.append(f"Longest road={s.longest_road}  largest army={s.largest_army}  winner={s.winner}")
    return "\n".join(lines)

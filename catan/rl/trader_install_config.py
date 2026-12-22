"""Shared release order and optional negotiation metadata. No torch dependency."""

# The first entry is the automatic four-seat Hard AI.
HARD_ORDER = ("v6a-trader", "v3a-trader", "v6a", "v3a-combined", "v3a-search2", "v3a-plus", "v3a")


def trade_mode(value: object, *, learned: bool = False, planner: bool = True) -> str | None:
    if value is None:
        return None
    from .trade_search import POLICIES

    if not isinstance(value, str) or value not in POLICIES:
        raise ValueError("Unknown trade_search policy")
    if learned or not planner:
        raise ValueError("trade_search requires a legacy policy with a planner")
    return value

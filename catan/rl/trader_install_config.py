"""Shared release order and optional negotiation metadata. No torch dependency."""

# The first entry is the automatic four-seat Hard AI.
HARD_ORDER = ("v12a-taught", "v11a-offers", "v11a-both", "v11a-turns", "v7a-turns", "v7a-trader", "v6a-trader", "v3a-trader", "v6a",
              "v3a-combined", "v3a-search2", "v3a-plus", "v3a")

# Decoded v8 endpoints. Integer endpoints denote integer-only settings.
TRADE_BOUNDS = {
    "margin": (-.006, .03), "risk": (.01, 1.09), "danger": (0., .3),
    "allowance": (-.006, .042), "partner": (0., .7), "deficit": (0., .008),
    "worlds": (4, 8), "limit": (6, 10), "floor": (0., .7), "retry": (0., 1.),
    "income": (-.1, .3), "dev": (1., 9.), "road": (0., 4.),
}
PLAN_BOUNDS = {
    "prior": (.01, .15), "temperature": (.4, 1.6), "close_gap": (.005, .085),
    "draft_weight": (0., .016), "defense_vp": (6, 10),
}


def _check(values: dict, bounds: dict, name: str) -> None:
    for key, (low, high) in bounds.items():
        value = values.get(key)
        if (type(value) not in (int, float) or (type(low) is int and type(value) is not int)
                or not low <= value <= high):
            kind = "integer" if type(low) is int else "number"
            raise ValueError(f"{name}.{key} must be a finite {kind} in [{low}, {high}]")


def trade_settings(data: dict) -> dict | None:
    settings = data.get("trade_settings")
    if data.get("trade_search") in ("offers2", "offers3") and "trade_settings" in data:
        # Version 2: a searching trader only changes from how many points on it leaves a player out.
        if not isinstance(settings, dict) or settings.keys() != {"version", "limit"} or type(settings["version"]) is not int or settings["version"] != 2:
            raise ValueError("Offer search only takes trade_settings version 2 with a limit")
        _check(settings, {"limit": TRADE_BOUNDS["limit"]}, "trade_settings")
        return settings
    if data.get("trade_search") != "tuned":
        if "trade_settings" in data:
            raise ValueError("trade_settings requires trade_search='tuned', 'offers2' or 'offers3'")
        return None
    if not isinstance(settings, dict) or settings.keys() != TRADE_BOUNDS.keys() | {"version"}:
        raise ValueError("Missing or unexpected trade_settings keys")
    if type(settings["version"]) is not int or settings["version"] != 1:
        raise ValueError("Unknown trade_settings version")
    _check(settings, TRADE_BOUNDS, "trade_settings")
    search = data.get("search")
    if not isinstance(search, dict) or search.get("joint") is not True:
        raise ValueError("Tuned trade_settings requires joint search")
    _check(search, PLAN_BOUNDS, "search")
    return settings


def trade_mode(value: object, *, learned: bool = False, planner: bool = True) -> str | None:
    if value is None:
        return None
    from .trade_search import POLICIES

    if not isinstance(value, str) or (value not in POLICIES and value not in ("tuned", "offers", "offers2", "offers3")):
        raise ValueError("Unknown trade_search policy")
    if learned or not planner:
        raise ValueError("trade_search requires a legacy policy with a planner")
    return value

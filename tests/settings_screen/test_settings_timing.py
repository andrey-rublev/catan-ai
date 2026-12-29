"""The speed check of the settings that won: which versions it compares, and when one is too slow."""
from tools import settings_screen as S
from tools import settings_timing as T

NAMES = list(S.KNOBS)


def test_versions_leave_out_only_the_slow_winners():
    levels = list(S.TODAY)
    for name in ("policy.limit", *T.SLOW):
        levels[NAMES.index(name)] = len(S.KNOBS[name]) - 1
    arms = T.arms(levels)
    changed = {arm: {n for n, a, b in zip(NAMES, row, S.TODAY) if a != b} for arm, row in arms.items()}
    assert changed == {"today": set(), "all": {"policy.limit", *T.SLOW}, "without width": {"policy.limit", "search.rounds"},
                       "without search.rounds": {"policy.limit", "width"}, "without both": {"policy.limit"}}


def test_the_slower_kind_of_decision_decides():
    rows = T.summary({"today": dict(trade=[10.] * 9, build=[20.] * 9), "all": dict(trade=[20.] * 9, build=[20.] * 9),
                      "without both": dict(trade=[10.] * 9, build=[30.] * 9)})
    assert (rows["today"]["times_today"], rows["all"]["times_today"], rows["without both"]["times_today"]) == (1., 2., 1.5)
    assert [row["fast_enough"] for row in rows.values()] == [True, False, True]

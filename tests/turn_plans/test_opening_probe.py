from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from turn_plan_match import BASE, ROOT, build

if not (ROOT / "checkpoints" / BASE / "hard.npz").exists():
    pytest.skip("Needs the Hard AI", allow_module_level=True)

from catan.rl.search import OpeningSearch, SearchBot, load_config
import opening_probe as probe


@pytest.mark.parametrize("name", probe.ARMS)
def test_probe_plays_the_released_search(name):
    hard = build("fast").planner
    config = replace(hard.config, balanced_opening="rival_blend")
    if name == "deep":
        frozen = json.loads((ROOT / "docs" / "openings.json").read_text())
        config = OpeningSearch(**(asdict(hard.config) | frozen))
        assert load_config(asdict(config)) == config
    released = SearchBot(hard.weights, config)
    seen = []

    class Both(probe.Opener):
        arm = probe.ARMS[name]

        def _opening(self, view, moves, rng, prior):
            state = rng.getstate()
            mine = super()._opening(view, moves, rng, prior)
            rng.setstate(state)
            seen.append((view.setup_index, mine == released._opening(view, moves, rng, prior)))
            return mine

    for seat in (0, 2, 3):
        probe.draft(2_519_100_000_000, seat, Both(hard))
    assert sorted(i for i, _ in seen) == [0, 2, 3, 4, 5, 7] and all(same for _, same in seen)


def test_report_counts_only_changed_results():
    rows = [dict(arm="blend", seat=s, changed=s < 2, won=s == 0, usual=False, slowest=1.) for s in range(4)]
    got = probe.report([dict(seed=1, rows=rows), dict(seed=2, rows=[r | dict(won=False) for r in rows])], ["blend"])["blend"]
    assert (got["games"], got["changed"], got["better"], got["worse"], got["gain_per_100"]) == (8, 4, 1, 0, 12.5)

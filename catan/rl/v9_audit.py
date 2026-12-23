"""Value-only objective, paired comparisons on fixed champion trajectories."""
from dataclasses import asdict
from unittest.mock import patch

import numpy as np

from catan.engine import Game, actions as A
from . import trade_search_value
from .league import Player, export
from .trading import room_moves
from .train import save, worker_pool
from .v7 import save_json
from .v8_policy import SOURCE, build
from .v9_probe import BOOT, HELD, OUT, REFIT, TRAINING, kind

MODELS = ("champion", "head", "full")


def data(seed: int) -> dict:
    with np.load(OUT / f"{seed}.npz") as d:
        return dict(d)


def fits() -> list:
    import torch
    from .model import load_model

    torch.set_num_threads(4)
    games = [data(s) for s in TRAINING]
    x = torch.from_numpy(np.concatenate([g["obs"] for g in games]))
    y = torch.from_numpy(np.concatenate([g["win"] for g in games])).float()
    del games
    mask = torch.ones(A.ACTION_SPACE_SIZE, dtype=torch.bool)
    models = [load_model(SOURCE)]
    for name in MODELS[1:]:
        model = load_model(SOURCE)
        if name == "head":
            model.requires_grad_(False).value.requires_grad_(True)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4 if name == "head" else 1e-5)
        torch.manual_seed(REFIT)
        for ids in torch.randperm(len(x)).split(1024):
            _, v = model(x[ids], mask)
            loss = (v-y[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        save(dict(model=model.state_dict(), hidden=model.hidden, arch=model.arch,
                  search=asdict(model.search), trade_search=model.trade_search), OUT / f"{name}.pt")
        models.append(model)
        print(name, len(x), flush=True)
    return models


def counts(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Sufficient statistics per game for Brier score and ten-bin ECE.
    bins = np.minimum((10*pred).astype(int), 9)
    return np.r_[len(y), y.sum(), pred.sum(), ((pred-y)**2).sum(),
                 np.bincount(bins, pred-y, minlength=10)]


def report(rows: list[dict]) -> dict:
    weights = np.random.default_rng(BOOT).multinomial(len(rows), [1/len(rows)]*len(rows), 2000)
    result = {}
    for key in rows[0]:
        a = np.stack([r[key] for r in rows])
        sums = np.concatenate([a.sum(0, keepdims=True), (weights @ a.reshape(len(a), -1))
                               .reshape(len(weights), *a.shape[1:])])
        n, win, pred, error = sums[:, :, :4].transpose(2, 0, 1)
        mse = error/n
        ece = abs(sums[:, :, 4:]).sum(2)/n
        result[key] = dict(n=int(n[0, 0]), observed=win[0, 0]/n[0, 0])
        for i, name in enumerate(MODELS):
            metrics = dict(mse=mse[:, i], ece=ece[:, i], predicted=pred[:, i]/n[:, i],
                           delta=mse[:, i]-mse[:, 0], delta_ece=ece[:, i]-ece[:, 0])
            result[key][name] = {k: [v[0], *np.percentile(v[1:], [2.5, 97.5])]
                                 for k, v in metrics.items()}
    return result


def measure(models: list) -> dict:
    import torch
    rows = []
    with torch.no_grad():
        for seed in HELD:
            d = data(seed)
            x = torch.from_numpy(d["obs"])
            mask = torch.ones(A.ACTION_SPACE_SIZE, dtype=torch.bool)
            values = [model(x, mask)[1].numpy() for model in models]
            groups = {k: d["kind"] == k for k in ("ordinary", "offer", "reply", "confirm")}
            groups.update(all=np.ones(len(x), bool), pending=groups["reply"] | groups["confirm"],
                          queried=d["queried"], proposed=d["actions"] >= A.OFFER)
            groups["proposed"] &= groups["offer"]
            rows.append({k: np.stack([counts(v[g], d["win"][g]) for v in values])
                         for k, g in groups.items()})
    return report(rows)


def forecasts(bots: list, game: Game, moves: list[int], action: int) -> np.ndarray:
    """Read the actor column of paired() on the champion's chosen branch.

    Terminal simulations have no network call. The projection assumes an
    acceptance executes, even though the offer owner can still cancel.
    """
    planner = bots[0].planner
    advance, predict = planner._advance, trade_search_value.predict
    view = game.state.public_view(game.current_player)
    partners = view.accepted if view.player == view.turn_player else (view.turn_player,)
    width = 1 + len(partners)
    branch = int(action == A.ACCEPT)
    if action >= A.CONFIRM:
        branch = 1 + partners.index(action-A.CONFIRM)
    terminal, leaves = [], []

    def record(sim, p, end, dice):
        advance(sim, p, end, dice)
        terminal.append(float(sim.winner == p) if sim.is_over else np.nan)

    def observe(weights, x, mask):
        original = predict(weights, x, mask)
        leaves.extend([original[1], *(predict(b.weights, x, mask)[1] for b in bots[1:])])
        return original

    with patch.object(planner, "_advance", record), patch.object(trade_search_value, "predict", observe):
        assert bots[0].act(game, moves) == action
    scores = np.tile(terminal, (len(bots), 1))
    if leaves:
        scores[:, np.isnan(scores[0])] = np.asarray(leaves)[:, ::width]
    return scores[:, branch::width].mean(1)


def flips(players: list[Player], seed: int) -> tuple[dict, dict]:
    d = data(seed)
    bots = [build(p, None) for p in players]
    game = Game.new(seed=seed, player_trades=True)
    i = 0
    changes = {k: np.zeros(3, int) for k in ("offer", "reply", "confirm", "build")}
    branch = {"reply": [], "confirm": []}
    while not game.is_over:
        moves = room_moves(game)
        if len(moves) == 1:
            game.step(moves[0])
            continue
        a = int(d["actions"][i])
        k = kind(game, moves)
        other = [b.act(game, moves) for b in bots[1:]]
        if d["queried"][i]:
            branch[k].append([*forecasts(bots, game, moves, a), d["win"][i]])
        if k != "ordinary":
            # Two ordinary fallbacks count as the same decision not to propose.
            choices = [max(A.OFFER-1, b) for b in [a, *other]]
            changes[k] += [1, *(b != choices[0] for b in choices[1:])]
        if k in ("offer", "ordinary") and a < A.OFFER:
            changes["build"] += [1, *(b != a for b in other)]
        game.step(a)
        i += 1
    assert i == len(d["actions"])
    rows = {}
    for key, samples in branch.items():
        p = np.asarray(samples).reshape(-1, 4)
        rows[key] = np.stack([counts(v, p[:, 3]) for v in p[:, :3].T])
    return changes, rows


def main() -> None:
    models = fits()
    result = dict(roots=measure(models))
    save_json(result, OUT / "audit.json")
    print(result["roots"]["all"], flush=True)
    players = [export(SOURCE, OUT / "audit.npz")]
    for name in MODELS[1:]:
        players.append(export(OUT / f"{name}.pt", OUT / f"{name}.npz"))
    with worker_pool(6) as pool:
        jobs = [pool.submit(flips, players, seed) for seed in HELD[:36]]
        changes, samples = zip(*(job.result() for job in jobs))
    result["changes"] = {k: sum(r[k] for r in changes).tolist() for k in changes[0]}
    result["forecasts"] = report(samples)
    save_json(result, OUT / "audit.json")
    print(result["changes"])


if __name__ == "__main__":
    main()

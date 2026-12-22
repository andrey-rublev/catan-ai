"""Six-worker trades-on audit. Each worker plays all rotations of a board."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from .evaluate import wilson
from .league import Player, export
from .search import SearchBot
from .trade_search import POLICIES
from .trade_search_baseline import ROOT, SOURCE
from .trading import TradeBot, room_moves
from .train import worker_pool

SCREEN = 9_800_000_000
CONFIRM = 9_850_000_000
BOARDS = 600
DEST = Path("checkpoints/v3a-trader")


def hashes() -> dict[str, str]:
    files = [SOURCE, *(Path(__file__).with_name(name + ".py") for name in
                       ("trading", "trade_search", "trade_search_value", "search"))]
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in files}


class SharedPlanner(SearchBot):
    """Reuse identical deterministic builds within a board, including setup."""

    def __init__(self, bot: SearchBot):
        super().__init__(bot.weights, bot.config)
        self.cache = {}

    def act(self, game: Game, legal_actions: list[int]) -> int:
        if len(legal_actions) == 1:
            return legal_actions[0]
        key = game.state.public_view(game.current_player), tuple(legal_actions)
        if key not in self.cache:
            self.cache[key] = super().act(game, legal_actions)
        return self.cache[key]


def board(player: Player, seed: int, modes: list[str], confirm: bool) -> dict:
    start = process_time()
    base = player.build(player_trades=True)
    medium = HeuristicBot()
    bots = {mode: TradeBot(base.weights, player.search, trade_search=mode) for mode in modes}
    bots["current"] = base
    planner = SharedPlanner(base.planner)
    for bot in bots.values():
        bot.planner = planner
    rows = {}
    fields = [(mode, base) for mode in modes]
    if confirm:
        fields.extend((mode, medium) for mode in bots)
    for mode, rival in fields:
        winners, offers, turns, replies, deals = [], 0, 0, 0, 0
        for p in range(4):
            game = Game.new(seed=seed, player_trades=True)
            while not game.is_over:
                moves = room_moves(game)
                if game.current_player == p:
                    move = bots[mode].act(game, moves)
                    offers += A.OFFER <= move < A.DECLINE
                    turns += move == A.END_TURN
                    replies += move == A.ACCEPT
                    deals += move >= A.CONFIRM
                else:
                    move = rival.act(game, moves)
                game.step(move)
            winners.append(game.winner)
        name = mode if rival is base else mode + "_heuristic"
        rows[name] = dict(winners=winners, offers=offers, turns=turns, accepts=replies, deals=deals)
    return dict(seed=seed, fields=rows, cpu=process_time() - start)


def summarize(records: list[dict], key: str) -> dict:
    rows = [r["fields"][key] for r in records]
    winners = [w for row in rows for w in row["winners"]]
    n = 4 * len(rows)
    if len(winners) != n or any(len(row["winners"]) != 4 for row in rows):
        raise ValueError("Incomplete seat rotations")
    wins = sum(p % 4 == w for p, w in enumerate(winners))
    totals = {k: sum(row[k] for row in rows) for k in ("offers", "turns", "accepts", "deals")}
    return dict(games=n, wins=wins, draws=winners.count(None), interval=wilson(wins, n),
                by_seat=[winners[p::4].count(p) for p in range(4)], **totals)


def run(path: Path, seed: int, count: int, modes: list[str], confirm: bool) -> dict:
    start = perf_counter()
    player = export(SOURCE, path.with_suffix(".npz"))
    records = []
    with path.open("x") as log, worker_pool(6) as pool:
        jobs = [pool.submit(board, player, seed + i, modes, confirm) for i in range(count)]
        for task in jobs:
            row = task.result()
            if row["seed"] != seed + len(records):
                raise ValueError("Unexpected board")
            records.append(row)
            print(json.dumps(row), file=log, flush=True)
            if len(records) % 12 == 0:
                print(path.stem, len(records), round(perf_counter()-start), "s", flush=True)
    results = {k: summarize(records, k) for k in records[0]["fields"]}
    return dict(seed=seed, results=results, cpu=sum(r["cpu"] for r in records),
                elapsed=perf_counter()-start, player_trades=True, search=asdict(player.search))


def write(path: Path, data: dict) -> None:
    with path.open("x") as out:
        print(json.dumps(data, indent=2), file=out)


def screen() -> None:
    before = hashes()
    report = run(ROOT / "screen.jsonl", SCREEN, 72, list(POLICIES), False)
    if before != hashes():
        raise ValueError("Changed planner or checkpoint")
    selected = max(POLICIES, key=lambda m: report["results"][m]["wins"])
    report.update(selected=selected, policies={k: asdict(v) for k, v in POLICIES.items()},
                  hashes=before)
    write(ROOT / "frozen.json", report)
    print(report)


def timing(player: Player, mode: str) -> dict:
    import numpy as np
    from .serving import _pin

    _pin()
    current = player.build(player_trades=True)
    candidate = TradeBot(current.weights, player.search, trade_search=mode)
    medium = HeuristicBot()
    samples = {"proposal": [], "reply": [], "confirm": []}
    identical = 0
    for i in range(28):
        enabled = i < 20
        game = Game.new(seed=CONFIRM + 2400 + i, player_trades=enabled)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player != i % 4:
                move = medium.act(game, moves)
            else:
                start = perf_counter()
                move = candidate.act(game, moves)
                ms = 1000 * (perf_counter() - start)
                if not enabled:
                    if move != current.act(game, moves):
                        raise AssertionError("Changed a trades-off decision")
                    identical += 1
                elif len(moves) > 1:
                    if game.state.pending_offer is not None:
                        samples["confirm" if A.CANCEL in moves else "reply"].append(ms)
                    elif max(moves) >= A.OFFER:
                        samples["proposal"].append(ms)
            game.step(move)
    samples["all"] = sum(samples.values(), [])
    result = {k: dict(n=len(v), p95=float(np.percentile(v, 95)), maximum=max(v))
              for k, v in samples.items()}
    return dict(ms=result, identical=identical)


def frozen_mode(report: dict) -> str:
    mode = max(POLICIES, key=lambda m: report["results"][m]["wins"])
    if (mode != report["selected"] or report["hashes"] != hashes()
            or report["policies"] != {k: asdict(v) for k, v in POLICIES.items()}):
        raise ValueError("Frozen selection mismatch")
    return mode


def passed(audit: dict, frozen: dict) -> bool:
    mode = frozen_mode(frozen)
    results = audit["results"]
    hard, medium, base = results[mode], results[mode + "_heuristic"], results["current_heuristic"]
    return (audit["seed"] == CONFIRM and audit["player_trades"] is True
            and audit["search"] == frozen["search"] and audit["selected"] == mode
            and all(row["games"] == 2400 and 0 <= row["wins"] <= 2400
                    for row in (hard, medium, base))
            and wilson(hard["wins"], 2400)[0] > .25
            and medium["wins"] >= base["wins"] - 24
            and audit["timing"]["ms"]["all"]["p95"] < 50
            and audit["timing"]["identical"] > 0
            and hard["offers"] / hard["turns"] <= 1 + 734 / 1827
            and medium["offers"] / medium["turns"] <= 1 + base["offers"] / base["turns"])


def install(audit: dict, frozen: dict) -> None:
    import torch
    from .model import load_model

    if not passed(audit, frozen):
        raise ValueError("Failed promotion checks")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    DEST.mkdir(exist_ok=False)
    pending = DEST / "best.pending"
    with pending.open("xb") as out:
        torch.save(dict(data, trade_search=audit["selected"], metrics=audit), out)
    model = load_model(pending)
    if asdict(model.search) != frozen["search"] or any(
            not torch.equal(v, data["model"][k]) for k, v in model.state_dict().items()):
        raise ValueError("Checkpoint verification failed")
    # Hard-link creation fails atomically if a destination already exists.
    (DEST / "best.pt").hardlink_to(pending)
    pending.unlink()


def confirm(publish: bool) -> None:
    raw = (ROOT / "frozen.json").read_bytes()
    frozen = json.loads(raw)
    mode = frozen_mode(frozen)
    folder = ROOT / "confirmation"
    folder.mkdir(exist_ok=False)
    audit = run(folder / "boards.jsonl", CONFIRM, BOARDS, [mode], True)
    audit.update(selected=mode, frozen_sha256=sha256(raw).hexdigest())
    with worker_pool(1) as pool:
        player = export(SOURCE, folder / "timing.npz")
        audit["timing"] = pool.submit(timing, player, mode).result()
    audit["passed"] = passed(audit, frozen)
    write(folder / "audit.json", audit)
    print(audit, flush=True)
    if publish and audit["passed"]:
        install(audit, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "confirm"))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.stage == "screen":
        screen()
    else:
        confirm(args.publish)

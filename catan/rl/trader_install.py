"""One fixed, CPU-only promotion check. Run once with python -m catan.rl.trader_install."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from catan.bots import HeuristicBot
from catan.engine import Game, actions as A
from .evaluate import wilson
from .league import Player, export
from .trade_search_gate import frozen_mode, write
from .trading import TradeBot, room_moves
from .train import worker_pool

ROOT = Path("runs/serve-trader-40")
SOURCE = Path("checkpoints/v6a/best.pt")
CONTROL = Path("checkpoints/v3a-trader/best.pt")
DEST = Path("checkpoints/v6a-trader")
FROZEN = Path("runs/trade-search-39/frozen.json")
SEED = 9_900_000_000
MODE = "selective"


def rule() -> dict:
    frozen = json.loads(FROZEN.read_bytes())
    if (sha256(FROZEN.read_bytes()).hexdigest() !=
            "bf63a1f05cf35043648a2dbb2327957f42d751842b2768568eb055819bc55dbd"
            or frozen_mode(frozen) != MODE):
        raise ValueError("Changed negotiation or planner")
    return dict(seed=SEED, rotations=[0, 1, 2, 3], player_trades=True,
                candidate=sha256(SOURCE.read_bytes()).hexdigest(),
                control=sha256(CONTROL.read_bytes()).hexdigest(),
                trade_search=MODE, search=frozen["search"], hashes=frozen["hashes"],
                hard="1200 boards, 95% Wilson lower > .25 vs three v3a-trader",
                medium="first 600 boards for both, candidate wins >= control wins - 24",
                timing="20 games from seed + 2400, pooled nonforced proposal, reply and "
                       "confirmation TradeBot.act p95 < 50 ms, one pinned core",
                off="next 8 games, every focal action matches plain v6a",
                promotion="v6a-trader if all pass, otherwise v3a-trader")


class CachedBot(TradeBot):
    """Cache only identical deterministic decisions, per weight set and board."""

    def __init__(self, player: Player):
        with np.load(player.weights) as data:
            super().__init__(dict(data), player.search, trade_search=MODE)
        self.cache = {}

    def act(self, game: Game, legal_actions: list[int]) -> int:
        key = game.state.public_view(game.current_player), tuple(legal_actions)
        if key not in self.cache:
            self.cache[key] = super().act(game, legal_actions)
        return self.cache[key]


def board(players: tuple[Player, Player], seed: int, hard: bool) -> dict:
    start = process_time()
    candidate, control = map(CachedBot, players)
    medium = HeuristicBot()
    fields = [(candidate, control)] if hard else [(candidate, medium), (control, medium)]
    results = []
    for focal, rival in fields:
        winners = []
        for seat in range(4):
            game = Game.new(seed=seed, player_trades=True)
            while not game.is_over:
                moves = room_moves(game)
                bot = focal if game.current_player == seat else rival
                game.step(moves[0] if len(moves) == 1 else bot.act(game, moves))
            winners.append(game.winner)
        results.append(winners)
    return dict(seed=seed, winners=results, cpu=process_time() - start)


def matches(players: tuple[Player, Player], hard: bool) -> dict:
    count = 1200 if hard else 600
    names = ["head"] if hard else ["candidate", "control"]
    start = perf_counter()
    rows = []
    with (ROOT / (names[0] + ".jsonl")).open("x") as log, worker_pool(6) as pool:
        jobs = [pool.submit(board, players, SEED + i, hard) for i in range(count)]
        for job in jobs:
            row = job.result()
            if row["seed"] != SEED + len(rows):
                raise ValueError("Unexpected seed")
            print(json.dumps(row), file=log, flush=True)
            rows.append(row)
            if len(rows) % 20 == 0:
                print(names, len(rows), round(perf_counter() - start), "s", flush=True)
    report = dict(cpu=sum(row["cpu"] for row in rows), seconds=perf_counter() - start)
    for j, name in enumerate(names):
        games = [row["winners"][j] for row in rows]
        seats = [sum(g[p] == p for g in games) for p in range(4)]
        wins = sum(seats)
        report[name] = dict(games=count * 4, wins=wins, seats=seats,
                            draws=sum(g.count(None) for g in games), interval=wilson(wins, count * 4))
    return report


def timing(player: Player) -> dict:
    from .serving import _pin
    _pin()
    plain = player.build()
    bot = TradeBot(plain.weights, player.search, trade_search=MODE)
    rival = HeuristicBot()
    samples = {"proposal": [], "reply": [], "confirm": []}
    off = different = 0
    for i in range(28):
        game = Game.new(seed=SEED + 2400 + i, player_trades=i < 20)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player != i % 4:
                action = rival.act(game, moves)
            else:
                start = perf_counter()
                action = bot.act(game, moves)
                ms = (perf_counter() - start) * 1000
                if i >= 20:
                    off += 1
                    different += int(plain.act(game, moves) != action)
                elif len(moves) > 1 and max(moves) >= A.OFFER:
                    key = "confirm" if A.CANCEL in moves else "reply" if A.ACCEPT in moves else "proposal"
                    samples[key].append(ms)
            game.step(action)
    samples["all"] = sum(samples.values(), [])
    return dict(off=off, different=different, ms={
        k: dict(n=len(v), p95=float(np.percentile(v, 95)), maximum=max(v)) for k, v in samples.items()})


def passed(audit: dict) -> bool:
    head, medium, t = audit["hard"]["head"], audit["medium"], audit["timing"]
    return (head["games"] == 4800 and wilson(head["wins"], 4800)[0] > .25
            and medium["candidate"]["games"] == medium["control"]["games"] == 2400
            and medium["candidate"]["wins"] >= medium["control"]["wins"] - 24
            and t["off"] > 0 and t["different"] == 0 and t["ms"]["all"]["p95"] < 50)


def publish(audit: dict) -> None:
    import torch
    from .model import load_model

    if not passed(audit) or audit["rule"] != rule():
        raise ValueError("Promotion denied")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True)
    DEST.mkdir(exist_ok=False)
    pending = DEST / "best.pending"
    with pending.open("xb") as f:
        torch.save(dict(data, trade_search=MODE, metrics=audit), f)
    loaded = load_model(pending)
    if (asdict(loaded.search) != audit["rule"]["search"] or loaded.trade_search != MODE
            or any(not torch.equal(v, data["model"][k]) for k, v in loaded.state_dict().items())):
        raise ValueError("Published policy mismatch")
    (DEST / "best.pt").hardlink_to(pending)
    pending.unlink()


def main() -> None:
    import torch
    locked = rule()
    if (locked["control"] != "2bf413dd9825e8008e1dc94662314aa0c587ec4d0fdc8b69a496229414ca2cb8"
            or torch.load(CONTROL, map_location="cpu", weights_only=True)["trade_search"] != MODE):
        raise ValueError("Unexpected control")
    ROOT.mkdir(exist_ok=False)
    write(ROOT / "rule.json", locked)
    players = export(SOURCE, ROOT / "v6.npz"), export(CONTROL, ROOT / "v3.npz")
    if any(asdict(p.search) != locked["search"] for p in players):
        raise ValueError("Different search")
    audit = dict(rule=locked, hard=matches(players, True), medium=matches(players, False))
    with worker_pool(1) as pool:
        audit["timing"] = pool.submit(timing, players[0]).result()
    if rule() != locked:
        raise ValueError("Inputs changed")
    audit["passed"] = passed(audit)
    write(ROOT / "audit.json", audit)
    print(audit, flush=True)
    if audit["passed"]:
        publish(audit)


if __name__ == "__main__":
    main()

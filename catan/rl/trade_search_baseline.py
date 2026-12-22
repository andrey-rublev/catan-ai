"""Small pre-screen diagnosis. Only the acting seat supplies an observation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from catan.bots import HeuristicBot
from catan.bots.heuristic import _Position
from catan.engine import Game, actions as A
from .league import Player, export
from .trade_search_value import paired
from .trading import room_moves

SOURCE = Path("checkpoints/v3a-combined/best.pt")
ROOT = Path("runs/trade-search-39")


def play(job: tuple[Player, int, int | None]) -> dict:
    start = process_time()
    player, seed, seat = job
    bot = player.build(player_trades=True)
    medium = HeuristicBot()
    game = Game.new(seed=seed, player_trades=True)
    counts = Counter()
    replies = []
    while not game.is_over:
        p = game.current_player
        hard = seat is None or p == seat
        moves = room_moves(game)
        move = (bot if hard else medium).act(game, moves)
        v = game.state.public_view(p)
        if move == A.END_TURN or A.OFFER <= move < A.DECLINE or move == A.ACCEPT or move >= A.CONFIRM:
            kind = A.decode(move).kind.name
            counts['all_' + kind] += 1
            if hard:
                counts[kind] += 1
        if hard and move == A.END_TURN:
            pos = _Position(v, medium.weights)
            gaps = [len(pos.missing(c)) for c in pos.goals()]
            counts['short'] += 1 in gaps
            counts['min_short'] += min(gaps, default=99) == 1
        if hard and A.ACCEPT in moves:
            a, b = paired(bot.planner, v)[v.turn_player]
            replies.append([v.turn, p, move == A.ACCEPT, a, b])
        if move >= A.CONFIRM:
            q = move - A.CONFIRM
            if seat is None or seat == q:
                counts["partner"] += 1
                a, b = next(r[3:] for r in reversed(replies) if r[1] == q)
                counts["responder_up"] += a > 0
                counts["owner_up"] += b > 0
                counts["both_up"] += a > 0 and b > 0
                counts["response_delta"] += a
                counts["owner_delta"] += b
            elif hard:
                a, b = paired(bot.planner, v)[q]
                counts["proposer_up"] += a > 0
                counts["other_up"] += b > 0
                counts["proposal_delta"] += a
                counts["other_delta"] += b
        game.step(move)
    return dict(seed=seed, seat=seat, winner=game.winner, counts=counts, replies=replies,
                cpu=process_time()-start)


if __name__ == '__main__':
    ROOT.mkdir()
    player = export(SOURCE, ROOT / 'champion.npz')
    with ProcessPoolExecutor(6) as pool, (ROOT / 'baseline.jsonl').open('x') as log:
        for field in (False, True):
            jobs = [(player, 9_800_010_000 + (i // 4 if field else i),
                     i % 4 if field else None) for i in range(48 if field else 24)]
            total = Counter()
            for row in pool.map(play, jobs):
                print(json.dumps(row), file=log, flush=True)
                total.update(row['counts'])
                total['cpu'] += row['cpu']
                for _, _, yes, a, b in row['replies']:
                    total[f'{yes}_{int(a > 0)-int(a < 0)}'] += 1
                    total[f'{yes}_big_{int(a > .01)-int(a < -.01)}'] += 1
                    total[f'{yes}_actor'] += a
                    total[f'{yes}_partner'] += b
                    total[f'{yes}_rival_up'] += b > 0
            print(field, total, flush=True)

"""Profile only the new mode. Keep separate costs for choices that end in builds."""
import cProfile
import pstats
import sys
from time import perf_counter

from offer_data import OUT, START, base, Game, HeuristicBot, room_moves, A, np
from catan.rl.portable import PortableModel
from catan.rl.serving import _pin
from catan.rl.trading import TradeBot


def profile(offset: int) -> None:
    _pin()
    m = PortableModel(base.CHAMPION)
    bot = TradeBot(m.weights, m.search, values=m.values, trade_search="offers2")
    costs = {}
    def wrap(obj, name):
        call = getattr(obj, name)
        def timed(*args, **kwargs):
            start = perf_counter()
            result = call(*args, **kwargs)
            costs[name] = 1000 * (perf_counter() - start)
            return result
        setattr(obj, name, timed)
    wrap(bot.planner, "act")
    for attr in ("propose", "gains", "rank"):
        wrap(bot.negotiator, attr)
    wrap(bot.negotiator.ask, "features")
    rows = []
    medium = HeuristicBot()
    prof = cProfile.Profile()
    for i in range(4):
        game = Game.new(seed=START + offset + i, player_trades=True)
        while not game.is_over:
            moves = room_moves(game)
            if game.current_player == i and len(moves) > 1:
                costs.clear()
                prof.enable()
                start = perf_counter()
                move = bot.act(game, moves)
                elapsed = 1000 * (perf_counter() - start)
                prof.disable()
                if game.state.pending_offer is None:
                    rows.append([elapsed, move >= A.OFFER, moves[-1] >= A.OFFER,
                                 *(costs.get(k, 0.) for k in ("act", "propose", "gains", "rank", "features"))])
            else:
                move = medium.act(game, moves)
            game.step(move)
    prof.dump_stats(str(OUT / f"profile-{offset}.prof"))
    pstats.Stats(prof).strip_dirs().sort_stats("cumtime").print_stats(30)
    x = np.array(rows)
    np.savetxt(OUT / f"profile-{offset}.txt", x)
    print("total offered eligible planner propose gains rank features")
    for mask in (x[:, 1] > 0, (x[:, 1] == 0) & (x[:, 2] > 0), x[:, 2] == 0):
        group = x[mask]
        print(len(group), "mean", group.mean(0).round(2), "slowest decile mean",
              group[group[:, 0] >= np.percentile(group[:, 0], 90)].mean(0).round(2))


if __name__ == "__main__":
    profile(int(sys.argv[1]))

"""Decision support. Only immutable seat observations and legal IDs cross this boundary."""
from collections.abc import Callable
from functools import lru_cache
import logging
from random import Random
from threading import Lock

import numpy as np

from catan.engine import ACTION_SPACE_SIZE, Game, PublicView, bundle, decode
from catan.engine.actions import ROLL
from .policies import Policy, candidates
from .views import RESOURCES, action_data


# Coach requests, reviews and practice share the loaded bots, and a bot keeps notes while it searches for offers.
_acting = Lock()


@lru_cache(maxsize=6)
def _load(path: str | None, files: tuple[tuple[str, int], ...], trades: bool, count: int = 4) -> Policy:
    return Policy("neural", path, trades=trades, seats=count)


def advisor(count: int, trades: bool, path: str | None = None, island: str | None = None) -> Policy:
    if not island:
        # Preserve automatic selection on a failed load. Cache invalidation also
        # includes the manifest, which can change without changing any tensor.
        files = []
        for model in candidates(path):
            try:
                files.append((str(model), model.stat().st_mtime_ns))
                if model.suffix == ".npz":
                    meta = model.with_suffix(".json")
                    files.append((str(meta), meta.stat().st_mtime_ns))
            except OSError:
                continue
        if files:
            return _load(path, tuple(files), trades, count)
    return Policy("heuristic", None, trades=trades)


def reason(v: PublicView, move: int) -> str:
    kind, a, b = decode(move)
    k = kind.name
    if k in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        tiles = [t for t in v.board.vertex_tiles[a] if v.board.numbers[t]]
        income = ", ".join(f"{v.board.numbers[t]} ({RESOURCES[v.board.resources[t]]})" for t in tiles)
        if not income:
            return "Gain a point on the coast, but the desert produces no cards."
        harbor = v.board.vertex_harbor[a]
        if k == "BUILD_SETTLEMENT" and harbor >= 0:
            rate = "3:1 trades" if harbor == 5 else f"2:1 {RESOURCES[harbor]} trades"
            return f"Open {rate} and collect on {income}."
        action = "Double production" if k == "BUILD_CITY" else "Earn a point and collect"
        return f"{action} on {income}."
    if k == "MOVE_ROBBER":
        r = v.board.resources[a]
        block = (f"Block {RESOURCES[r]} on a {v.board.numbers[a]}" if r >= 0 else "Free the blocked tile")
        return block + (" and take a card." if b >= 0 else ".")
    if k == "TRADE":
        return f"Convert spare {RESOURCES[a]} into {RESOURCES[b]} at your best bank rate."
    if k == "BUILD_ROAD":
        ends = v.board.edge_vertices[a]
        if any(t in v.board.fog for u in ends for t in v.board.vertex_tiles[u]):
            return "Uncover the hidden land here and take a card of it."
        tiles = sorted({v.board.numbers[t] for u in ends for t in v.board.vertex_tiles[u]} - {0})
        return ("Extend your route near " + ", ".join(map(str, tiles)) + "." if tiles
                else "Extend your route along the coast.")
    return {
        "ROLL": "Collect production before deciding what to build.",
        "END_TURN": "Keep your cards for a later build.",
        "BUY_DEV": "Draw a card for an extra ability or a hidden point.",
        "PLAY_KNIGHT": "Move the robber and add a knight toward Largest Army.",
        "PLAY_MONOPOLY": "Collect that resource from every opponent.",
        "PLAY_ROAD_BUILDING": "Extend your network without spending wood or brick.",
        "PLAY_YEAR_OF_PLENTY": "Take resources directly from the bank without trading.",
        "DISCARD": "Keep cards that work together toward your next build.",
        "OFFER": "Ask the table before paying the bank’s exchange rate.",
        "DECLINE": "Keep your cards and avoid helping the proposer.",
        "ACCEPT": "Get the offered cards if the proposer chooses you.",
        "CANCEL": "Keep your hand and avoid funding another player.",
        "CONFIRM": "Complete the exchange with this player.",
    }[k]


@lru_cache(maxsize=6)
def _networks(policy: Policy) -> tuple[dict, dict | None]:
    return policy.bot.model.networks()


def network(policy: Policy, views: list[PublicView]) -> tuple[np.ndarray, np.ndarray]:
    from catan.rl.empty_seats import fill_view
    from catan.rl.encode import TO_ENGINE, TRADE_TO_ENGINE, encode
    from catan.rl.rollout import predict, predict_values

    views = [fill_view(v) for v in views]  # The networks know four seats.
    trades = policy.bot.model.trades
    weights, judge = _networks(policy)
    order = TRADE_TO_ENGINE if trades else TO_ENGINE
    x = np.stack([encode(v, trades=trades).flat() for v in views])
    logits, values = predict(weights, x, np.ones((len(x), order.shape[1]), dtype=bool))
    if judge is not None:
        # Hard judges the opening with its first network, because the second learned only from later play.
        later = np.array([v.turn > 0 for v in views])
        if later.any():
            values[later] = predict_values(judge, x[later])
    # Relative seats in the policy head map to absolute engine action IDs.
    return logits[0, np.argsort(order[views[0].player])], values


def win_chances(policy: Policy, views: list[PublicView], n: int) -> np.ndarray:
    """One row per position from the views of all its ``n`` seats in order.

    With empty seats the network promises about 140% in all, so those rows are scaled to add up to one (docs/small_tables.md).
    """
    values = network(policy, views)[1].reshape(-1, n)
    return values if n == 4 else values / values.clip(1e-4).sum(axis=1, keepdims=True)


def sample(v: PublicView, rng: Random) -> Game:
    from catan.rl.search import determinize

    sim = determinize(v, rng)
    # Legacy search simulates builds only. Restore the public negotiation.
    s = sim.state
    s.player_trades, s.offers, s.pending_offer = v.player_trades, v.offers, v.pending_offer
    s.accepted, s.last_trade = v.accepted, v.last_trade
    if v.pending_offer is not None:
        _, give, take = decode(v.pending_offer)
        # Condition sampled hands on public promises without touching our own.
        for seat in (v.turn_player, *v.accepted):
            if seat == v.player:
                continue
            r, count = bundle(give if seat == v.turn_player else take)
            hand = s.resources[seat]
            while hand[r] < count:
                donor = next(h for i, h in enumerate(s.resources) if i not in (seat, v.player)
                             and h[r] > (bundle(take)[1] if i in v.accepted and r == bundle(take)[0] else 0))
                other = next(j for j, n in enumerate(hand) if j != r and n)
                donor[r] -= 1
                donor[other] += 1
                hand[r] += 1
                hand[other] -= 1
    return sim


Deal = Callable[[PublicView, Random], Game]


def shortlist(policy: Policy, v: PublicView, legal: list[int], deal: Deal = sample) -> list[int]:
    """Use Hard's actual pick, then compare policy candidates on paired sampled worlds."""
    rng = Random(7301 + 100 * v.turn + v.setup_index * 4 + v.player)
    world = deal(v, rng)
    allowed = legal
    if v.pending_offer is None and v.turn <= 3 * v.num_players:
        allowed = [i for i in legal if i < ACTION_SPACE_SIZE] or legal
    with _acting:
        pick = int(policy.bot.act(world, allowed))
    if pick not in allowed and pick not in world.legal_actions():
        raise ValueError("Policy returned an unavailable move")
    logits, _ = network(policy, [v])
    ranked = sorted(legal, key=lambda i: float(logits[i]) if i < len(logits) else -np.inf,
                    reverse=True)
    # A replay asks about public moves only, but a whole-turn plan may start with a move that was left out.
    return list(dict.fromkeys([pick, *ranked] if pick in allowed else ranked))[:5]


def paired_step(sim: Game, action: int, dice: Random) -> None:
    """Keep dice paired even if only one branch spends randomness on a steal."""
    if action != ROLL:
        sim.step(action)
        return
    state = sim.state
    state.rng, dice = dice, state.rng
    sim.step(action)
    state.rng = dice


def paired(policy: Policy, v: PublicView, moves: list[int], rng: Random, samples: int,
           deal: Deal = sample) -> np.ndarray:
    """One row per independently sampled world, one column per candidate."""
    from catan.bots import HeuristicBot

    continuation = HeuristicBot(propose=False)
    scores = np.empty((samples, len(moves)))
    leaves, indices = [], []
    for trial in range(samples):
        world = deal(v, rng)
        dice_seed = rng.getrandbits(128)
        for j, move in enumerate(moves):
            branch = world.clone()
            dice = Random(dice_seed)
            paired_step(branch, move, dice)
            # Search through the next opportunity to build, including replies
            # and forced actions. All branches start with the same dice stream.
            for _ in range(36):
                if branch.is_over:
                    break
                state = branch.state
                if (branch.current_player == v.player and state.pending_offer is None
                        and state.phase.name == "MAIN" and state.turn > v.turn):
                    break
                legal = branch.legal_actions()
                paired_step(branch, continuation.act(branch, legal), dice)
            if branch.is_over:
                scores[trial, j] = branch.winner == v.player
            else:
                # Smaller tables also need the sampled rivals' chances to scale ours.
                seats = [v.player] if v.num_players == 4 else range(v.num_players)
                leaves += [branch.state.public_view(p) for p in seats]
                indices.append((trial, j))
    if leaves:
        values = (network(policy, leaves)[1] if v.num_players == 4
                  else win_chances(policy, leaves, v.num_players)[:, v.player])
        for index, value in zip(indices, values):
            scores[index] = value
    return scores


def compare(policy: Policy, v: PublicView, legal: list[int], deal: Deal = sample,
            samples: int = 4) -> list[tuple[int, float]]:
    """``deal`` samples a hidden world. A caller that counted cards can offer better ones than the public view alone."""
    candidates = shortlist(policy, v, legal, deal)
    rng = Random(7301 + 100 * v.turn + v.setup_index * 4 + v.player)
    means = paired(policy, v, candidates, rng, samples, deal).mean(axis=0)
    order = [0, *sorted(range(1, len(candidates)), key=lambda j: -means[j])[:2]]
    return [(candidates[j], round(float(means[j]), 5)) for j in order]


def suggest(v: PublicView, legal: list[int], policy: Policy) -> dict:
    if v.player != v.current_player or not legal:
        raise ValueError("Expected an active decision")
    result = []
    if policy.kind == "neural":
        try:
            result = compare(policy, v, legal)
        except Exception:
            logging.exception("Hard analysis unavailable")
    source = ("Hard + search" if policy.search else "Hard") if result else "Medium"
    if not result:
        bot = policy.bot if policy.kind == "heuristic" else Policy("heuristic", None).bot
        remaining = legal.copy()
        while remaining and len(result) < 3:
            # Medium assumes the end-turn option is present in a full menu.
            choice = remaining[0]
            if len(remaining) > 1 and (v.phase.name != "MAIN" or v.pending_offer or
                                       any(decode(i).kind.name == "END_TURN" for i in remaining)):
                choice = bot.choose(v, remaining)
            if choice not in remaining:
                choice = remaining[0]
            result.append((choice, None))
            remaining.remove(choice)
    return dict(source=source, candidates=[
        dict(**action_data(i, v), chance=value, reason=reason(v, i)) for i, value in result
    ])

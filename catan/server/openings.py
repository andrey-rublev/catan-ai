"""Endless practice for starting settlements. The ID alone rebuilds a position, so nothing is stored."""
from random import Random, SystemRandom

from fastapi import APIRouter, HTTPException

from catan.bots import HeuristicBot
from catan.engine import Game, decode

from . import coach, game_review, puzzle_api
from .policies import Policy
from .puzzles import lesson
from .views import RESOURCES

SEEDS = 10**9
SETTLEMENTS = 8
SCREEN, VERIFY, FINALISTS = 8, 40, 4
QUESTION = "Where should you settle?"


def new_id() -> str:
    rng = SystemRandom()
    return f"{rng.randrange(SEEDS)}-{rng.randrange(SETTLEMENTS)}"


def position(key: str) -> tuple[Game, dict]:
    """Medium places every settlement and road before this one."""
    seed, _, placed = key.partition("-")
    if not (key.isascii() and seed.isdigit() and placed.isdigit() and len(seed) < 10
            and int(placed) < SETTLEMENTS and key == f"{int(seed)}-{int(placed)}"):
        raise HTTPException(404, "Unknown island")
    game, medium, moves = Game.new(seed=int(seed)), HeuristicBot(), []
    for _ in range(2 * int(placed)):
        moves.append(medium.act(game, game.legal_actions()))
        game.step(moves[-1])
    return game, dict(state=dict(seed=int(seed), moves=moves))


def describe(game: Game, move: int) -> str:
    view = game.state.public_view(game.current_player)
    found = lesson(game, view, move, game.legal_actions())
    if found is None:
        return "This site produces nothing."
    harbor = view.board.vertex_harbor[decode(move)[1]]
    if harbor < 0:
        return found[1]
    return found[1] + (" It opens 3:1 trades." if harbor == 5 else
                       f" It opens 2:1 {RESOURCES[harbor]} trades.")


def grade(policy: Policy, key: str, game: Game, choice: int) -> dict:
    """Screen every site, then compare the leaders with the choice on fresh worlds."""
    view, legal = game.state.public_view(game.current_player), game.legal_actions()
    rng = Random(f"opening:{key}")
    screen = coach.paired(policy, view, legal, rng, SCREEN).mean(axis=0)
    ranked = sorted(range(len(legal)), key=lambda i: -screen[i])
    moves = list(dict.fromkeys([*(legal[i] for i in ranked[:FINALISTS]), choice]))
    scores = coach.paired(policy, view, moves, rng, VERIFY)
    means = scores.mean(axis=0)
    top, mine = int(means.argmax()), moves.index(choice)
    clear = top != mine and game_review.clear_gain(scores[:, top] - scores[:, mine])
    return dict(best=moves[top], correct=not clear,
                chances={m: round(float(value), 5) for m, value in zip(moves, means)})


def routes() -> APIRouter:
    api = APIRouter(prefix="/api/puzzles/openings")

    def hard() -> Policy:
        policy = coach.advisor(4, False)
        if policy.kind != "neural":
            raise HTTPException(503, "Hard is unavailable")
        return policy

    @api.get("/new")
    def new() -> dict:
        hard()
        return dict(id=new_id())

    @api.get("/{key}")
    def fetch(key: str) -> dict:
        _, puzzle = position(key)
        return dict(id=key, question=QUESTION, frame=puzzle_api.frame(puzzle))

    @api.post("/{key}/answer")
    def answer(key: str, body: puzzle_api.Answer) -> dict:
        game, puzzle = position(key)
        if body.action not in game.legal_actions():
            raise HTTPException(422, "Move unavailable")
        result = game_review.WORKER.submit(grade, hard(), key, game, body.action).result()
        puzzle["best"] = result["best"]
        return dict(**result, explanation=describe(game, result["best"]),
                    after=puzzle_api.frame(puzzle, True))

    return api

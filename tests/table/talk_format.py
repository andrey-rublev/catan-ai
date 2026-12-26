"""The shorthand of heldout.txt and devtalk.txt."""
import re
from pathlib import Path

from catan.table.events import RESOURCES
from catan.table.talk import Context, Fact, understand

NAMES = ["Alex", "Sam", "Priya", "Jo"]


def cards(text: str) -> list[int]:
    out = [0] * 5
    for n, r in re.findall(r"(\d)([a-z]+)", text):
        out[RESOURCES.index(r)] += int(n)
    return out


def swap(text: str) -> tuple[list[int], list[int]]:
    give, take = text.split(">")
    return cards(give), cards(take)


def fact(text: str) -> tuple:
    word, *rest = text.split()
    name = next((NAMES.index(x[1:]) for x in rest if x[0] == "@"), None)
    rest = [x for x in rest if x[0] != "@"]
    match word:
        case "roll":
            return "roll", int(rest[0])
        case "offer":
            return "offer", *map(tuple, swap(rest[0].replace("->", ">"))), name
        case "yes" | "no":
            return ("accept" if word == "yes" else "decline"),
        case "trade":
            return "trade", NAMES.index(rest[0]), *map(tuple, swap(rest[1]))
        case "bank":
            return "bank", *map(tuple, swap(rest[0]))
        case "build":
            return "build", rest[0]
        case "roads":
            return "road_building",
        case "plenty":
            return "plenty", tuple(cards(rest[0]))
        case "mono":
            return "monopoly", RESOURCES.index(rest[0])
        case "rob":
            land = [(-1 if x == "desert" else RESOURCES.index(x)) for x in rest if not x.isdigit()]
            number = [int(x) for x in rest if x.isdigit()]
            return "robber", land[0] if land else None, number[0] if number else None, name
        case "drop":
            return ("discard", int(rest[0])) if rest[0].isdigit() else ("discard", tuple(cards(rest[0])))
    return word,


def plain(f: Fact) -> tuple:
    k = f.kind
    if k.startswith("build:"):
        return "build", k[6:]
    if k == "roll":
        return k, f.total
    if k == "offer":
        return k, tuple(f.give), tuple(f.take), f.to
    if k == "trade":
        return k, f.to, tuple(f.give), tuple(f.take)
    if k == "bank":
        return k, tuple(f.give), tuple(f.take)
    if k == "plenty":
        return k, tuple(f.cards or [])
    if k == "monopoly":
        return k, f.resource
    if k == "robber":
        return k, f.resource, f.number, f.victim
    if k == "discard":
        return k, tuple(f.cards) if f.cards else f.count
    return k,


def load(name: str) -> list[tuple[str, Context, list[tuple]]]:
    rows = []
    for line in Path(__file__).with_name(name).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line[0] == "#":
            continue
        text, speaker, offer, facts = (x.strip() for x in line.split("|"))
        pending = None
        if offer:
            seat, both = offer.split()
            pending = int(seat), *swap(both)
        rows.append((text, Context(NAMES, int(speaker), pending), [fact(x) for x in facts.split(";") if x.strip()]))
    return rows


def answer(text: str, context: Context) -> list[tuple]:
    out = [plain(f) for f in understand(text, context)]
    # A counter offer goes to whoever asked, whether or not the name was said.
    return [(*f[:3], None) if f[0] == "offer" and context.offer else f for f in out]


def score(name: str) -> tuple[int, int, int, int, list]:
    """Lines, lines fully right, talk lines, talk lines taken for a move, and the misses."""
    rows = load(name)
    right = talk = false = 0
    misses = []
    for text, context, want in rows:
        got = answer(text, context)
        right += got == want
        talk += not want
        false += not want and bool(got)
        if got != want:
            misses.append((text, want, got))
    return len(rows), right, talk, false, misses


if __name__ == "__main__":
    import sys
    name = sys.argv[1]
    lines, right, talk, false, misses = score(name)
    for m in misses if "-v" in sys.argv else []:
        print(*m, sep="\n   ")
    print(f"{name}: {right}/{lines} lines fully right, {false}/{talk} remarks taken for a move")

"""From table talk to game facts. Plain rules, no model: every match can be read and corrected here.

``understand`` works on text alone. ``events`` then uses the tracked game to turn facts into events, for example to
find the tile behind "robber on the eight wheat".
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from catan.engine import Phase

from .events import RESOURCES, Event
from .tracker import Tracker

NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
SLANG = {
    0: "wood woods lumber timber log logs tree trees forest", 1: "brick bricks clay clays hill hills",
    2: "sheep sheeps wool wools lamb lambs pasture", 3: "wheat wheats grain grains corn field fields hay",
    4: "ore ores rock rocks stone stones mountain mountains",
}
LAND = {word: r for r, words in SLANG.items() for word in words.split()}
CARD = "|".join(LAND)
COUNT = r"(?:\d+|a|an|another|some)"
YES = (r"\b(yes|yeah|yep|yup|sure|deal|okay|ok|done|absolutely|definitely|agreed|accepted|accept|i ll take it|works for me|"
       r"sounds good|go on then|why not|let s do it|perfect|fine|alright|all right|you re on|take it)\b")
NO = (r"\b(no|nah|nope|never|pass|can t|cannot|don t|sorry|not|won t|declined?|refuse|rather keep|keep my|forget it|"
      r"no thanks|too expensive)\b")
# Talk about the game that is no move: questions about rules, plans, memories, wishes, other people.
IDLE = (r"\b(should|if|hope|wish|cost|costs|how (many|much)|whose|where|which|why|last (game|time)|always|"
        r"was going to|were going to|almost|forgot|careful|don t|do not|can t|cannot|couldn t|didn t|remember|"
        r"(are|did|have|can|could) you|longest|supposed|maybe i|might|thinking|think|counts|need(s|ed)? .* (for|to build) (a|the) (city|settlement|road))\b")
OTHERS = r"\b(he|she|they|he s|she s|they re|he ll|she ll|they ll|you ll|you already|you just)\b"


@dataclass
class Fact:
    kind: str
    confidence: float = .9
    total: int | None = None
    count: int | None = None
    give: list[int] | None = None
    take: list[int] | None = None
    cards: list[int] | None = None
    to: int | None = None
    resource: int | None = None  # -1 is the desert.
    number: int | None = None
    victim: int | None = None


@dataclass
class Context:
    names: list[str]
    speaker: int | None = None
    offer: tuple[int, list[int], list[int]] | None = None  # Seat, what it gives, what it takes.
    can_roll: bool = True
    extra: dict[str, int] = field(default_factory=dict)  # Nicknames.


def normalise(text: str) -> str:
    """Lower case, digits for numbers, and commas kept as clause marks."""
    text = text.lower().replace("’", "'").replace("'", " ")
    text = re.sub(r"[.!;:…]+|\bthen\b", " , ", text)
    text = re.sub(r"([?,])", r" \1 ", text)
    text = re.sub(r"[^a-z0-9,? àâäéèêëïîôöùûüçñáíóúßøåæ]", " ", text)
    words = []
    for w in text.split():
        words.append(str(NUMBERS[w]) if w in NUMBERS else w)
    text = " ".join(words)
    text = re.sub(r"\b(couple( of)?|pair of|both)\b", "2", text)
    text = re.sub(r"\b(gonna|going to|wanna|want to)\b", lambda m: "going to" if m[1][0] == "g" else "want to", text)
    # "One" is often a filler word rather than a number.
    return re.sub(r"\b(this|that|no|any|every|which|the) 1\b", r"\1", text)


def _cards(mentions: list[tuple[int, int]]) -> list[int]:
    out = [0] * 5
    for r, n in mentions:
        out[r] += n
    return out


def _amount(word: str | None) -> int:
    return int(word) if word and word.isdigit() else 1


MENTION = re.compile(rf"(?:\b(\d+|a|an|another|some)\s+)?(?:(?:of|my|your|his|her|the|that|those|these|extra|spare|more)\s+)*"
                     rf"\b({CARD})\b(?!\s+(?:harbou?r|port|hex|tile|road))")
GIVE = (r"(i ll give|i can give|i could give|i d give|give you|gives? you|i have|i ve got|i ve|got plenty|got lots|got extra|got some|"
        r"offer|offering|i can do|i could do|my|pay|paying|swap|swapping|trade|trading|sell|selling my|takers for|takes?|"
        r"i do have|to spare|(?:you|anyone|anybody|someone|who|{names}) (?:want|wants|need|needs))")
WANT = (r"(i want|i need|i d like|i d love|i m after|want|need|looking for|after|(?:anyone|anybody|someone|somebody|who|who s|you|"
        r"{names})(?: \w+)? (?:got|have|has|spare|selling)|got any|have any|do you have|selling|can i get|could i get|"
        r"can i have|could i have|i ll have|give me|gimme|get me|gets me|spare|your|his|her|their|i ll take|i get|i got|got|back|off)")


def _sides(text: str, names: str) -> tuple[list[int], list[int], int]:
    """Which cards the speaker gives and wants. Cue words set the side, and "for" switches it."""
    cue = re.compile(rf"\b(?:(?P<give>{GIVE.format(names=names)})|(?P<want>{WANT.format(names=names)})|(?P<flip>for|against))\b")
    marks = [(m.start(), 1, m) for m in MENTION.finditer(text)]
    taken = [(m.start(2), m.end(2)) for _, _, m in marks]
    marks += [(m.start(), 0, m) for m in cue.finditer(text) if not any(a <= m.start() < b for a, b in taken)]
    found: list[tuple[int, int, str, bool]] = []
    side, explicit, flipped = "give", False, False
    for _, kind, m in sorted(marks, key=lambda x: (x[0], x[1])):
        if kind:
            # A possessive inside the mention decides on its own: "my wheat", "your ore".
            inner = m.group(0)
            mine, yours = re.search(r"\bmy\b", inner), re.search(r"\b(your|his|her)\b", inner)
            if mine or yours:
                side, explicit = "give" if mine else "want", True
            found.append((LAND[m[2]], _amount(m[1]), side, explicit))
            flipped = False
        elif m["flip"]:
            if found and not flipped:
                side, explicit, flipped = "want" if found[-1][2] == "give" else "give", False, True
        elif not (flipped and m["give"] in ("takes", "take")):
            side, explicit = "give" if m["give"] else "want", True
    # "Anyone want to trade wheat for sheep? I have the sheep": the clearer, later words win.
    for i, (r, _, last, sure) in enumerate(found):
        for j in range(i):
            if found[j][0] == r and found[j][2] != last and sure:
                found[:i] = [(q, n, "want" if s == "give" else "give", e) for q, n, s, e in found[:i] if q != r]
                break
        else:
            continue
        break
    give = _cards([(r, n) for r, n, s, _ in found if s == "give"])
    take = _cards([(r, n) for r, n, s, _ in found if s == "want"])
    return give, take, len(found)


def understand(raw: str, context: Context) -> list[Fact]:
    text = normalise(raw)
    if not text:
        return []
    people = {n.lower(): i for i, n in enumerate(context.names)} | {k.lower(): v for k, v in context.extra.items()}
    names = "|".join(re.escape(n) for n in people) or "nobody"
    named = [people[m[1]] for m in re.finditer(rf"\b({names})(?: s)?\b", text)]
    named = [n for n in named if n != context.speaker]
    who = named[0] if named else None
    replying = context.offer is not None and context.offer[0] != context.speaker

    if replying and (reply := _reply(text, context, names)) is not None:
        return reply

    facts: list[Fact] = []
    idle = bool(re.search(IDLE, text) or re.search(OTHERS, text))
    used = text  # Matched words are blanked, so that later rules do not read them again.

    def blank(match: re.Match) -> None:
        nonlocal used
        used = used[:match.start()] + " " * (match.end() - match.start()) + used[match.end():]

    placed: list[tuple[int, Fact]] = []

    def say(match: re.Match, fact: Fact) -> None:
        placed.append((match.start(), fact))
        blank(match)

    # Development cards first: their words reappear in other rules.
    if not idle:
        if m := re.search(r"\byear of plenty\b.*?(?=\b(?:and |, )?(?:build|a city|a settlement|a road)|$)", used):
            cards = _cards([(LAND[c[2]], _amount(c[1])) for c in MENTION.finditer(m[0])])
            if sum(cards) == 1:
                cards = [2 * n for n in cards]
            say(m, Fact("plenty", cards=cards if sum(cards) else None))
        if m := re.search(r"\bmonopoly\b.*", used):
            kinds = [LAND[c[2]] for c in MENTION.finditer(m[0])]
            if not re.search(r"\b(has|have|had) a monopoly\b", used):
                say(m, Fact("monopoly", resource=kinds[0] if kinds else None))
        if m := re.search(r"\b(road building|2 free roads)\b(.*\bfree roads?\b)?", used):
            say(m, Fact("road_building"))
        if (m := re.search(r"\b(play\w*|use|using|activate) (a|my|the|another)? ?(knight|soldier)\b|^\W*(knight|soldier)\b", used)):
            say(m, Fact("knight"))

    rolled = _roll(used, context, idle)
    if rolled:
        say(*rolled)

    if (m := re.search(r"\b(robbers?|thief|steal|stealing|block|blocking|taking (?:1 |a card )?from|take (?:1|a) card|give me (?:1|a) card|"
                       r"rob|robbing)\b", used)) and not re.search(OTHERS + r"|\b(don t|where|killing|hate|always|if|should)\b", used):
        if fact := _robber(used, who):
            say(re.search(r".*", used), fact) if not re.search(r"\b(buy|build|city|settlement|done)\b", used[m.end():]) else say(m, fact)

    if (m := re.search(r"\b(discard\w*|throw\w* away|throwing out|get rid of|getting rid of|lose|losing|ditch\w*|toss\w*)\b(.*)", used)) and not (
            idle and not re.search(r"\b(have|had) to\b", used)):
        cards = _cards([(LAND[c[2]], _amount(c[1])) for c in MENTION.finditer(m[2])])
        number = re.search(r"\b(\d+)\b", m[2])
        if sum(cards):
            say(m, Fact("discard", cards=cards))
        elif number:
            say(m, Fact("discard", count=int(number[1])))

    trade = _trade(used, who, names, idle)
    if trade:
        say(*trade)

    if not idle:
        for m in re.finditer(r"\b(?:(\d+) )?(?:(buy\w*|bought|grab\w*|pick\w* up|draw\w*|take|get|have) )?(?:(\d+|a|an|another|1) )?"
                             r"(?:more )?(dev(?:elopment)?s?(?: cards?)?|card please)\b", used):
            n = next((int(x) for x in (m[3], m[1]) if x and x.isdigit()), 1)
            placed += [(m.start(), Fact("buy"))] * min(n, 5)
            blank(m)
        for m in re.finditer(r"\b(?:buy\w*|bought) (?:(\d+) |a |another )?cards?\b", used):
            placed += [(m.start(), Fact("buy"))] * _amount(m[1])
            blank(m)
        for m in list(re.finditer(r"\b(?:(\d+|a|an|another|my|the|this|new) )?(?:new |free |more )?(roads?|settlements?|settling|"
                                  r"cit(?:y|ies)|villages?|towns?)\b", used)):
            before, after = used[:m.start()], used[m.end():]
            if re.search(r"longest( trade)? $", before) or m[1] == "my" and not re.search(r"extend\w* $", before):
                continue
            if m[1] == "the" and not re.search(r"\b(build|place|put|finish)\w* $", before):
                continue
            if re.search(r"^\s*(card|points?)\b", after):
                continue
            piece = "road" if m[2].startswith("road") else "city" if m[2].startswith("cit") else "settlement"
            question = "?" in after or re.match(r"\s*(can|could|do|does|is|are|who|what|did) ", used)
            n = int(m[1]) if m[1] and m[1].isdigit() else 1
            placed += [(m.start(), Fact("build:" + piece, .6 if question else .9))] * min(n, 3)
            blank(m)

    if not idle and not (trade and trade[1].kind == "offer") and (m := re.search(
            r"\b(i m (?:done|finished|good)|that s (?:it|me|my (?:turn|go)|all)|(?:end|ending|finish)(?: of)? (?:my |the )?(?:turn|go)|"
            r"your (?:turn|go)|you re (?:up|next)|next(?: player| person)?|pass(?:ing)?(?: (?:the )?dice)?|all yours|over to you|"
            r"done|go ahead)\b", used)):
        if not re.search(r"\b(is it|who|was|next (game|time|turn))\b", used):
            say(m, Fact("end"))
    facts += [f for _, f in sorted(placed, key=lambda x: x[0])]
    # Whatever is said, nobody ends a turn before the rest of the sentence.
    return [f for f in facts if f.kind != "end"] + [f for f in facts if f.kind == "end"]


def _reply(text: str, context: Context, names: str) -> list[Fact] | None:
    _, give, take = context.offer
    mentions = [(LAND[m[2]], _amount(m[1])) for m in MENTION.finditer(text)]
    counter = re.search(r"\b(make it|only if|if you (?:add|throw in|give)|add|instead|how about|what about|i d do it for|rather have|"
                        r"unless|for (?:a|an|\d+))\b", text)
    if mentions and counter:
        want = _cards(mentions)
        if re.search(r"\b(add|throw in|plus|as well|too|on top)\b", text):
            want = [a + b for a, b in zip(give, want)]
        g, t, n = _sides(text, names)
        if n > 1 and any(g) and any(t):
            return [Fact("offer", .85, give=g, take=t, to=context.offer[0])]
        return [Fact("offer", .85, give=list(take), take=want, to=context.offer[0])]
    if re.search(NO, text) and not re.search(r"\b(no problem|not bad|why not)\b", text):
        return [Fact("decline")]
    if re.search(YES, text) and not re.search(r"\?", text):
        return [Fact("accept")]
    if re.search(r"\b(later|expensive|need my|keep\w*)\b", text):
        return [Fact("decline", .8)]
    return None


UNITS = (rf"(?:{CARD}|point|points|card|cards|road|roads|settlements?|cit(?:y|ies)|times?|hours?|minutes?|seconds?|o|percent|"
         r"players?|people|dev|devs|knights?|to|for|or|more|left|of|years?|free|each|bucks|dollars|in|than)")


def _roll(text: str, context: Context, idle: bool) -> tuple[re.Match, Fact] | None:
    if m := re.search(r"\bsnake eyes\b", text):
        return m, Fact("roll", total=2)
    if m := re.search(r"\bbox ?cars\b(\s*,?\s*12)?", text):
        return m, Fact("roll", total=12)
    if m := re.search(r"\bdouble (\d)s?\b|\bdouble (ones|twos|threes|fours|fives|sixes)\b", text):
        words = dict(ones=1, twos=2, threes=3, fours=4, fives=5, sixes=6)
        n = int(m[1]) if m[1] else words[m[2]]
        if 1 <= n <= 6 and not idle:
            tail = re.match(r"\s*,?\s*(so |that s )?\d+\b", text[m.end():])
            whole = re.compile(re.escape(m[0]) + (re.escape(tail[0]) if tail else "")).search(text)
            return whole, Fact("roll", .95, total=2 * n)
    if m := re.search(r"\b(?:a |an )?([1-6]) (?:and|plus) (?:a |an )?([1-6])\b(?:\s*,?\s*(?:so|that s|makes|is|equals|for)?\s*(?:an? )?(\d+)\b)?"
                      rf"(?!\s*{UNITS}\b)", text):
        if not m[3] or int(m[1]) + int(m[2]) == int(m[3]):
            return m, Fact("roll", .95 if m[3] else .85, total=int(m[1]) + int(m[2]))
    if idle or re.search(r"\b(is (that|it)|was (that|it)|did (you|i|we)) .*\b\d", text) or re.search(OTHERS, text):
        return None
    if re.search(r"\brolled (?:a |an )?\d+ \d+ times|\b(never|always)\b", text):
        return None
    found = None
    # The last number wins: "come on eight, no, it's a five".
    for m in re.finditer(rf"\b(?P<cue>(?:i )?(?:just )?(?:rolled|roll|rolling|threw|got|throw)|dice (?:say|says|show)|it s|that s|that is|"
                         rf"it is|looks like|we have|here we go|and|okay|ok|another)?\s*,?\s*(?:it s |that s )?(?:a |an |another )?"
                         rf"(?P<n>1[0-2]|[2-9])\b(?!\s+{UNITS}\b)", text):
        clear = m["cue"] and re.search(r"roll|threw|dice|throw", m["cue"])
        alone = not text[:m.start()].strip(" ,") or m["cue"] or "," in m[0] or "it s " in m[0] or text[:m.start()].rstrip().endswith(",")
        landed = re.search(r"\b(on|the|robber|block\w*|my|your|at|than|under|over|tile)\s*(the |your |my )?$", text[:m.start("n")])
        if landed or not (clear or alone and context.can_roll):
            continue
        found = m, Fact("roll", .95 if clear else .88, total=int(m["n"]))
    return found


def _robber(text: str, who: int | None) -> Fact | None:
    fact = Fact("robber", victim=who)
    if re.search(r"\bdesert\b", text):
        fact.resource = -1
    elif m := re.search(rf"\b({CARD})\b", text):
        fact.resource = LAND[m[1]]
    if m := re.search(r"\b(?:the|on|your|their|his|her|my|to|" + CARD + r")\s+(1[0-2]|[2-6]|8|9)\b(?!\s+cards?)", text):
        fact.number = int(m[1])
    if fact.resource is None and fact.number is None and who is None:
        return None
    return fact


def _trade(text: str, who: int | None, names: str, idle: bool) -> tuple[re.Match, Fact] | None:
    mentions = list(MENTION.finditer(text))
    if not mentions:
        return None
    # From the first trading word to the last card, so that "eight, anyone got sheep" keeps its roll.
    span = re.compile(r".*").search(text)
    bank = re.search(r"\b(bank|harbou?r|port|[234] to 1)\b", text) or (
        not re.search(r"\byour\b", text) and re.search(r"\b[234] for 1\b", text))
    trade_words = re.search(
        rf"\b(for|trade|trading|swap\w*|offer\w*|give|sell\w*|need|want|anyone|anybody|someone|somebody|who s got|who has|do you have|"
        rf"looking for|can i (?:get|have)|could i (?:get|have)|give me|have any|got any|spare|takers)\b", text)
    if bank and len(mentions) >= 2:
        plain = re.sub(r"\b[234] (to|for) 1\b", " ", text)
        give, take, _ = _sides(plain, names)
        if any(give) and any(take):
            return _until(text, mentions), Fact("bank", give=_rate(give, bank[0]), take=take)
    past = re.search(rf"\b(gave|swapped|traded|exchanged|got .* from)\b", text)
    if past and who is not None and len(mentions) >= 2 and not re.search(r"\b(last game|earlier)\b", text):
        first, second = [(LAND[m[2]], _amount(m[1])) for m in mentions[:2]]
        mine_first = not re.search(rf"\b({names}) gave me\b", text)
        if re.search(rf"\bgot (the |a |an |\d+ )?({CARD})\b.*\bfor\b", text):
            mine_first = False
        give, take = (first, second) if mine_first else (second, first)
        return span, Fact("trade", .92, give=_cards([give]), take=_cards([take]), to=who)
    if not trade_words or re.search(r"\b(that was|nobody|ever|forgot|stuck|if only|from that|need .* for a (city|settlement|road)|"
                                    r"how many|take my)\b", text):
        return None
    if idle and not re.search(r"\b(anyone|anybody|someone|somebody|do you have|for|takers)\b", text):
        return None
    if re.search(OTHERS, text):
        return None
    give, take, _ = _sides(text, names)
    if [g for g in give if g] and any(g and t for g, t in zip(give, take)):
        return None
    if not any(take) and not re.search(r"\b(offer\w*|sell\w*|trade|trading|anyone want|who wants|takers)\b", text):
        return None
    both = any(give) and any(take)
    return _until(text, mentions), Fact("offer", .9 if both else .8, give=give, take=take, to=who)


def _until(text: str, mentions: list[re.Match]) -> re.Match:
    """Everything up to the last card. What follows may be another fact."""
    start = re.search(r"\b(?:anyone|anybody|bank trade|trade|trading|i ll|who|swap)\b", text[:mentions[0].start()])
    begin = start.start() if start else mentions[0].start()
    return re.compile(".*").match(text, begin, mentions[-1].end())


def _rate(give: list[int], words: str) -> list[int]:
    """ "Three to one, sheep for ore" names the rate once."""
    if (m := re.match(r"([234]) (?:to|for) 1", words)) and sum(give) == 1:
        return [n * int(m[1]) for n in give]
    return give


def context_of(tracker: Tracker, speaker: int | None) -> Context:
    offer, s = tracker.now.offer, tracker.state
    return Context(tracker.names, speaker, offer and (offer.seat, offer.give, offer.take),
                   can_roll=s.phase in (Phase.PRE_ROLL, Phase.MAIN))


def events(raw: str, tracker: Tracker, speaker: int | None = None, confidence: float = 1.,
           typed: bool = False) -> list[Event]:
    """Facts as events of the tracked game. ``speaker`` None means whoever's turn it is."""
    s = tracker.state
    context = context_of(tracker, speaker)
    if speaker is None:
        # An answer comes from somebody else than the person who asked.
        context.speaker = None if context.offer else s.turn_player
    found = []
    for fact in understand(raw, context):
        base = dict(source="voice", heard=raw[:300], confidence=round(fact.confidence * confidence, 3), seat=speaker,
                    typed=typed)
        kind = fact.kind.removeprefix("build:")
        if kind in ("roll", "end"):
            base["seat"] = None  # The rules know whose dice these are.
        if kind == "robber":
            tiles = [t for t in range(19) if t != s.robber
                     and fact.resource in (None, tracker.board.resources[t])
                     and fact.number in (None, tracker.board.numbers[t])
                     and (fact.victim is None or fact.victim in tracker.victims(t, s.turn_player))]
            place = fact.resource is not None or fact.number is not None
            base.update(tile=tiles[0] if len(tiles) == 1 and place else None, victim=fact.victim)
        elif kind == "discard":
            base.update(cards=fact.cards)
        elif kind == "trade":
            base.update(give=fact.give, take=fact.take, partner=fact.to)
        elif kind == "bank":
            base.update(give=fact.give, take=fact.take)
        elif kind == "offer":
            base.update(give=fact.give, take=fact.take, partner=fact.to)
        elif kind == "plenty":
            base.update(cards=fact.cards)
        elif kind == "monopoly":
            base.update(resource=fact.resource)
        elif kind == "roll":
            base.update(total=fact.total)
        found.append(Event(kind=kind, **base))
    return found


def fact_text(cards: list[int] | None) -> str:
    return "+".join(f"{n}{RESOURCES[r]}" for r, n in enumerate(cards or []) if n)

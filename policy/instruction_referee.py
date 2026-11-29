"""Instruction text -> goals (which part goes to which seat), given the parts the robot can see.

The task phrasings name parts by kind ("the nut"), relative size ("the smaller bolt", "the largest
nut", "the two shorter bolts", "the medium-sized bolt"), metric size ("the M24 bolt") or position
("the bolt nearer the tray"), and seats as the tray, "its (matching) hole", "the hex pocket that
matches its size", a hole for a washer ("over the largest hole", "over the bolt's hole"), a standing
bolt for a washer ("onto the bolt standing on its head"), or a washer for a bolt ("through the washer").

    goals = parse(instruction, parts, tray_xy)

`parts`: ScenePart list (name, kind "bolt"/"nut"/"washer", size = metric number, xy). Returns Goal
objects in execution order (a washer that a bolt goes through comes first).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Clutter sizes (small nuts/washers) are never the subject of an instruction.
MAIN_SIZES = {"bolt": (16, 24, 30), "nut": (24, 30, 36), "washer": (33,)}


@dataclass
class ScenePart:
    name: str
    kind: str
    size: int
    xy: tuple[float, float] = (0.0, 0.0)


@dataclass
class Goal:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


@dataclass
class _Mention:
    pos: int
    kind: str  # "part" or "seat"
    text: str
    data: dict = field(default_factory=dict)


_SIZE_WORDS = {
    "smaller": "min", "smallest": "min", "shorter": "min", "shortest": "min", "thinner": "min",
    "larger": "max", "largest": "max", "bigger": "max", "biggest": "max", "longer": "max", "longest": "max",
    "wider": "max", "widest": "max", "thicker": "max",
    "short": "min", "narrow": "min", "long": "max",
    "small": "min", "little": "min", "littlest": "min", "lesser": "min", "tiny": "min", "large": "max", "big": "max",
    "medium-sized": "mid", "middle-sized": "mid", "medium": "mid", "middle": "mid", "mid-sized": "mid",
    "mid-length": "mid", "medium-length": "mid", "middle-length": "mid",
}
_QUANT = (r"(?:both|all three|all two|all of the|all the|all|each of the|each|every one of the|every|the two|the three|"
          r"the|a|one|whichever|any)")
_GENERIC = ("part", "piece", "item")  # "both parts", "all the parts": every main part, whatever its kind
_ADJ = r"(?:(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|m\d\d|other|remaining|next)\s+)?"
_PART_RE = re.compile(
    r"(?:\b(?P<q>" + _QUANT + r")\s+)?" + r"(?P<adj>" + _ADJ + r")"
    r"(?P<of>of the (?:(?:two|three)\s+)?)?(?:(?P<adj2>" + _ADJ + r"))?"
    r"(?P<kind>bolt|nut|washer|part|piece|item)(?P<pl>s)?\b"
    r"(?P<pos>\s+(?:(?:that|which)\s+)?(?:(?:is|sits|lies|stands)\s+)?"
    r"(?P<dir>nearer|nearest|closer|closest|next|farther|farthest|further|furthest)\s+(?:away\s+)?(?:to\s+|from\s+)?the\s+"
    r"(?P<ref>tray|robot))?")
_SEAT_RE = re.compile(r"\b(?P<seat>tray|bin|containers?|holes?|bores?|openings?|sockets?|pockets?|cavit(?:y|ies)|"
                      r"recess(?:es)?|nests?|slots?)\b")
# "its matching place", "where it fits": the seat that fits the part, whichever kind of seat that is
_MATCH_SEAT = (r"(?:(?:matching|own|right|proper|correct|respective) (?:seats?|places?|spots?)|"
               r"(?:places?|spots?|seats?) (?:that|which) (?:match(?:es)?|fit(?:s)?|suit(?:s)?)(?: its size| their size)?|"
               r"where (?:it|they) (?:fits?|belongs?|belong|go(?:es)?))")


def _norm(text: str) -> str:
    t = " " + text.lower().replace("’", "'").replace("-", "-") + " "
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\b(medium|middle|mid) sized\b", r"\1-sized", t)
    t = re.sub(r"\bscrew(s?)\b", r"bolt\1", t)
    t = re.sub(r"\b(?:flat |thin |metal )?ring(s?)\b", r"washer\1", t)
    t = re.sub(r"\b(?:identical|equally sized|same-sized) (?=(?:m\d\d )?(?:hex(?:agonal)? )?(?:bolt|nut|washer)s\b)", "", t)
    return re.sub(r"\bhex(?:agonal)? (nut|bolt)", r"\1", t)


def _special_seats(t: str) -> tuple[str, list[_Mention]]:
    """Seat phrases that mention another part (washer over a bolt's hole, washer on a standing bolt,
    bolt through the washer). They become placeholder tokens so the generic scan does not read the
    embedded part words as parts to move."""
    out: list[_Mention] = []

    def sub(pattern: str, kind: str, data, text: str) -> str:
        def repl(m: re.Match) -> str:
            token = f" §{len(out)}§ "
            out.append(_Mention(-1, "seat", kind, dict(data(m) if callable(data) else data)))
            return token
        return re.sub(pattern, repl, text)

    # "cover <hole> with the washer" -> "put the washer over <hole>"
    t = re.sub(r"\bcover (the [^,.]*?holes?(?: on the fixture)?) with the washer", r"put the washer over \1", t)
    # "over the M30 hole" / "the 35 mm hole" / "the hole sized for the M30 bolt": the hole by its metric size.
    mm = {"20": 16, "28": 24, "35": 30}
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+the (?:m(\d\d)|(20|28|35) ?mm) hole(?: on the fixture)?",
            "washer_hole", lambda m: {"hole": int(m.group(1)) if m.group(1) else mm[m.group(2)]}, t)
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+the hole (?:sized |made )?(?:for|that fits|that takes|matching) "
            r"the m(\d\d) bolt", "washer_hole", lambda m: {"hole": int(m.group(1))}, t)

    big_hole = (r"(?:(?:the )?(?:largest|biggest|widest|big|large|wide)(?:st)? (?:round )?(?:hole|bore|opening)(?: on the fixture)?|"
                r"the hole (?:for|that fits|that takes|matching) the (?:largest|biggest|longest|large|big|thickest) bolt)")
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + big_hole, "washer_hole", {"hole": "max"}, t)
    mid_hole = r"(?:the )?(?:medium|middle|mid)(?:-sized|-size)? (?:round )?(?:hole|bore|opening)(?: on the fixture)?"
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + mid_hole, "washer_hole", {"hole": 24}, t)
    small_hole = r"the hole (?:for|that fits|that takes|matching) the (?:smallest|shortest|small|thinnest) bolt"
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + small_hole, "washer_hole", {"hole": "min"}, t)
    bolts_hole = (r"(?:the bolt's (?:matching )?hole|the hole (?:that )?(?:matches|fits|for) the bolt|"
                  r"the hole the bolt (?:fits|goes in|belongs in)|the hole that matches the bolt)")
    t = sub(r"\b(?:over|on top of|across|onto|on|above)\s+" + bolts_hole, "washer_hole", {"hole": "bolt"}, t)
    standing = (r"(?:the (?:standing|upright) (?:bolt(?:'s shank)?|shank)|the bolt (?:that is )?standing(?: on its head)?|"
                r"the bolt(?:'s shank)? standing on its head)(?:,? around its shank)?")
    t = sub(r"\b(?:over|onto|on|around|down)\s+" + standing, "washer_on_bolt", {}, t)
    t = sub(r"\b" + _MATCH_SEAT + r"\b", "match", {}, t)
    # "onto the larger bolt", "over the bolt nearer the tray": the bolt is picked like any other part mention
    t = sub(r"\b(?:over|onto|on to|on|around|down over|down)\s+(?P<np>the (?:(?:" + "|".join(_SIZE_WORDS) + r"|m\d\d)\s+)?bolt"
            r"(?:\s+(?:(?:that|which)\s+)?(?:(?:is|sits|lies)\s+)?(?:nearer|nearest|closer|closest|farther|farthest|further|"
            r"furthest)\s+(?:away\s+)?(?:to\s+|from\s+)?the\s+(?:tray|robot))?)(?!'s)", "washer_on_bolt",
            lambda m: {"np": m.group("np")}, t)
    t = sub(r"\b(?:over|onto|on to|on|around|down over|down)\s+the\s+(?:upright\s+|standing\s+)?bolt(?:'s shank)?\b(?!'s)",
            "washer_on_bolt", {}, t)
    t = sub(r"\b(?:onto|on to|on|over) (?:it|top of it)\b", "washer_on_bolt", {}, t)  # "stand the bolt ..., put the washer on it"
    t = sub(r"\b(?:through (?:the washer|it|its (?:centre|center|middle|hole))|so (?:that )?its head rests on the washer|onto the washer|on the washer|"
          r"with the washer (?:underneath|under|beneath|below) (?:its|the) head)\b",
            "through_washer", {}, t)
    return t, out


_NEG_TAIL = re.compile(
    r"\b(?:do not|don't|never|avoid|ignore|skip(?:ping)?|leave(?! (?:it|them|that|this)\b)|leaving|without|keep(?:ing)? the|"
    r"but not|except|instead of|rather than|not (?:in|into|inside|onto|on|over|above|across|to|through|the|a|an|any))\b"
    r"[^.;]*?(?:\b(?:alone|out(?! of)|aside|empty|untouched|in place|on the (?:table|bench)|"
    r"where (?:it|they) (?:is|are|lies|lie|sits|sit))\b|(?=,\s*(?:and|then)\b)|(?=[.;])|$)")
_NEG_CLAUSE = re.compile(r"(?:^|(?<=[.;])|(?<=, and)|(?<=, then))(?:(?!, (?:and|then)\b)[^.;])*\b(?:stays? put|stays? where|untouched|left alone|remains? (?:where|in place))\b[^.;]*")
_NEG_SUBJ = r"(?:the|any|every|each|both|all(?: the)?) (?:(?!(?:and|the|then|in|into|tray)\b)[\w-]+ ){0,3}?(?:bolt|nut|washer|part)s?"
_NEG_EACH = r"(?:each|every) (?:(?!(?:and|the|then|in|into|tray)\b)[\w-]+ ){0,3}?(?:bolt|nut|washer|part)"
_NEG_STAY = re.compile(r"\b(?:" + _NEG_SUBJ + r"(?:(?:,? and |, )" + _NEG_SUBJ + r")+ (?:stay|remain)|"
                       r"" + _NEG_EACH + r"(?:,? and " + _NEG_EACH + r")+ (?:stays|remains)|" + _NEG_SUBJ + r" (?:stays?|remains?)) "
                       r"(?:on the (?:table|bench)|behind|put|in place|where (?:it|they) (?:is|are))\b")
_OPPOSITE = {"larger": "smaller", "longer": "shorter", "bigger": "smaller", "wider": "narrower", "thicker": "thinner",
             "smaller": "larger", "shorter": "longer", "thinner": "thicker"}


_LIST_WORDS = "|".join(w for w, r in _SIZE_WORDS.items() if r != "mid")


def _norm_sizes(t: str) -> str:
    """"M24x70" -> "m24"; "the nut labelled M30" / "the bolt marked M24" / "the nut sized M30" -> "the m30 nut"."""
    t = re.sub(r"\bm(\d\d)x\d+\b", r"m\1", t)
    t = re.sub(r"\b(bolt|nut|washer)s? (?:with|of) the (" + "|".join(_SIZE_WORDS) + r") (?:size|diameter|length)\b",
               r"\2 \1", t)
    return re.sub(r"\b(bolt|nut|washer)s?\s+(?:that is |which is )?(?:labell?ed|marked|sized|stamped|numbered|called|named|rated)"
                  r"\s+(m\d\d)\b", r"\2 \1", t)


def _expand_lists(t: str) -> str:
    """"the M16, M24 and M30 bolts" / "the smallest and the largest bolt(s)" -> one noun phrase per part."""
    def sizes(m: re.Match) -> str:
        return " and ".join(f"the {s} {m.group('k')}" for s in re.findall(r"m\d\d", m.group(0)))
    t = re.sub(r"\b(?:m\d\d(?:x\d+)?)(?:,? (?:and )?m\d\d(?:x\d+)?)+\s+(?P<k>bolt|nut|washer)s\b", sizes, t)
    return re.sub(r"\b(?:the )?(" + _LIST_WORDS + r") and (?:the )?(" + _LIST_WORDS + r") (bolt|nut|washer)s?\b",
                  r"the \1 \3 and the \2 \3", t)


_STAND = re.compile(r"\b(standing|stand|stands|upright|upend(?:ed)?|invert(?:ed)?|on its head|head[- ]down|upside[- ]down|on[- ]end|"
                    r"vertical(?:ly)?)\b")
_DESC = re.compile(r"\b(?:largest|biggest|longest|larger|bigger|longer) first\b|\b(?:smallest|shortest|smaller|shorter) last\b|"
                   r"\b(?:largest|biggest|longest) to (?:smallest|shortest)\b|\bdescending\b")


def _reorder(t: str) -> str:
    """The goals run in the order the text lists them, so put the clauses in execution order first:
    "A after B" / "A once B" -> "B, then A"; "before B, A" -> "A, then B"; "A; start with B" -> "B, then A"."""
    t = re.sub(r"^\s*before (?:you |i )?(.+?),\s*(.+?)\s*$", r" \2, then \1 ", t)
    t = re.sub(r"^\s*(?!after\b)(.+?),?\s+\b(?:after(?! that| this| which)|once|as soon as)\b\s+(.+?)\s*$", r" \2, then \1 ", t)
    return re.sub(r"^\s*(.+?)[;,.]\s*(?:and )?(?:start|begin)(?:ning)? with (.+?)\s*$", r" \2, then \1 ", t)


_SEAT_WORD = r"(?:holes?|bores?|openings?|pockets?|recess(?:es)?|nests?|cavit(?:y|ies)|tray)"
_SEAT_ADJ = r"(?:" + "|".join(sorted(map(re.escape, _SIZE_WORDS), key=len, reverse=True)) + r"|extreme|m\d\d)"


def _seat_unit(unit: str, part: str) -> list[str]:
    w = re.findall(_SEAT_WORD, unit)
    if not w:
        return []
    word = w[-1]
    if word == "tray":
        return [f"put {part} in the tray"]
    kind = "bolt" if word.startswith(("hole", "bore", "opening")) else "nut"
    if re.search(r"\bwasher", part):
        kind = "washer"
    rules = []
    for a in re.findall(r"\b" + _SEAT_ADJ + r"\b", unit):
        rules += ["min", "max"] if a == "extreme" else [a if re.fullmatch(r"m\d\d", a) else _SIZE_WORDS[a]]
    sizes = MAIN_SIZES["bolt" if kind == "washer" else kind]
    pick = {"min": sizes[0], "mid": sizes[1], "max": sizes[-1]}
    out = []
    for r in rules or [None]:
        size = int(r[1:]) if r and re.fullmatch(r"m\d\d", r) else pick.get(r)
        if kind == "washer":
            out.append(f"put the washer over the m{size or 30} hole")
        elif size is None:
            named = re.search(r"\b(bolt|nut)s?\b", part)
            out.append(f"put {part if named else 'the ' + kind} in its {'hole' if kind == 'bolt' else 'pocket'}")
        else:
            out.append(f"put the m{size} {kind} in its {'hole' if kind == 'bolt' else 'pocket'}")
    return out


def _seat_first(t: str) -> str:
    """Seat-first phrasings name the seat and then the part: "fill the smallest bore with its bolt", "use the tray for
    the bolt", "cap the largest hole with the washer", "medium hex recess with the nut; ...", "the medium pocket comes
    first". Rewrite them part-first ("put the m16 bolt in its hole"); the seat's size picks the part."""
    def repl(m: re.Match) -> str:
        seats, part = m.group("seats"), m.group("part").strip()
        if re.search(r"\b(?:bolt|nut|washer)s?\b(?!\s+(?:round |hex |hexagonal )?" + _SEAT_WORD + ")", seats):
            return m.group(0)
        every = re.match(r"(?:the )?(?:each|every|all(?: the)?)\b", seats)
        kind = re.search(r"\b(bolt|nut)s?\b", part)
        if every and kind:
            return f"{m.group('lead')}put each {kind.group(1)} in its {'hole' if kind.group(1) == 'bolt' else 'pocket'}"
        units = [u for u in re.split(r",? and |, ", seats) if u.strip()]
        word = re.findall(_SEAT_WORD, seats)[-1]  # "the biggest and smallest round holes": the units share it
        out = [x for u in units for x in _seat_unit(u if re.search(_SEAT_WORD, u) else f"{u} {word}", part)]
        return f"{m.group('lead')}{' and '.join(out)}" if out else m.group(0)
    seat_np = r"(?P<seats>(?:the )?[\w ,-]*?\b" + _SEAT_WORD + r"(?: on the fixture)?)"
    # "fill the small pocket, small bore, ... in that order with their matching parts": the goals already follow
    # the text's order, so the phrase only hides the seat list from the rewrite below
    t = re.sub(r"\s+in (?:that|this|the (?:given|listed|same)) order(?=\s+(?:with|for)\b)", "", t)
    t = re.sub(r"(?:^|(?<=[.;]))\s*tray:\s*([^.;]+)", r" put \1 in the tray", t)
    t = re.sub(r"(?:^|(?<=[.;]))\s*fixture:\s*", " ", t)
    t = re.sub(r"(?P<lead>\b(?:fill|use|cap|plug|occupy|cover|and)\s+|(?<=[:;])\s*|(?:^|(?<=,))\s*(?=(?:the )?(?:\w+ )?" + _SEAT_WORD + r"\s+for\b))" + seat_np +
               r"\s+(?:with|for)\s+(?P<part>[^.;,]+?)(?=\s*(?:[.;,]|\band\b|\bthen\b|$))", repl, t)
    t = re.sub(r"\bthe (" + _SEAT_ADJ + r") (" + _SEAT_WORD + r") (?:comes|goes|is filled|gets filled) first\b",
               lambda m: "first " + " and ".join(_seat_unit(m.group(0), "the part")), t)
    return t


def _drop_negated(t: str) -> str:
    """Parts the instruction says to leave alone are not goals: drop "do not touch ...", "avoid ...", "but not ...",
    "... stay put" up to the end of the clause (the old split dropped everything after "leave", even "leave it in the tray")."""
    t = re.sub(r"\bthe (bolt|nut|washer) that (?:is not|isn't) the (larger|longer|bigger|wider|thicker|smaller|shorter|thinner)"
               r"(?: (?:one|bolt|nut|washer))?", lambda m: f"the {_OPPOSITE[m.group(2)]} {m.group(1)}", t)
    return _NEG_CLAUSE.sub(" ", _NEG_STAY.sub(" ", _NEG_TAIL.sub(" ", t)))


def _part_data(m: re.Match) -> dict:
    return {"q": m.group("q") or "a", "adj": (m.group("adj") or m.group("adj2") or "").strip(),
            "kind": m.group("kind"), "plural": bool(m.group("pl")) and not m.group("of"),
            "near": (m.group("dir"), m.group("ref")) if m.group("pos") else None}


def _mentions(text: str) -> tuple[list[_Mention], str]:
    t = _norm(text)
    t = re.sub(r"\bthe (bolt|nut) that is neither the \w+ nor the \w+", r"the medium-sized \1", t)
    t = re.sub(r"\bthe (bolt|nut) that is (?:(?:larger|bigger|longer) than one and (?:smaller|shorter) than the other|"
               r"(?:smaller|shorter) than one and (?:larger|bigger|longer) than the other)", r"the medium-sized \1", t)
    # "finish with the shortest": a bare size word takes the kind named last before it
    def _bare(m: re.Match) -> str:
        kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
        return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
    t = re.sub(r"\bless (long|large|big)\b", lambda m: {"long": "shorter"}.get(m.group(1), "smaller"), t)
    t = re.sub(r"\bthe (" + "|".join(w for w in _SIZE_WORDS if w.endswith(("est", "er")) and _SIZE_WORDS[w] != "mid") + r")\b(?=\s*(?:[.;,]|in |into |$))", _bare, t)

    # "the larger nut ..., then the smaller one": "one" is the kind named last before it.
    def _one(m: re.Match) -> str:
        kinds = re.findall(r"\b(bolt|nut|washer)s?\b", t[:m.start()])
        return f"the {m.group(1)} {kinds[-1]}" if kinds else m.group(0)
    t = re.sub(r"\bthe (\S+) one\b", _one, t)
    t = re.sub(r"\bof the (?:two|three) (?:bolt|nut|washer)s,\s*", "", t)
    t = _norm_sizes(t)
    # "seat the middle-sized nut before ...": the verb alone names the part's own seat
    t = re.sub(r"\bseat (the [^.;,]*?\b(?:bolt|nut)s?)\b(?![^.;]*\b(?:holes?|bores?|openings?|pockets?|recess(?:es)?|nests?|tray|"
               r"where|places?|spots?|seats?|through|over|on|onto)\b)", r"put \1 where it fits", t)
    t = _seat_first(t)
    t = _drop_negated(_expand_lists(re.sub(r"\beverything(?: on the table)?\b", "all the parts", t)))
    t = _reorder(t)
    t, specials = _special_seats(t)
    ms: list[_Mention] = []
    for m in _PART_RE.finditer(t):
        ms.append(_Mention(m.start(), "part", m.group(0), _part_data(m)))
    near_spans = [(m.start("pos"), m.end("pos")) for m in _PART_RE.finditer(t) if m.group("pos")]
    for m in _SEAT_RE.finditer(t):
        if any(a <= m.start() < b for a, b in near_spans):
            continue  # "the bolt nearer the tray": a position, not a seat
        word = m.group("seat")
        seat = ("tray" if word.startswith(("tray", "bin", "container")) else
                "hole" if word.startswith(("hole", "bore", "opening", "socket")) else "pocket")
        ms.append(_Mention(m.start(), "seat", seat))
    for m in re.finditer(r"§(\d+)§", t):
        sm = specials[int(m.group(1))]
        ms.append(_Mention(m.start(), "seat", sm.text, sm.data))
    ms.sort(key=lambda x: x.pos)
    return ms, t


def _select(m: _Mention, parts: list[ScenePart], used: set[str], tray_xy, robot_xy=(0.0, 0.0)) -> list[ScenePart]:
    kind = m.data["kind"]
    if kind in _GENERIC:
        cands = [p for p in parts if p.size in MAIN_SIZES[p.kind]]
    else:
        cands = [p for p in parts if p.kind == kind and p.size in MAIN_SIZES[kind]]
        if not cands:
            cands = [p for p in parts if p.kind == kind]
    if not cands:
        return []
    cands.sort(key=lambda p: p.size)
    q, adj = m.data["q"], m.data["adj"]
    count = 1
    if q in ("both", "the two", "all two"):
        count = 2
    elif q in ("all three", "the three"):
        count = 3
    elif q.split()[0] in ("all", "each", "every"):
        count = len(cands)
    elif m.data["plural"]:
        count = 2 if adj else len(cands)  # "the bolts" is every bolt; "the smaller bolts" stays two
    count = min(count, len(cands))
    if m.data["near"]:  # "the bolt nearer the tray / the robot", "whichever bolt is farther from the tray"
        way, ref = m.data["near"]
        x0, y0 = tray_xy if ref == "tray" else robot_xy
        cands.sort(key=lambda p: math.hypot(p.xy[0] - x0, p.xy[1] - y0), reverse=way.startswith(("far", "furth")))
        return cands[:count]
    if adj.startswith("m") and adj[1:].isdigit():
        exact = [p for p in cands if p.size == int(adj[1:])]
        return exact[:count] or cands[:1]
    rule = _SIZE_WORDS.get(adj)
    if rule == "min":
        return cands[:count]
    if rule == "max":
        return cands[-count:]
    if rule == "mid":  # the catalogue's middle size if it is there ("the medium nut" next to the large one)
        mid = [p for p in cands if p.size == MAIN_SIZES.get(p.kind, (0, 0, 0))[1]]
        return mid[:1] or [cands[len(cands) // 2]]
    if adj in ("other", "remaining", "next"):
        rest = [p for p in cands if p.name not in used]
        return rest[:count]
    if count >= len(cands):
        return cands
    # "the bolt" with several candidates: prefer one not already given a goal, then the largest.
    rest = [p for p in cands if p.name not in used] or cands
    return rest[-count:]


def parse(instruction: str, parts: list[ScenePart], tray_xy=(0.0, 0.0), robot_xy=(0.0, 0.0)) -> list[Goal]:
    ms, t_n = _mentions(instruction)
    text_n = _norm(instruction)
    first_pos: dict[str, int] = {}
    desc = bool(_DESC.search(_norm(instruction)))
    by_name = {p.name: p for p in parts}
    goals: list[Goal] = []
    used: set[str] = set()
    pending: list[ScenePart] = []
    last: list[ScenePart] = []
    washer_goal: Goal | None = None
    last_seat: str | None = None
    for m in ms:
        if m.kind == "part":
            sel = _select(m, parts, used | {p.name for p in pending}, tray_xy, robot_xy)
            if desc and len(sel) > 1:  # "all three bolts, the largest first"
                sel = sel[::-1]
            for p in sel:
                first_pos.setdefault(p.name, m.pos)
            pending += [p for p in sel if p not in pending]
            continue
        targets = pending or last  # "... and place it in the tray"
        last_seat = m.text
        if m.text == "through_washer":
            # A bolt through the washer: into the hole the washer covers, its head resting on it.
            washer = next((q for q in parts if q.kind == "washer" and q.size in MAIN_SIZES["washer"]), None)
            for p in targets:
                if p.kind != "bolt" or washer is None:
                    continue
                if washer_goal is None and not any(x.part == washer.name for x in goals):
                    # "the bolt through the washer into its hole": the washer goes over that hole first
                    washer_goal = Goal(washer.name, f"bore_m{p.size}")
                    goals.append(washer_goal)
                    used.add(washer.name)
                g = next((x for x in goals if x.part == p.name), None)
                if g is None:
                    g = Goal(p.name, washer_goal.seat if washer_goal else f"bore_m{p.size}")
                    goals.append(g)
                    used.add(p.name)
                g.on = washer.name
            if pending:
                last, pending = pending, []
            continue
        for p in targets:
            if m.text == "tray":
                g = Goal(p.name, "tray")
            elif m.text in ("hole", "pocket", "match"):
                # the seat that fits the part, whatever the instruction calls it ("socket" for a nut, "pocket" for a bolt)
                if p.kind == "bolt":
                    g = Goal(p.name, f"bore_m{p.size}")
                elif p.kind == "nut":
                    g = Goal(p.name, f"hex_m{p.size}")
                elif p.kind == "washer" and m.text == "hole":  # "put the washer on the hole": the M30 hole
                    g = washer_goal = Goal(p.name, "bore_m30")
                else:
                    continue
            elif m.text == "washer_hole":
                if p.kind == "bolt":  # "lower the bolt over the medium hole": a bolt only fits its own bore
                    g = Goal(p.name, f"bore_m{p.size}")
                    existing = next((x for x in goals if x.part == g.part), None)
                    if existing is not None:
                        goals.remove(existing)
                    goals.append(g)
                    used.add(p.name)
                    continue
                if p.kind != "washer":
                    continue
                if m.data.get("hole") == "min":
                    size = 16
                elif m.data.get("hole") == "bolt":
                    bolt = next((q for q in sorted(parts, key=lambda q: -q.size)
                                 if q.kind == "bolt" and q.size in MAIN_SIZES["bolt"]), None)
                    size = bolt.size if bolt is not None else 30
                elif m.data.get("hole") == "max":
                    size = 30
                else:
                    size = m.data["hole"]  # metric size named in the text
                g = Goal(p.name, f"bore_m{size}")
                washer_goal = g
            elif m.text == "washer_on_bolt":
                if p.kind != "washer":
                    continue
                bolt = None
                if m.data.get("np"):  # the bolt is named by size or position
                    pm = _PART_RE.search(m.data["np"])
                    sel_b = _select(_Mention(0, "part", pm.group(0), _part_data(pm)), parts, set(), tray_xy, robot_xy) if pm else []
                    bolt = sel_b[0] if sel_b else None
                if bolt is None:  # else the bolt this instruction stood up in the tray, else any bolt
                    bolt = next((by_name[x.part] for x in goals if x.pose == "standing" or (x.seat == "tray"
                                 and by_name[x.part].kind == "bolt" and _STAND.search(text_n))), None)
                    bolt = bolt or next((q for q in parts if q.kind == "bolt"), None)
                g = Goal(p.name, "", on=bolt.name if bolt else "")
            else:
                continue
            existing = next((x for x in goals if x.part == g.part), None)
            if existing is not None:
                if existing.on and not g.on and existing.seat == g.seat:
                    g.on = existing.on  # "...through the washer, into its hole": keep the washer under it
                goals.remove(existing)
            goals.append(g)
            used.add(p.name)
        if pending:
            last, pending = pending, []
    # "Put the washer in the tray, then the bolt": a trailing part takes the last seat named.
    if pending and last_seat is not None:
        for p in pending:
            seat = ("tray" if last_seat == "tray" else
                    f"bore_m{p.size}" if p.kind == "bolt" and last_seat in ("hole", "pocket", "match") else
                    f"hex_m{p.size}" if p.kind == "nut" and last_seat in ("hole", "pocket", "match") else "")
            if seat and not any(g.part == p.name for g in goals):
                goals.append(Goal(p.name, seat))
    # "Stand the bolt on its head in the tray" / "upright in the tray": the tray goal asks for it standing.
    tray_bolts = [g for g in goals if g.seat == "tray" and by_name.get(g.part) is not None and by_name[g.part].kind == "bolt"]
    if _STAND.search(text_n):
        for g in tray_bolts:
            if len(tray_bolts) > 1 or any(by_name[x.part].kind == "bolt" and x.seat.startswith("bore") for x in goals
                                          if x.part in by_name):  # only the tray bolt whose own clause says "stand"
                at = first_pos.get(g.part, 0)
                lo = max([k.end() for k in re.finditer(r"[,;.]| and | then | but ", t_n[:at])] or [0])
                hi = min([at + k.start() for k in re.finditer(r"[,;.]| and | then | but ", t_n[at:])] or [len(t_n)])
                if not _STAND.search(t_n[lo:hi]):
                    continue
            g.pose = "standing"
    # A bolt standing on a washer: "...stand the bolt in that hole through the washer".
    if washer_goal is not None:
        for g in goals:
            if g.part in by_name and by_name[g.part].kind == "bolt" and g.seat == washer_goal.seat and not g.on:
                g.on = washer_goal.part
        # The washer must be down before a bolt that goes through it; otherwise keep the text's order (an
        # ordered task such as "seat the nut first, then the washer and the bolt through it" counts nothing
        # placed out of turn).
        if washer_goal in goals:
            i = goals.index(washer_goal)
            j = next((k for k, g in enumerate(goals) if g.on == washer_goal.part), None)
            if j is not None and j < i:
                goals.insert(j, goals.pop(i))
    return goals

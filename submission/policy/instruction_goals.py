"""Team Astro instruction grounding: instruction text + visible parts -> ordered placement goals.

    goals = parse(instruction, parts, tray_xy)

`parts` are ScenePart(name, kind in {"bolt","nut","washer"}, size = metric number, xy). Returns Goal(part, seat, on,
pose) in execution order, with seats named like the fixture: "tray", "bore_m16|24|30", "hex_m24|30|36", or seat=""
with on=<bolt name> for a washer dropped over a standing bolt. Returns [] when the sentence cannot be grounded
unambiguously; the caller then relies on the VLM plan alone.

Pipeline: normalise synonyms -> split into clauses -> per clause find exclusion phrases ("keep X out", "X stays",
"except X") and placement phrases (part reference + seat) -> resolve references against the scene (kind, metric,
size rank, position relative to robot/tray, anaphora) -> order by the sentence, then by "until"/"after" cues and the
physical stack rule (a washer a bolt goes through is placed before that bolt).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

ROBOT_XY = (0.0, 0.0)
BORES = (16, 24, 30)
HEXES = (24, 30, 36)
BORE_MM = {20: 16, 28: 24, 35: 30}
HEX_MM = {41: 24, 51: 30, 60: 36}


def _washer_bore(size: int) -> int:
    """The bore a washer sits over: the largest bore it can cover (M33 washer -> 35 mm M30 hole)."""
    fits = [b for b in BORES if b <= size]
    return fits[-1] if fits else BORES[0]
KINDS = ("bolt", "nut", "washer")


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


_SYNONYMS = [
    (r"\bmachine screws?\b|\bscrews?\b", "bolt"),
    (r"\bflat (?:disc|ring)s?(?: with (?:a|the) hole in it)?\b|\bdiscs?\b|\brings?\b", "washer"),
    (r"\bhex(?:agonal)? nuts?\b", "nut"),
    (r"\b(?:hex(?:agonal)?|six-sided) (?:pocket|socket|recess|cavity)s?\b|\b(?:socket|recess|cavity|pocket)s?\b", "pocket"),
    (r"\b(?:round )?openings?\b|\bbores?\b|\bholes?\b", "hole"),
    (r"\b(?:catch )?tray(?: compartment)?\b", "tray"),
    (r"\bupright\b", "standing"),
    (r"\bsecond[- ](?:largest|biggest|longest|widest|smallest|shortest|narrowest)\b", "mid"),
    (r"\bmid-sized|middle|medium(?:-sized)?\b", "mid"),
    (r"\b(?:little|shorter|shortest|smaller|narrower|narrowest|smallest)\b", "small"),
    (r"\b(?:bigger|biggest|larger|largest|longer|longest|long|wider|widest|big|large)\b", "big"),
    (r"\bclosest\b|\bnearer\b|\bcloser\b", "nearest"),
    (r"\bfurther\b|\bfurthest\b|\bfarther\b", "farthest"),
]
_PLURAL = {"bolts": "bolt", "nuts": "nut", "washers": "washer", "holes": "hole", "pockets": "pocket"}


def _norm(text: str) -> str:
    t = " " + text.lower().replace("’", "'") + " "
    for pat, rep in _SYNONYMS:
        t = re.sub(pat, rep, t)
    t = re.sub(r"\b(bolts|nuts|washers|holes|pockets)\b", lambda m: _PLURAL[m.group(1)], t)
    # "the big and the small bolt" / "the m16 and m30 bolt" -> two full noun phrases
    t = re.sub(r"\bthe (\w+) and (?:the )?(\w+) (bolt|nut|washer)\b", r"the \1 \3 and the \2 \3", t)
    t = re.sub(r"\b(m\d+) and (m\d+) (bolt|nut|washer)\b", r"\1 \3 and the \2 \3", t)
    t = re.sub(r"\bthe (two|three) that (are|is) ", r"the \1 one that \2 ", t)
    t = re.sub(r"\bthe (small|big|mid) of the (?:two|three) (bolt|nut|washer)\b", r"the \1 \2", t)
    return re.sub(r"\s+", " ", t)


_NP = re.compile(
    r"\b(?P<det>the|a|an|one|every|each|all|both|two|three|that|this|its|their)?\s*"
    r"(?P<mods>(?:(?:two|three|other|remaining|small|big|mid|m\d+|standing|lying|leaning)\s+)*)"
    r"(?P<kind>bolt|nut|washer|one)\b"
    r"(?P<post>\s+(?:that (?:is|are) )?(?:not )?(?:nearest|farthest)(?: to| from)? the (?:robot|tray))?"
)
_SEAT = re.compile(
    r"\b(?P<mods>(?:(?:its|their|own|matching|the|a|that|small|big|mid|\d+ mm|(?:m\d+ |small |big |mid )?bolt's)\s+)*)"
    r"(?P<seat>tray|hole|pocket)\b"
    r"(?P<post>(?: (?:that|which) (?:matches|fits|takes) (?:its|their|it|them|the (?:m\d+ |small |big |mid )?bolt)(?: size)?"
    r"| of its (?:own )?size| for (?:the|that) (?:m\d+ |small |big |mid )?bolt| that matches their sizes?"
    r"| that match(?:es)? their sizes?)?)"
)
_EXCL_AFTER = re.compile(
    r"\b(?:keep|leave|skip|without moving|do not (?:touch|use|move|put|place|drop|insert|seat|pick)"
    r"|don't (?:touch|use|move|put|place|drop|insert|seat|pick)|never (?:move|touch|put|place|drop|insert|seat|pick)"
    r"|except|apart from|other than|not)\b"
)
_EXCL_BEFORE = re.compile(r"^\s*(?:stays?|remains?|is left|are left|stay put|stays put)\b|^\s*(?:and [^;,]*?)?stay\b")


class _Scene:
    def __init__(self, parts: list[ScenePart], tray_xy: tuple[float, float]):
        self.parts = parts
        self.tray_xy = tray_xy
        self.last: dict[str, ScenePart] = {}

    def of(self, kind: str) -> list[ScenePart]:
        return sorted((p for p in self.parts if p.kind == kind), key=lambda p: p.size)

    def dist(self, p: ScenePart, ref: str) -> float:
        q = ROBOT_XY if ref == "robot" else self.tray_xy
        return math.hypot(p.xy[0] - q[0], p.xy[1] - q[1])


def _rank(cands: list[ScenePart], word: str, n: int) -> list[ScenePart]:
    sizes = sorted({p.size for p in cands})
    if word == "small":
        keep = sizes[:n]
    elif word == "big":
        keep = sizes[-n:]
    else:  # mid
        keep = sizes[1:-1] if len(sizes) >= 3 else []
    return [p for p in cands if p.size in keep]


def _resolve(m: re.Match, kind_hint: str | None, sc: _Scene, excluded: set[str]) -> tuple[list[ScenePart], bool]:
    """Return (parts, definite). definite=False for 'a nut' / 'one bolt' (size chosen by the seat)."""
    det, mods, kind, post = (m.group("det") or ""), (m.group("mods") or "").split(), m.group("kind"), m.group("post") or ""
    if kind == "one":
        kind = kind_hint or ""
    if kind not in KINDS:
        return [], True
    if det in ("that", "this", "its") and not mods and kind in sc.last:
        return [sc.last[kind]], True
    cands = sc.of(kind)
    n = 2 if ("two" in mods or det == "two") else (3 if ("three" in mods or det == "three") else 1)
    plural = det in ("every", "each", "all", "both") or n > 1
    metric = [int(w[1:]) for w in mods if re.fullmatch(r"m\d+", w)]
    if metric:
        cands = [p for p in cands if p.size in metric]
    for w in mods:
        if w in ("small", "big", "mid"):
            cands = _rank(cands, w, n)
        if w in ("other", "remaining"):
            cands = [p for p in cands if p.name not in excluded]
    if post:
        ref = "robot" if "robot" in post else "tray"
        near = "nearest" in post
        best = (min if near else max)(cands, key=lambda p: sc.dist(p, ref)) if cands else None
        cands = [p for p in cands if p is not best] if " not " in post else ([best] if best else [])
    if not plural and len(cands) > 1:
        if det in ("a", "an", "one") and not mods:
            return cands, False
        remaining = [p for p in cands if p.name not in excluded]
        if len(remaining) == 1:
            return remaining, True
        return [], True  # ambiguous
    return cands, True


def _seat_size(mods: str, post: str, seat: str, sc: _Scene, part: ScenePart | None) -> int | None:
    table = BORES if seat == "hole" else HEXES
    mm = re.search(r"(\d+) mm", mods)
    if mm:
        return (BORE_MM if seat == "hole" else HEX_MM).get(int(mm.group(1)))
    ref = re.search(r"(?:(m\d+|small|big|mid) )?bolt", mods + " " + post)
    if ref and seat == "hole" and ("bolt's" in mods or "bolt" in post):
        bolts = sc.of("bolt")
        w = ref.group(1)
        if w and w.startswith("m"):
            bolts = [b for b in bolts if b.size == int(w[1:])]
        elif w:
            bolts = _rank(bolts, w, 1)
        elif "bolt" in sc.last:
            bolts = [sc.last["bolt"]]
        if len(bolts) == 1:
            sc.last["bolt"] = bolts[0]
            return bolts[0].size
        return None
    for w in ("small", "big", "mid"):
        if re.search(rf"\b{w}\b", mods):
            return {"small": table[0], "big": table[-1], "mid": table[1]}[w]
    if re.search(r"\bthat\b", mods) and seat == "hole" and "bore" in sc.last:
        return sc.last["bore"].size  # type: ignore[attr-defined]
    if part is not None and part.kind != "washer":
        return part.size
    if part is not None and re.search(r"\b(?:its|matching|own)\b|\bmatch(?:es)? (?:it|its)\b", mods + " " + post):
        return _washer_bore(part.size)
    return None


def _clauses(t: str) -> list[str]:
    t = re.sub(r"\b(then|after that|and only then|finally|finish by|before|until|while|once)\b", r"; \1", t)
    return [c.strip(" ,.") for c in re.split(r"[;:.]|, (?=and |but )", t) if c.strip(" ,.")]


def parse(instruction: str, parts: list[ScenePart], tray_xy: tuple[float, float]) -> list[Goal]:
    if not instruction or not parts:
        return []
    raw_low = instruction.lower()
    # Bail to Qwen on descending/ordered-list/generic-fixture/ambiguous-seat phrasings we should not override
    if re.search(
        r"\b(?:descending|largest to smallest|biggest to smallest|largest first|biggest first"
        r"|in the fixture|into the fixture|to the fixture|on the fixture"
        r"|comes first|extreme\s+(?:hex|bore|hole|pocket|recess)|different opening|different hole|different bore)\b",
        raw_low,
    ):
        return []
    sc = _Scene(list(parts), tuple(tray_xy))
    t = _norm(instruction)
    excluded: set[str] = set()
    placements: list[tuple[int, ScenePart, str, str, str]] = []  # (order key, part, seat, on, pose)
    last_kind: str | None = None
    has_matching_seats_global = bool(re.search(r"\bmatching seats?\b", t))
    has_matching_parts_global = bool(re.search(r"\b(?:matching parts?|parts? that fit)\b", t))
    until_swap = bool(re.search(r"\b(?:do not|don't|never)\b[^;]*\buntil\b", t))
    before_swap = bool(re.search(r"^\s*before\b", t)) and not until_swap
    after_swap = bool(re.search(r"^\s*\w+[^;]*\bafter\b(?! that)", t)) and not until_swap and not before_swap
    key = 0
    last_seat: re.Match | None = None
    clause_last: re.Match | None = None
    for clause in _clauses(t):
        if clause_last is not None:
            last_seat = clause_last
        if until_swap:
            clause = re.sub(r"\b(?:do not|don't|never)\s+", "", clause)
        nps = []
        for m in _NP.finditer(clause):
            if m.group("kind") != "one" or last_kind:
                kind = m.group("kind") if m.group("kind") != "one" else last_kind
                nps.append((m, kind))
                if m.group("kind") != "one":
                    last_kind = kind
        pos_spans = [(m.start("post"), m.end("post")) for m, _ in nps if m.group("post")]
        # "the bolt nearest the tray": that tray is a position reference, not a seat
        seats = [s for s in _SEAT.finditer(clause) if not any(a <= s.start() < b for a, b in pos_spans)]
        # Exclude the seat word itself (and any "for the <bolt>" modifier ONLY on "hole", NOT "use the tray for the bolt")
        seat_spans = [
            (s.start(), s.end() if s.group("seat") == "hole" else s.end("seat"))
            for s in seats
        ]
        clause_last = seats[-1] if seats else None
        # objects of "over the standing bolt" / "through the washer" are seats, not parts to move
        seat_spans += [(o.start(), o.end()) for o in re.finditer(
            r"\b(?:over|onto|around|on(?: top of)?|through)\s+(?:it|(?:the|that) (?:standing |m\d+ |small |big |mid )*(?:bolt|washer))\b(?!'s)", clause)]
        only = re.search(r"\bonly\b", clause) and re.search(r"\bnothing else\b", clause)
        used_seats: set[int] = set()
        # Handle seat-list phrasing: "Fill the small pocket, small bore, large pocket, and large bore ... with their matching parts."
        if not nps and seats and has_matching_parts_global and not _EXCL_AFTER.search(clause):
            for s in seats:
                sw = s.group("seat")
                if sw not in ("hole", "pocket"):
                    return []
                sz = _seat_size(s.group("mods") or "", s.group("post") or "", sw, sc, None)
                if sz is None:
                    return []
                p_kind = "bolt" if sw == "hole" else "nut"
                pick = [p for p in sc.of(p_kind) if p.size == sz and p.name not in excluded]
                if len(pick) != 1:
                    return []
                p = pick[0]
                seat_name = f"bore_m{sz}" if sw == "hole" else f"hex_m{sz}"
                placements.append((key, p, seat_name, "", ""))
                used_seats.add(s.start())
                key += 1
                sc.last[p.kind] = p
            continue
        for m, kind in nps:
            if any(a <= m.start() < b for a, b in seat_spans):
                continue  # "the hole for the small bolt": the bolt is a seat modifier, not a moved part
            before, after = clause[: m.start()], clause[m.end():]
            if re.match(r"\s*of\b", after) or re.search(r"\bof\s*$", before):
                continue  # partitive: "the smaller of the two bolts", "two of the three bolts", "one of the ..."
            excl = bool(re.search(
                r"(?:keep|leave|skip|without moving|do not (?:touch|use|move|put|place|drop|insert|seat|pick)"
                r"|don't (?:touch|use|move|put|place|drop|insert|seat|pick)"
                r"|never (?:move|touch|put|place|drop|insert|seat|pick)|except|apart from|other than|\bnot)\s*$",
                before.strip(),
            ))
            excl |= bool(re.search(r"(?:keep|leave|skip)\b[^;]*?\band\s*$", before.strip()))
            excl |= bool(_EXCL_BEFORE.search(after)) or bool(re.match(r"\s*(?:and the [\w ]+? )?stay", after))
            excl |= bool(re.match(r"\s*(?:on|out of) the (?:table|tray|fixture)\b", after)) and bool(re.search(r"\b(?:keep|leave)\b", before))
            got, definite = _resolve(m, kind, sc, excluded)
            if excl:
                excluded.update(p.name for p in got)
                continue
            if not got:
                if m.group("kind") == "one" and kind is None:
                    continue
                if m.group("det") in ("that", "its") or m.group("kind") == "one":
                    return []  # unresolved anaphora/possessive ("with its bolt") -> let Qwen decide
                return []
            # seat: first seat phrase after the reference in this clause, else the last one before it
            nxt = [s for s in seats if s.start() >= m.end()]
            prv = [s for s in seats if s.end() <= m.start()]
            # "Use the tray for the bolt and the matching hex recess for the nut": bind preceding "X for <part>"
            if prv and re.search(r"\bfor\s*$", before.strip()):
                s = prv[-1]
            else:
                s = nxt[0] if nxt else (prv[-1] if prv else None)
            if s is None and not seats and kind != "washer" or (s is None and re.search(r"\b(?:in|into) it\b", after)):
                s = last_seat  # "...: the two that are not nearest the tray" / "the washer goes in it"
            if s is not None:
                used_seats.add(s.start())
            on, pose = "", ""
            if kind == "washer" and re.search(r"\b(?:over|onto|around|on(?: top of)?)\s+(?:it|the (?:standing |m\d+ )?bolt)\b(?!'s)", after) \
                    and (s is None or s.start() > m.end() + after.find("bolt") + 4):
                bolts = [b for b in sc.of("bolt") if b.name not in [g[1].name for g in placements]]
                mb = re.search(r"m(\d+) bolt", after)
                if mb:
                    bolts = [b for b in bolts if b.size == int(mb.group(1))]
                elif "bolt" in sc.last:
                    bolts = [sc.last["bolt"]]
                if len(bolts) != 1:
                    return []
                for p in got:
                    placements.append((key, p, "", bolts[0].name, ""))
                    key += 1
                    sc.last[kind] = p
                continue
            through = bool(
                re.search(r"(?<!not )\bthrough (?:it|the washer)\b|\bwith the washer under\b", after)
                and not re.search(r"\bnot\s+through\b", after)
            )
            if s is None and through and kind == "bolt":
                w = [g for g in placements if g[1].kind == "washer" and g[2].startswith("bore_")]
                if not w:
                    return []
                for p in got:
                    placements.append((key, p, w[-1][2], w[-1][1].name, ""))
                    key += 1
                    sc.last["bolt"] = p
                continue
            if s is None:
                if "there" in after and placements:
                    s_seat = placements[-1][2]
                    for p in got:
                        placements.append((key, p, s_seat, "", ""))
                        key += 1
                    continue
                if has_matching_seats_global and definite and not seats:
                    ok_all = True
                    for p in got:
                        if p.kind == "bolt" and p.size in BORES:
                            placements.append((key, p, f"bore_m{p.size}", "", ""))
                        elif p.kind == "nut" and p.size in HEXES:
                            placements.append((key, p, f"hex_m{p.size}", "", ""))
                        elif p.kind == "washer":
                            placements.append((key, p, f"bore_m{_washer_bore(p.size)}", "", ""))
                        else:
                            ok_all = False
                            break
                        key += 1
                        sc.last[p.kind] = p
                    if ok_all:
                        continue
                if only:
                    continue
                if not definite:
                    continue
                return []
            seat_word, smods, spost = s.group("seat"), s.group("mods") or "", s.group("post") or ""
            through = bool(
                re.search(r"(?<!not )\bthrough (?:it|the washer)\b|\bwith the washer under\b", clause[m.end():])
                and not re.search(r"\bnot\s+through\b", clause[m.end():])
            )
            for p in (got if definite else []):
                if seat_word == "tray":
                    pose = "standing" if (p.kind == "bolt" and re.search(r"\bstand(?:ing)?\b.*\btray\b", clause)) else ""
                    placements.append((key, p, "tray", "", pose))
                elif seat_word == "hole":
                    sz = _seat_size(smods, spost, "hole", sc, p)
                    if sz is None and p.kind == "washer":
                        u = re.search(r"\b(?:use|choose|pick|take) the (small|big|mid)\b", t)
                        sz = {"small": BORES[0], "big": BORES[-1], "mid": BORES[1]}[u.group(1)] if u else None
                    if sz is None and through and "washer" in sc.last:
                        sz = p.size
                    if sz is None and p.kind == "bolt":
                        sz = p.size
                    if sz is None:
                        return []
                    wash = ""
                    if p.kind == "bolt" and through:
                        w = [g for g in placements if g[1].kind == "washer"]
                        if w:
                            wash = w[-1][1].name
                        elif "washer" in sc.last:
                            wash = sc.last["washer"].name
                        else:  # washer named later in the sentence: the main (largest) washer
                            ws = [x for x in sc.of("washer") if x.name not in excluded]
                            wash = ws[-1].name if ws else ""
                    placements.append((key, p, f"bore_m{sz}", wash, ""))
                    if p.kind == "washer":
                        sc.last["bore"] = ScenePart("", "bore", sz)
                elif seat_word == "pocket" and p.kind == "nut":
                    placements.append((key, p, f"hex_m{p.size}", "", ""))
                else:
                    return []
                key += 1
                sc.last[p.kind] = p
            if not definite:  # 'a nut' / 'one bolt': the seat's size picks the part
                sz = _seat_size(smods, spost, seat_word, sc, None)
                pick = [p for p in got if p.size == sz and p.name not in excluded]
                if len(pick) != 1:
                    return []
                p = pick[0]
                seat = "tray" if seat_word == "tray" else (f"bore_m{sz}" if seat_word == "hole" else f"hex_m{sz}")
                placements.append((key, p, seat, "", ""))
                key += 1
                sc.last[p.kind] = p
        # Safety guard: if a clause explicitly named a fixture seat ("hole"/"pocket") that went completely unbound
        # (and wasn't part of an exclusion clause), refuse to return a partial plan — let Qwen handle it!
        if seats and not any(s.start() in used_seats for s in seats) and not _EXCL_AFTER.search(clause):
            if any(s.group("seat") in ("hole", "pocket") for s in seats):
                return []

    # merge repeats of one part (e.g. "the small bolt ... that bolt through the washer"), keep first position
    merged: dict[str, list] = {}
    for k, p, seat, on, pose in placements:
        if p.name in excluded:
            continue
        if p.name in merged:
            g = merged[p.name]
            g[2] = seat or g[2]
            g[3] = on or g[3]
            continue
        merged[p.name] = [k, p, seat, on, pose]
    goals = sorted(merged.values(), key=lambda g: g[0])
    if until_swap or before_swap or after_swap:
        if len(goals) > 2:
            return []  # >2 goals with temporal swap: let Qwen order it instead of blindly reversing all
        goals.reverse()
    # stack rule: a washer that a bolt goes through comes first
    for g in list(goals):
        if g[1].kind == "bolt" and g[3] and g[3] in merged:
            w = merged[g[3]]
            if goals.index(w) > goals.index(g):
                goals.remove(w)
                goals.insert(goals.index(g), w)
    return [Goal(g[1].name, g[2], g[3], g[4]) for g in goals]

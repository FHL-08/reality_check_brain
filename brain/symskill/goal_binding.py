"""Natural-language instruction parsing and probabilistic scene-grounded goal binding.

The runtime receives ONE natural-language instruction string and nothing else: no task goals,
no descriptions, no seat IDs, no part IDs, no decoys, and no ordering metadata.

`parse_instruction_specification` parses that text into relational goal specifications over
perceived objects (part kind, size/spatial comparison selectors, seat relations, target posture,
and step ordering). `bind_goal_instances` performs joint probabilistic inference over perceived
scene objects using their existence probabilities, class posteriors, and pose posteriors.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, replace

import numpy as np

from brain.perception.part_catalog import PART_CLASSES, part_kind

# A factor-of-two posterior difference is weak evidence. Within that ambiguity band the planner's
# expected cost is allowed to choose; outside it the maximum posterior binding wins.
AMBIGUITY_LOG_ODDS = math.log(2.0)

# Static fixture CAD seat catalogues ordered smallest -> largest (never task metadata).
HEX_POCKET_SEATS = ("hex_m24", "hex_m30", "hex_m36")
BORE_SEATS = ("bore_m16", "bore_m24", "bore_m30")
# Static fixture-local tray centre (metres) from fixture CAD (FIXTURE_SEATS_LOCAL["tray"]["xy"]).
TRAY_LOCAL_XY = (-0.0735, 0.0)

# Nominal washer inner-hole diameter -> closest fixture bore diameter (static CAD matching).
_WASHER_MATCHING_BORE = {
    "washer_m16": "bore_m16",
    "washer_m20": "bore_m16",
    "washer_m33": "bore_m30",
}

_SIZE_RANK_TO_HEX = {
    "smallest": "hex_m24",
    "middle": "hex_m30",
    "largest": "hex_m36",
}

_SIZE_RANK_TO_BORE = {
    "smallest": "bore_m16",
    "middle": "bore_m24",
    "largest": "bore_m30",
}

_PART_SIZE_RE = re.compile(r"_m(\d+)(?:x(\d+))?$")


def class_size_mm(part_class: str) -> float:
    """Static CAD metric size (thread/nominal diameter in mm) for size comparisons within a kind."""
    m = _PART_SIZE_RE.search(part_class)
    if not m:
        raise ValueError(f"cannot determine nominal metric size for class {part_class!r}")
    return float(m.group(1))


def matching_seat_for_class(seat_relation: str, cls: str) -> str | None:
    """Resolve a public seat relation against a candidate catalogue class using static CAD only."""
    if cls not in PART_CLASSES:
        return None
    kind = part_kind(cls)
    if seat_relation == "":
        return ""
    if seat_relation == "tray":
        return "tray"
    if seat_relation == "matching_hex":
        if kind != "nut":
            return None
        seat = "hex_" + cls.removeprefix("nut_")
        return seat if seat in HEX_POCKET_SEATS else None
    if seat_relation == "matching_bore":
        if kind == "bolt":
            seat = "bore_" + cls.removeprefix("bolt_").split("x", 1)[0]
            return seat if seat in BORE_SEATS else None
        if kind == "washer":
            return _WASHER_MATCHING_BORE.get(cls)
        return None
    if seat_relation in HEX_POCKET_SEATS:
        expected = "nut_" + seat_relation.removeprefix("hex_")
        return seat_relation if cls == expected else None
    if seat_relation in BORE_SEATS:
        if kind == "bolt":
            prefix = "bolt_" + seat_relation.removeprefix("bore_") + "x"
            return seat_relation if cls.startswith(prefix) else None
        if kind == "washer":
            return seat_relation
        return None
    return None


@dataclass(frozen=True)
class InstructionSpec:
    """Strict public instruction boundary: one natural-language sentence + optional goal camera views."""

    instruction: str
    goal_frames: dict | None = None


@dataclass(frozen=True)
class GoalSpecification:
    """Relational goal specification over perceived objects (never truth part IDs)."""

    target_class: str | None = None
    seat: str = ""
    pose: str = ""
    order: int = 0
    instruction_evidence: tuple = ()
    part_kind: str = ""
    size_selector: str | None = None
    spatial_selector: tuple[str, str] | None = None
    quantifier: str = "one"
    excluded_kinds: tuple[str, ...] = ()
    on_kind: str = ""

    def effective_kind(self) -> str:
        if self.part_kind:
            return self.part_kind
        if self.target_class:
            return part_kind(self.target_class)
        return "any"


@dataclass(frozen=True)
class CandidateEvidence:
    object_id: str
    posterior: float
    class_probability: float
    existence: float
    expected_cost: float
    target_class: str = ""
    seat: str = ""


@dataclass(frozen=True)
class GoalBinding:
    goal_index: int
    target_class: str
    seat: str
    object_id: str | None
    posterior: float
    class_probability: float
    existence: float
    assignment_confidence: float
    expected_cost: float
    alternatives: tuple[CandidateEvidence, ...]


# ---------------------------------------------------------------------------
# Compositional natural-language instruction parser
# ---------------------------------------------------------------------------

_DEST_SEAT_PHRASE = (
    r"(?:"
    r"(?:the\s+|its\s+|their\s+|that\s+)?(?:own\s+|matching\s+|round\s+|hex(?:agonal)?\s+)?"
    r"(?:(?:smallest|smaller|small|largest|larger|large|biggest|bigger|big|medium-sized|mid-sized|middle-sized|medium|middle|second-largest|second-smallest)\s+)?"
    r"(?:hex(?:agonal)?\s+pockets?|hex(?:agonal)?\s+recess(?:es)?|pockets?|recess(?:es)?|round\s+holes?|holes?|bores?|sockets?|tray)"
    r"|(?:the\s+)?(?:standing\s+|upright\s+)?(?:shank\s+of\s+the\s+)?(?:bolts?|screws?)"
    r"|(?:the\s+)?(?:washers?|rings?)"
    r"|it|there"
    r")"
)

_SPATIAL_RE = re.compile(
    r"\b(?P<rel>nearest|nearer|closest|closer|farthest|farther|furthest|further)\s+"
    r"(?:(?:to|from)\s+)?(?:the\s+)?(?P<anchor>tray|robot(?:\s+base)?)\b"
)

_NEITHER_MIDDLE_RE = re.compile(
    r"\bneither\s+(?:the\s+)?(?:largest|biggest|longest|widest|smallest|shortest)\s+"
    r"nor\s+(?:the\s+)?(?:largest|biggest|longest|widest|smallest|shortest)\b"
)

_COMPARATIVE_ALL_SMALL_RE = re.compile(
    r"\b(?:smaller|shorter)\s+than\s+(?:both|all)\s+(?:of\s+)?(?:the\s+)?others?\b"
)
_COMPARATIVE_ALL_LARGE_RE = re.compile(
    r"\b(?:larger|bigger|longer|wider)\s+than\s+(?:both|all)\s+(?:of\s+)?(?:the\s+)?others?\b"
)

_EXCLUSION_CLAUSE_RE = re.compile(
    r"(?:\bdo\s+not\s+(?:touch|move)\b|\bdon't\s+(?:touch|move)\b|\bnot\s+part\s+of\s+this\b|"
    r"\bignore\b|\buntouched\b|\bstays?\b|"
    r"\bleave\b[^.;]*\b(?:on\s+the\s+table|alone|untouched|where\s+it\s+is|the\s+rest|everything\s+else|the\s+other)\b|"
    r"\bbut\s+not\b)"
)

_ACTION_VERB_RE = re.compile(
    r"\b(?:put|place|seat|drop|insert|move|carry|lay|set|stand|center|centre|cover|"
    r"fit|slide|thread|push|lower|sort|clear|take|pick|goes|go|belongs|rest|should\s+sit|should\s+end)\b"
)

_STANDING_POSE_RE = re.compile(
    r"\b(?:stand(?:ing)?|upright|on\s+its\s+head|head[- ]down|shank[- ]up|threads?\s+(?:pointing\s+)?up)\b"
)

_EXPLICIT_CLASS_RE_1 = re.compile(r"\b(bolt|nut|washer)[^.\n,;]{0,24}?\bm(\d+)(?:x(\d+))?\b")
_EXPLICIT_CLASS_RE_2 = re.compile(r"\bm(\d+)(?:x(\d+))?\s+(bolt|nut|washer)\b")

# Words that indicate an explicit ordering constraint between goals (excluding "shank first" etc.).
_ORDERING_RE = re.compile(
    r"(?:"
    r"(?:^|[\s.;])1\.\s+.*\b2\.\s+"
    r"|\bstep\s+1\b.*\bstep\s+2\b"
    r"|\bafter\s+that\b"
    r"|\bafterwards\b"
    r"|\bonce\s+that\s+is\s+done\b"
    r"|\bbefore\s+anything\s+else\b"
    r"|\bbefore\s+(?:you\s+)?(?:place|put|seat|insert|drop|move|set|stand|lay|fit|the\s+)"
    r"|\bfollowed\s+by\b"
    r"|\bthen\b"
    r"|(?<!\bshank\s)(?<!\bthreads\s)(?<!\bthread\s)(?<!\bhead\s)\bfirst\b"
    r")"
)


def _extract_explicit_classes(text: str) -> tuple[str, ...]:
    lower = text.lower()
    explicit = []
    matches = [(m.start(), m.groups()) for m in _EXPLICIT_CLASS_RE_1.finditer(lower)]
    matches += [
        (m.start(), (m.group(3), m.group(1), m.group(2))) for m in _EXPLICIT_CLASS_RE_2.finditer(lower)
    ]
    for _start, (shape, size, length) in sorted(matches):
        prefix = {"bolt": "bolt_m", "nut": "nut_m", "washer": "washer_m"}[shape]
        cls = prefix + size + (("x" + length) if shape == "bolt" and length else "")
        if cls in PART_CLASSES:
            explicit.append(cls)
        elif shape != "bolt" and prefix + size in PART_CLASSES:
            explicit.append(prefix + size)
    return tuple(dict.fromkeys(explicit))


def _kind_mentions(text: str) -> list[tuple[int, str, bool]]:
    """Return ordered `(pos, kind, is_plural)` mentions of physical parts (not seats like 'hex pocket')."""
    cleaned = re.sub(r"\bhex(?:agonal)?\s+(?:pockets?|recess(?:es)?)\b", " ", text)
    out = []
    for m in re.finditer(r"\b(bolts?|screws?|nuts?|washers?|rings?)\b", cleaned):
        tok = m.group(1)
        if tok.startswith(("bolt", "screw")):
            out.append((m.start(), "bolt", tok.endswith("s")))
        elif tok.startswith("nut"):
            out.append((m.start(), "nut", tok.endswith("s")))
        elif tok.startswith(("washer", "ring")):
            out.append((m.start(), "washer", tok.endswith("s")))
    return out


def _extract_size_selector(text: str) -> tuple[str | None, str]:
    """Extract canonical size selector (`smallest`, `middle`, `largest`, or None) and return residual text."""
    s = text
    if _NEITHER_MIDDLE_RE.search(s):
        return "middle", _NEITHER_MIDDLE_RE.sub(" ", s)
    if _COMPARATIVE_ALL_SMALL_RE.search(s):
        return "smallest", _COMPARATIVE_ALL_SMALL_RE.sub(" ", s)
    if _COMPARATIVE_ALL_LARGE_RE.search(s):
        return "largest", _COMPARATIVE_ALL_LARGE_RE.sub(" ", s)
    if re.search(
        r"\b(?:second-largest|second-smallest|mid-sized|middle-sized|medium-sized|medium|middle|intermediate)\b",
        s,
    ):
        s2 = re.sub(
            r"\b(?:second-largest|second-smallest|mid-sized|middle-sized|medium-sized|medium|middle|intermediate)\b",
            " ",
            s,
        )
        return "middle", s2
    small = re.search(
        r"\b(?:smallest|smaller|small|shortest|shorter|short|little|narrowest|narrower|thinnest|thinner)\b", s
    )
    large = re.search(
        r"\b(?:largest|larger|large|biggest|bigger|big|longest|longer|long|widest|wider|wide|tallest|taller|thickest|thicker)\b",
        s,
    )
    if small and not large:
        return "smallest", s
    if large and not small:
        return "largest", s
    if small and large:
        return ("smallest" if small.start() < large.start() else "largest"), s
    return None, s


def _extract_spatial_selector(text: str) -> tuple[tuple[str, str] | None, str]:
    """Extract spatial relation `(nearest|farthest, tray|robot)` and remove that span from text."""
    m = _SPATIAL_RE.search(text)
    if not m:
        return None, text
    rel_word = m.group("rel")
    rel = "nearest" if rel_word in ("nearest", "nearer", "closest", "closer") else "farthest"
    anchor = "tray" if m.group("anchor").startswith("tray") else "robot"
    cleaned = text[: m.start()] + " " + text[m.end() :]
    return (rel, anchor), cleaned


def _parse_seat_text(dest_text: str) -> tuple[str, str]:
    """Parse destination span into `(seat_relation, on_kind)`."""
    s = dest_text.strip()
    if not s:
        return "", ""

    on_kind = ""
    if re.search(r"\bthrough\s+(?:the\s+)?(?:washer|ring|it)\b", s):
        on_kind = "washer"
        s = re.sub(r"\bthrough\s+(?:the\s+)?(?:washer|ring|it)\b", " ", s)

    # Check explicit tray destination
    if re.search(r"\btray\b", s):
        return "tray", on_kind

    # Check hex pocket / recess destination
    if re.search(r"\b(?:hex(?:agonal)?\s+(?:pockets?|recess(?:es)?)|pockets?|recess(?:es)?)\b", s):
        size_sel, _ = _extract_size_selector(s)
        if size_sel in _SIZE_RANK_TO_HEX:
            return _SIZE_RANK_TO_HEX[size_sel], on_kind
        return "matching_hex", on_kind

    # Check bore / hole / socket destination
    if re.search(r"\b(?:round\s+holes?|holes?|bores?|sockets?)\b", s):
        if re.search(r"\b(?:bolt(?:'s)?|screw(?:'s)?)\b", s):
            return "matching_bore_of_bolt", on_kind
        size_sel, _ = _extract_size_selector(s)
        if size_sel in _SIZE_RANK_TO_BORE:
            return _SIZE_RANK_TO_BORE[size_sel], on_kind
        return "matching_bore", on_kind

    # Check washer-on-bolt stacking ("over the standing bolt", "around the bolt", "onto the bolt", "on the bolt")
    if re.search(r"\b(?:bolts?|screws?)\b", s):
        return "", "bolt"

    return "", on_kind


def _is_exclusion_clause(clause: str) -> bool:
    """True if clause tells the robot NOT to move a part (e.g. 'leave X on the table', 'X stays')."""
    return bool(_EXCLUSION_CLAUSE_RE.search(clause))


def _is_start_state_clause(clause: str, *, has_prior_goal: bool = False) -> bool:
    """True if clause only describes initial posture or a header with no placement directive."""
    if _ACTION_VERB_RE.search(clause):
        return False
    if re.search(r"\b(?:is\s+standing|stands?\s+on|is\s+resting|resting\s+on|lying\s+on)\b", clause):
        return True
    # Elliptical follow-up like "then the washer" after an active goal is NOT a start-state header.
    if has_prior_goal and _kind_mentions(clause):
        return False
    # Pure header without a destination verb or preposition, e.g. "two nuts, two hex pockets"
    return bool(
        not re.search(
            r"\b(?:in|into|onto|on|over|around|to|inside|through|tray|pocket|recess|hole|bore|socket)\b",
            clause,
        )
    )


def _split_top_level_clauses(text: str) -> list[str]:
    """Split an instruction sentence into ordered goal / exclusion clauses."""
    s = re.sub(r"\s+", " ", text.strip())
    # Protect decimal/step prefixes by converting numbered steps into explicit clause separators.
    s = re.sub(r"(?i)\bstep\s+\d+\s*:\s*", " ; ", s)
    s = re.sub(r"(?:^|\s)\d+\.\s+", " ; ", s)

    # Split on sentence punctuation (., ;, ?)
    raw_chunks = [c.strip() for c in re.split(r"[.;?]+", s) if c.strip()]

    # Handle colons carefully:
    colon_chunks = []
    for chunk in raw_chunks:
        if ":" not in chunk:
            colon_chunks.append(chunk)
            continue
        left, right = [p.strip() for p in chunk.split(":", 1)]
        ll = left.lower()
        # Start-state description, exclusion, or summary header before colon -> keep left for context/exclusion
        if (
            _is_exclusion_clause(ll)
            or re.search(r"\b(?:is\s+standing|stands?\s+on|is\s+resting|resting\s+on)\b", ll)
            or (re.search(r"\b(?:two|three)\b", ll) and not _ACTION_VERB_RE.search(ll))
        ):
            if left:
                colon_chunks.append(left)
            if right:
                colon_chunks.append(right)
        elif re.fullmatch(r"(?:the\s+)?tray", ll):
            # "Tray: the bolt goes in it." -> merge into one clause
            colon_chunks.append(f"{right} in the tray")
        else:
            # Compact pair like "Bolt: matching hole" -> keep together as one clause
            colon_chunks.append(f"{left} in {right}")

    # Split sequential connectives and multi-goal conjunctions
    clauses: list[str] = []
    seq_split = re.compile(
        r"(?i)"
        r"(?:,?\s*\band\s+after\s+that\b,?"
        r"|,?\s*\bafter\s+that\b,?"
        r"|,?\s*\band\s+once\s+that\s+is\s+done\b,?"
        r"|,?\s*\bonce\s+that\s+is\s+done\b,?"
        r"|,?\s*\band\s+then\b,?"
        r"|,?\s*\bthen\b,?"
        r"|\bbefore\s+(?:you\s+)?(?=(?:place|put|seat|insert|drop|move|set|stand|lay|fit|the\s+)))"
    )
    for chunk in colon_chunks:
        parts = [p.strip(" ,") for p in seq_split.split(chunk) if p.strip(" ,")]
        for part in parts:
            clauses.extend(_split_coordinated_clause(part))
    return [c for c in clauses if c]


def _has_destination(text: str) -> bool:
    """Whether a clause fragment contains an explicit placement destination."""
    s = _SPATIAL_RE.sub(" ", text.lower())
    # Strip posture/source phrases that use 'on'/'off' without being destinations
    s = re.sub(r"\bon\s+its\s+(?:head|edge|side)\b", " ", s)
    s = re.sub(r"\boff\s+the\s+table\b", " ", s)
    if re.search(r"\b(?:tray|pockets?|recess(?:es)?|holes?|bores?|sockets?)\b", s):
        return True
    if re.search(
        r"\b(?:over|around|onto|on)\s+(?:the\s+)?(?:standing\s+|upright\s+)?(?:shank\s+of\s+the\s+)?(?:bolts?|screws?)\b",
        s,
    ):
        return True
    return bool(re.search(r"\bthrough\s+(?:the\s+)?(?:washer|ring|it)\b", s))


def _split_coordinated_clause(clause: str) -> list[str]:
    """Split 'A and B', 'A, B', 'A, but not B' when both sides are distinct goal or exclusion clauses."""
    # Split trailing ", but not ..." into an exclusion clause
    m_but = re.search(r"(?i),?\s*\b(but\s+not\b.*)$", clause)
    if m_but:
        left = clause[: m_but.start()].strip(" ,")
        right = m_but.group(1).strip(" ,")
        return ([left] if left else []) + [right]

    # Split "X and leave Y on the table / alone"
    m_leave = re.search(
        r"(?i),?\s*\band\s+(leave\b.*\b(?:on\s+the\s+table|alone|where\s+it\s+is|the\s+rest|everything\s+else|the\s+other)\b.*)$",
        clause,
    )
    if m_leave:
        left = clause[: m_leave.start()].strip(" ,")
        right = m_leave.group(1).strip(" ,")
        out = []
        if left:
            out.extend(_split_coordinated_clause(left))
        out.append(right)
        return out

    # Split on ", and " or " and " when BOTH sides have a destination (two full goal clauses)
    for m in re.finditer(r"(?i)(?:,\s*and\s+|\s+and\s+)", clause):
        left = clause[: m.start()].strip(" ,")
        right = clause[m.end() :].strip(" ,")
        if not left or not right:
            continue
        # Do not split same-object pronoun chains like "move the bolt to the tray and stand it on its head"
        # or "take the washer over to the tray and leave it there"
        if re.match(r"(?i)^(?:stand|put|set|drop|insert|seat|place|leave|push|lay|fit|lower)\s+it\b", right):
            continue
        if _has_destination(left) and _has_destination(right):
            return _split_coordinated_clause(left) + _split_coordinated_clause(right)

    # Split compact comma-separated clauses like "Washer over the smallest hole, bolt in the tray"
    # or "Smaller washer over the smallest hole, larger washer in the tray"
    for m in re.finditer(r",\s+", clause):
        left = clause[: m.start()].strip(" ,")
        right = clause[m.end() :].strip(" ,")
        if not left or not right:
            continue
        # Protect "head down, shank up", "standing on its head, ...", "in the tray, standing on its head"
        if re.match(
            r"(?i)^(?:shank|threads?|head|standing|flat|upright|the\s+smallest\s+and\s+the\s+largest|the\s+smaller\s+one|which|so\s+it|please)\b",
            right,
        ):
            continue
        if _has_destination(left) and _has_destination(right):
            return _split_coordinated_clause(left) + _split_coordinated_clause(right)

    return [clause]


def _split_subject_and_destination(clause: str) -> tuple[str, str, bool]:
    """Split one goal clause into `(subject_text, dest_text, is_standing_pose)`.

    Protects spatial modifiers ('closest to the tray') and posture modifiers ('on its head')
    so they stay attached to the subject/pose rather than being misread as destinations.
    """
    low = clause.lower().strip()
    is_standing = bool(_STANDING_POSE_RE.search(low))

    # Reverse-order pattern: "cover <SEAT> with <PART>"
    m_cov = re.search(r"\bcover\s+(.+?)\s+with\s+(.+)$", low)
    if m_cov:
        return m_cov.group(2).strip(), m_cov.group(1).strip(), is_standing

    # Reverse-order pattern: "the tray is where the washer should end up"
    m_where = re.search(
        r"^(?:the\s+)?(tray)\s+is\s+where\s+(.+?)(?:\s+should\s+end\s+up|\s+goes|\s+belongs)?$", low
    )
    if m_where:
        return m_where.group(2).strip(), m_where.group(1).strip(), is_standing

    # Mask spatial modifiers so their 'to/from the tray/robot' isn't mistaken for the destination
    masked = low
    spatial_spans: list[tuple[int, int, str]] = []
    for m in _SPATIAL_RE.finditer(low):
        spatial_spans.append((m.start(), m.end(), m.group(0)))
        masked = masked[: m.start()] + (" " * (m.end() - m.start())) + masked[m.end() :]

    # Mask posture and source phrases ('on its head', 'on its edge', 'off the table')
    for pat in (
        r"\bon\s+its\s+(?:head|edge|side)\b",
        r"\boff\s+the\s+table\b",
        r"\bhead\s+down\b",
        r"\bshank\s+up\b",
        r"\bthreads?\s+(?:pointing\s+)?(?:up|down)\b",
        r"\b(?:shank|threads?)\s+first\b",
    ):
        for m in re.finditer(pat, masked):
            masked = masked[: m.start()] + (" " * (m.end() - m.start())) + masked[m.end() :]

    # Find the earliest destination preposition leading to a seat / target object
    dest_preps = re.compile(
        r"\b(?:into|inside|in|onto|on\s+top\s+of|on|over\s+to|down\s+over|over|around|to|through)\s+"
        r"(?=(?:the\s+|its\s+|their\s+|that\s+|his\s+|matching\s+|own\s+|it\b|there\b|"
        r"smallest|smaller|small|largest|larger|large|biggest|bigger|big|medium|mid-sized|middle|second-|"
        r"hex|round|tray|pocket|recess|hole|bore|socket|standing|upright|shank|bolt|screw|washer|ring))"
    )
    m_dest = dest_preps.search(masked)
    if m_dest:
        split_at = m_dest.start()
        # Re-insert any spatial phrases that appeared BEFORE split_at into subject_text
        subj = low[:split_at].strip()
        dest = low[split_at:].strip()
        # If any spatial phrase was inside low[:split_at], it's already in subj.
        # Strip trailing posture clauses that sit after 'in the tray' from dest? No, _parse_seat_text ignores them.
        return subj, dest, is_standing

    # Handle bare destination without preposition (e.g. "nut in first" -> "in")
    if re.search(r"\bin\b", masked):
        idx = masked.rfind(" in")
        if idx >= 0:
            return low[:idx].strip(), low[idx:].strip(), is_standing

    return low, "", is_standing


def _parse_subject_refs(
    subject_text: str, *, inherited_kind: str = "", excluded_kinds: tuple[str, ...] = ()
) -> list[dict]:
    """Parse a subject phrase into one or more part-reference dicts."""
    s = subject_text.strip()
    if not s:
        return []

    # Strip leading "of the two/three <kind>," prefix while remembering its kind
    context_kind = inherited_kind
    m_of = re.match(r"^(?:of\s+the\s+(?:two|three)\s+(bolts?|screws?|nuts?|washers?|rings?)\s*,?\s*)", s)
    if m_of:
        km = _kind_mentions(m_of.group(1))
        if km:
            context_kind = km[0][1]
        s = s[m_of.end() :].strip()

    # Check "everything except the <kind>"
    m_exc = re.search(r"\beverything\s+except\s+(?:the\s+)?(bolts?|screws?|nuts?|washers?|rings?)\b", s)
    if m_exc:
        km = _kind_mentions(m_exc.group(1))
        exc = tuple(sorted(set(excluded_kinds) | ({km[0][1]} if km else set())))
        return [
            {
                "kind": "any",
                "explicit_class": None,
                "size_selector": None,
                "spatial_selector": None,
                "quantifier": "all",
                "excluded_kinds": exc,
            }
        ]

    # Check "the other two parts" / "the other parts"
    if re.search(r"\bthe\s+other\s+(?:two\s+)?parts?\b", s) and not _kind_mentions(s):
        return [
            {
                "kind": "any",
                "explicit_class": None,
                "size_selector": None,
                "spatial_selector": None,
                "quantifier": "all",
                "excluded_kinds": excluded_kinds,
            }
        ]

    # Strip "of the two/three <kind>" suffix inside NP (e.g. "the larger of the two nuts")
    # while preserving the kind!
    m_of_mid = re.search(r"\bof\s+the\s+(?:two|three)\s+(bolts?|screws?|nuts?|washers?|rings?)\b", s)
    if m_of_mid:
        km = _kind_mentions(m_of_mid.group(1))
        if km:
            context_kind = km[0][1]
        s = s[: m_of_mid.start()] + " " + s[m_of_mid.end() :]

    # Check compound size pair on one kind: "the smallest and largest hex nuts", "the two outer-size nuts, the smallest and the largest"
    if re.search(r"\bouter-size\b", s) or (
        re.search(r"\b(?:smallest|smaller|shortest|shorter)\b", s)
        and re.search(r"\b(?:largest|larger|biggest|bigger|longest|longer)\b", s)
        and not _NEITHER_MIDDLE_RE.search(s)
    ):
        # Check if there are two distinct part phrases joined by "and" (e.g. "the smaller bolt and the larger bolt")
        # or a single plural noun ("the smallest and largest hex nuts")
        km = _kind_mentions(s)
        kind = km[0][1] if km else (context_kind or "any")
        small_pos = re.search(r"\b(?:smallest|smaller|shortest|shorter)\b", s)
        large_pos = re.search(r"\b(?:largest|larger|biggest|bigger|longest|longer)\b", s)
        order_pair = ["smallest", "largest"]
        if small_pos and large_pos and large_pos.start() < small_pos.start():
            order_pair = ["largest", "smallest"]
        return [
            {
                "kind": kind,
                "explicit_class": None,
                "size_selector": sel,
                "spatial_selector": None,
                "quantifier": "one",
                "excluded_kinds": (),
            }
            for sel in order_pair
        ]

    # Check compound subjects joined by "and": e.g. "both the bolt and the nut", "the washer and the bolt"
    # (only if NOT a verb chain like "pick up the bolt and put it")
    cleaned_pick = re.sub(r"\b(?:pick\s+up|find|take|grab)\s+", "", s)
    cleaned_pick = re.sub(
        r"\band\s+(?:put|drop|place|set|insert|seat|move|leave|stand|push)\s+(?:it|them)(?:\s+both)?\b",
        "",
        cleaned_pick,
    )
    km_all = _kind_mentions(cleaned_pick)
    if len(km_all) >= 2 and re.search(r"\band\b", cleaned_pick):
        # Strip correlative "both X and Y" before splitting so "both" doesn't duplicate X
        stripped_correl = re.sub(r"\bboth\s+(?=the\s+)", "", cleaned_pick)
        sub_phrases = [p.strip(" ,") for p in re.split(r"\band\b", stripped_correl) if p.strip(" ,")]
        if len(sub_phrases) >= 2 and all(_kind_mentions(p) for p in sub_phrases):
            refs = []
            for sp in sub_phrases:
                refs.extend(_parse_single_subject_ref(sp, context_kind=context_kind))
            if refs:
                return refs

    return _parse_single_subject_ref(cleaned_pick, context_kind=context_kind)


def _parse_single_subject_ref(s: str, *, context_kind: str = "") -> list[dict]:
    spatial_sel, s_nospat = _extract_spatial_selector(s)
    size_sel, s_nosize = _extract_size_selector(s_nospat)
    explicit = _extract_explicit_classes(s_nospat)
    explicit_cls = explicit[0] if len(explicit) == 1 else None

    km = _kind_mentions(s_nospat)
    if explicit_cls is not None:
        kind = part_kind(explicit_cls)
        is_plural = False
    elif km:
        kind = km[0][1]
        is_plural = any(pl for _, k, pl in km if k == kind)
    elif context_kind:
        kind = context_kind
        is_plural = False
    else:
        return []

    # Determine quantifier ("one" | "both" | "all")
    has_both = bool(re.search(r"\b(?:both|two)\b", s_nosize)) and size_sel is None and spatial_sel is None
    has_all = bool(re.search(r"\b(?:all|every|each)\b", s_nosize)) or (
        is_plural and size_sel is None and spatial_sel is None and not has_both
    )
    if has_both:
        return [
            {
                "kind": kind,
                "explicit_class": explicit_cls,
                "size_selector": None,
                "spatial_selector": None,
                "quantifier": "one",
                "excluded_kinds": (),
            },
            {
                "kind": kind,
                "explicit_class": explicit_cls,
                "size_selector": None,
                "spatial_selector": None,
                "quantifier": "one",
                "excluded_kinds": (),
            },
        ]
    return [
        {
            "kind": kind,
            "explicit_class": explicit_cls,
            "size_selector": size_sel,
            "spatial_selector": spatial_sel,
            "quantifier": "all" if has_all else "one",
            "excluded_kinds": (),
        }
    ]


def parse_instruction_specification(text: str) -> dict:
    """Parse one natural-language instruction string into relational goal specifications.

    Reads ONLY the natural-language sentence; uses no task goals, descriptions, seat IDs, or part IDs.
    """
    raw = str(text or "").strip()
    lower = raw.lower()
    shapes = tuple(dict.fromkeys(k for _, k, _ in _kind_mentions(lower)))
    explicit_classes = _extract_explicit_classes(lower)
    selectors = tuple(
        word
        for word in (
            "smallest",
            "smaller",
            "small",
            "largest",
            "larger",
            "bigger",
            "big",
            "short",
            "shorter",
            "shortest",
            "long",
            "longer",
            "longest",
            "widest",
            "mid-sized",
            "medium-sized",
            "middle-sized",
            "medium",
            "middle",
            "second-largest",
            "nearest",
            "nearer",
            "closest",
            "farthest",
            "farther",
            "furthest",
        )
        if re.search(rf"\b{re.escape(word)}\b", lower)
    )

    clauses = _split_top_level_clauses(raw)
    # First pass: collect any globally excluded kinds from exclusion clauses
    excluded_kinds: set[str] = set()
    active_clauses: list[str] = []
    for cl in clauses:
        cl_low = cl.lower()
        if _is_exclusion_clause(cl_low):
            for _, k, _ in _kind_mentions(cl_low):
                excluded_kinds.add(k)
            continue
        active_clauses.append(cl)

    goals: list[GoalSpecification] = []
    last_kind = ""
    last_seat = ""
    last_bore_seat = ""

    for cl in active_clauses:
        cl_low = cl.lower()
        if _is_start_state_clause(cl_low, has_prior_goal=bool(goals)):
            # Start-state prefix (e.g. "The nut is standing on its edge:") still sets pronoun antecedent.
            km_ctx = _kind_mentions(cl_low)
            if len(km_ctx) == 1:
                last_kind = km_ctx[0][1]
            continue
        subj_text, dest_text, is_standing = _split_subject_and_destination(cl)
        seat, on_kind = _parse_seat_text(dest_text)
        # Inherit specific bore seat when a bolt goes "through the washer [into the/that hole]"
        if on_kind == "washer" and seat in ("", "matching_bore"):
            seat = last_bore_seat if last_bore_seat else "matching_bore"
        # Elliptical second clause like "then the nut" or "then the washer" inherits previous seat
        if not seat and not on_kind and last_seat == "tray":
            seat = "tray"
        refs = _parse_subject_refs(
            subj_text,
            inherited_kind=last_kind,
            excluded_kinds=tuple(sorted(excluded_kinds)),
        )
        # Handle bare "put the nut in first" where seat defaulted empty for a nut/bolt
        for ref in refs:
            ref_seat = seat
            ref_kind = ref["kind"]
            if not ref_seat and not on_kind:
                if ref_kind == "nut":
                    ref_seat = "matching_hex"
                elif ref_kind == "bolt":
                    ref_seat = "matching_bore"
                elif last_seat:
                    ref_seat = last_seat
            pose = "standing" if (ref_kind == "bolt" and ref_seat == "tray" and is_standing) else ""
            evidence = tuple(
                x
                for x in (
                    ref["size_selector"],
                    f"{ref['spatial_selector'][0]}_{ref['spatial_selector'][1]}"
                    if ref["spatial_selector"]
                    else None,
                    ref["quantifier"] if ref["quantifier"] != "one" else None,
                )
                if x
            )
            goals.append(
                GoalSpecification(
                    target_class=ref["explicit_class"],
                    seat=ref_seat,
                    pose=pose,
                    order=len(goals),
                    instruction_evidence=evidence,
                    part_kind=ref_kind,
                    size_selector=ref["size_selector"],
                    spatial_selector=ref["spatial_selector"],
                    quantifier=ref["quantifier"],
                    excluded_kinds=ref["excluded_kinds"],
                    on_kind=on_kind,
                )
            )
            if ref_kind != "any":
                last_kind = ref_kind
            if ref_seat:
                last_seat = ref_seat
                if ref_seat in BORE_SEATS:
                    last_bore_seat = ref_seat

    ordered = bool(len(goals) >= 2 and _ORDERING_RE.search(lower))
    return {
        "goals": tuple(goals),
        "ordered": ordered,
        "shapes": shapes,
        "explicit_classes": explicit_classes,
        "selectors": selectors,
        "excluded_kinds": tuple(sorted(excluded_kinds)),
    }


def parse_goal_specification(spec: InstructionSpec) -> list[GoalSpecification]:
    """Parse one natural-language InstructionSpec into relational GoalSpecifications.

    Rejects raw task objects (anything other than `InstructionSpec`) at the runtime boundary.
    """
    if not isinstance(spec, InstructionSpec):
        raise TypeError("parse_goal_specification requires an InstructionSpec boundary object")
    parsed = parse_instruction_specification(spec.instruction)
    goals = list(parsed["goals"])
    if not goals:
        raise ValueError(f"could not parse any goal relation from instruction {spec.instruction!r}")
    return goals


# ---------------------------------------------------------------------------
# Probabilistic scene-grounded goal binding
# ---------------------------------------------------------------------------


def _normalized_distribution(obj) -> dict[str, float]:
    raw = dict(getattr(obj, "class_distribution", {}) or {})
    cleaned = {
        str(k): max(float(v), 0.0) for k, v in raw.items() if str(k) in PART_CLASSES and float(v) > 0.0
    }
    total = float(sum(cleaned.values()))
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in cleaned.items()}


def _kind_probability(dist: dict[str, float], kind: str, excluded_kinds: tuple[str, ...] = ()) -> float:
    if kind == "any":
        return float(sum(p for c, p in dist.items() if part_kind(c) not in excluded_kinds))
    return float(sum(p for c, p in dist.items() if part_kind(c) == kind))


def _size_selector_probability(obj, cls: str, goal: GoalSpecification, objects: list) -> float:
    """Exact posterior probability that `(obj, cls)` satisfies `goal.size_selector` among perceived objects.

    Uses each perceived object's existence probability and full class posterior — no hard thresholds.
    """
    sel = goal.size_selector
    if sel is None:
        return 1.0
    kind = goal.effective_kind()
    if kind == "any":
        kind = part_kind(cls)
    s_i = class_size_mm(cls)

    p_no_smaller = 1.0
    p_no_larger = 1.0
    p_neither_smaller_nor_larger = 1.0
    p_smallest = 1.0
    p_largest = 1.0

    for other in objects:
        if other.id == obj.id:
            continue
        e_j = float(np.clip(getattr(other, "existence_probability", 1.0), 0.0, 1.0))
        dist_j = _normalized_distribution(other)
        p_kind_j = _kind_probability(dist_j, kind, goal.excluded_kinds)
        p_absent_j = 1.0 - e_j * p_kind_j
        p_gt = 0.0
        p_eq = 0.0
        p_lt = 0.0
        for c_j, prob_j in dist_j.items():
            if part_kind(c_j) != kind:
                continue
            s_j = class_size_mm(c_j)
            if s_j > s_i:
                p_gt += e_j * prob_j
            elif s_j < s_i:
                p_lt += e_j * prob_j
            else:
                p_eq += e_j * prob_j
        p_smallest *= max(0.0, min(1.0, p_absent_j + p_gt + 0.5 * p_eq))
        p_largest *= max(0.0, min(1.0, p_absent_j + p_lt + 0.5 * p_eq))
        p_no_smaller *= max(0.0, min(1.0, 1.0 - p_lt))
        p_no_larger *= max(0.0, min(1.0, 1.0 - p_gt))
        p_neither_smaller_nor_larger *= max(0.0, min(1.0, 1.0 - p_lt - p_gt))

    if sel == "smallest":
        return float(p_smallest)
    if sel == "largest":
        return float(p_largest)
    if sel == "middle":
        # Exact inclusion-exclusion: P(>=1 strictly smaller AND >=1 strictly larger).
        return float(max(0.0, min(1.0, 1.0 - p_no_smaller - p_no_larger + p_neither_smaller_nor_larger)))
    return 1.0


def _anchor_xy_and_cov(scene, anchor: str) -> tuple[np.ndarray, np.ndarray] | None:
    if anchor == "robot":
        return np.zeros(2, dtype=np.float64), np.zeros((2, 2), dtype=np.float64)
    if anchor == "tray":
        fixture = next((o for o in scene.objects if o.id == "fixture"), None)
        if fixture is None:
            return None
        Tf = (
            fixture.pose.to_matrix()
            if hasattr(fixture.pose, "to_matrix")
            else np.asarray(fixture.pose, dtype=np.float64)
        )
        local = np.array([TRAY_LOCAL_XY[0], TRAY_LOCAL_XY[1], 0.0], dtype=np.float64)
        xy = (Tf[:3, :3] @ local + Tf[:3, 3])[:2]
        cov_f = np.asarray(getattr(fixture, "pose_covariance", np.zeros((6, 6))), dtype=np.float64)
        cov_xy = cov_f[:2, :2] if cov_f.shape == (6, 6) else np.zeros((2, 2), dtype=np.float64)
        return xy, cov_xy
    return None


def _radial_distance_mean_var(obj, anchor_xy: np.ndarray, anchor_cov: np.ndarray) -> tuple[float, float]:
    T = obj.pose.to_matrix() if hasattr(obj.pose, "to_matrix") else np.asarray(obj.pose, dtype=np.float64)
    diff = np.asarray(T[:2, 3], dtype=np.float64) - anchor_xy
    dist = float(np.linalg.norm(diff))
    cov = np.asarray(getattr(obj, "pose_covariance", np.zeros((6, 6))), dtype=np.float64)
    cov_xy = (cov[:2, :2] if cov.shape == (6, 6) else np.zeros((2, 2), dtype=np.float64)) + anchor_cov
    if dist > 1e-9:
        u = diff / dist
        var = float(max(u @ cov_xy @ u, 0.0))
    else:
        var = float(max(0.5 * np.trace(cov_xy), 0.0))
    return dist, var


def _spatial_selector_probability(obj, goal: GoalSpecification, scene, objects: list) -> float:
    """Exact Gaussian-propagated probability that `obj` is nearest/farthest to tray/robot among its kind."""
    if goal.spatial_selector is None:
        return 1.0
    rel, anchor = goal.spatial_selector
    anchor_info = _anchor_xy_and_cov(scene, anchor)
    if anchor_info is None:
        return 1.0
    anchor_xy, anchor_cov = anchor_info
    kind = goal.effective_kind()
    d_i, var_i = _radial_distance_mean_var(obj, anchor_xy, anchor_cov)

    prob = 1.0
    for other in objects:
        if other.id == obj.id:
            continue
        e_j = float(np.clip(getattr(other, "existence_probability", 1.0), 0.0, 1.0))
        dist_j = _normalized_distribution(other)
        p_kind_j = _kind_probability(dist_j, kind, goal.excluded_kinds)
        p_present = e_j * p_kind_j
        if p_present <= 0.0:
            continue
        d_j, var_j = _radial_distance_mean_var(other, anchor_xy, anchor_cov)
        sigma = math.sqrt(max(var_i + var_j, 1e-12))
        z = (d_j - d_i) / sigma if rel == "nearest" else (d_i - d_j) / sigma
        p_wins = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        prob *= max(0.0, min(1.0, (1.0 - p_present) + p_present * p_wins))
    return float(prob)


def expand_quantified_goals(goal_specifications, scene) -> list[GoalSpecification]:
    """Expand 'all'/'each' quantified goals against perceived objects in `scene` (never task metadata).

    An object is counted as belonging to the quantified set when its posterior probability of
    existing and matching the goal's kind/seat relation is at least 0.5.
    """
    objects = [o for o in scene.objects if o.id != "fixture"]
    expanded: list[GoalSpecification] = []
    for goal in goal_specifications:
        if goal.quantifier != "all":
            expanded.append(replace(goal, order=len(expanded)))
            continue
        kind = goal.effective_kind()
        count = 0
        for obj in objects:
            e_i = float(np.clip(getattr(obj, "existence_probability", 1.0), 0.0, 1.0))
            dist = _normalized_distribution(obj)
            compat_mass = 0.0
            for cls, prob in dist.items():
                if goal.target_class is not None and cls != goal.target_class:
                    continue
                if kind != "any" and part_kind(cls) != kind:
                    continue
                if part_kind(cls) in goal.excluded_kinds:
                    continue
                if matching_seat_for_class(goal.seat, cls) is None:
                    continue
                compat_mass += prob
            if e_i * compat_mass >= 0.5:
                count += 1
        for _ in range(max(1, count)):
            expanded.append(replace(goal, quantifier="one", order=len(expanded)))
    return expanded


def _bolt_bore_posterior(objects: list) -> dict[str, float]:
    """Posterior distribution over fixture bores matching perceived bolts in `objects`."""
    weights: dict[str, float] = {}
    for obj in objects:
        e = float(np.clip(getattr(obj, "existence_probability", 1.0), 0.0, 1.0))
        if e <= 0.0:
            continue
        for cls, prob in _normalized_distribution(obj).items():
            if part_kind(cls) != "bolt":
                continue
            seat = matching_seat_for_class("matching_bore", cls)
            if seat is not None:
                weights[seat] = max(weights.get(seat, 0.0), e * prob)
    total = float(sum(weights.values()))
    if total <= 0.0:
        return {}
    return {seat: w / total for seat, w in weights.items()}


def _goal_candidates(
    goal: GoalSpecification,
    scene,
    objects: list,
    cost_of=None,
    occupied_seats: set[str] | None = None,
) -> list[CandidateEvidence]:
    """Score every `(object, class, resolved_seat)` hypothesis under the scene posteriors."""
    kind = goal.effective_kind()
    bolt_bore_dist = _bolt_bore_posterior(objects) if goal.seat == "matching_bore_of_bolt" else None
    candidates: list[CandidateEvidence] = []
    for obj in objects:
        existence = float(np.clip(getattr(obj, "existence_probability", 1.0), 0.0, 1.0))
        if existence <= 0.0:
            continue
        dist = _normalized_distribution(obj)
        if not dist:
            continue
        p_spatial = _spatial_selector_probability(obj, goal, scene, objects)
        if p_spatial <= 0.0:
            continue
        per_obj: list[CandidateEvidence] = []
        for cls, class_prob in dist.items():
            if class_prob <= 1e-6:
                continue
            if goal.target_class is not None and cls != goal.target_class:
                continue
            if kind != "any" and part_kind(cls) != kind:
                continue
            if part_kind(cls) in goal.excluded_kinds:
                continue
            if bolt_bore_dist is not None:
                seat_options = [
                    (b_seat, b_prob)
                    for b_seat, b_prob in bolt_bore_dist.items()
                    if matching_seat_for_class(b_seat, cls) is not None
                ]
            else:
                resolved = matching_seat_for_class(goal.seat, cls)
                seat_options = [(resolved, 1.0)] if resolved is not None else []
            if occupied_seats and not goal.on_kind:
                seat_options = [(s, p) for s, p in seat_options if s == "tray" or s not in occupied_seats]
            if not seat_options:
                continue
            p_size = _size_selector_probability(obj, cls, goal, objects)
            for seat, p_seat in seat_options:
                posterior = existence * class_prob * p_size * p_spatial * p_seat
                if posterior <= 0.0:
                    continue
                expected_cost = float(cost_of(obj, seat)) if (cost_of is not None and seat) else 0.0
                per_obj.append(
                    CandidateEvidence(
                        obj.id,
                        posterior,
                        class_prob,
                        existence,
                        expected_cost,
                        target_class=cls,
                        seat=seat,
                    )
                )
        per_obj.sort(key=lambda c: (-c.posterior, c.expected_cost, c.target_class))
        candidates.extend(per_obj[:4])
    candidates.sort(key=lambda c: (-c.posterior, c.expected_cost, c.object_id, c.target_class))
    return candidates[:10]


def bind_goal_instances(
    goal_specifications,
    scene,
    cost_of=None,
    occupied_seats: set[str] | None = None,
) -> list[GoalBinding]:
    """Bind each relational goal specification to perceived instances via joint probabilistic inference.

    Never reads simulator truth or task metadata. Posterior combines existence probability, class
    posterior, exact size-order probability, and pose-uncertainty spatial-order probability.
    Assignments are injective over perceived instances (and over distinct non-tray seats when not
    stacking). Maximum joint posterior is primary; assignments inside `AMBIGUITY_LOG_ODDS` are
    ordered by expected manipulation cost.
    """
    goals = expand_quantified_goals(list(goal_specifications), scene)
    objects = [o for o in scene.objects if o.id != "fixture"]
    occupied = {str(s) for s in (occupied_seats or ()) if s and str(s) != "tray"}
    per_goal = [
        _goal_candidates(goal, scene, objects, cost_of=cost_of, occupied_seats=occupied) for goal in goals
    ]

    assignments = []
    if per_goal and all(per_goal):
        for combo in itertools.product(*per_goal):
            ids = [c.object_id for c in combo]
            if len(set(ids)) != len(ids):
                continue
            # Two non-stacking goals cannot share one hex pocket or bore hole.
            claimed_seats = [
                c.seat
                for g, c in zip(goals, combo, strict=True)
                if c.seat and c.seat != "tray" and not g.on_kind
            ]
            if len(set(claimed_seats)) != len(claimed_seats):
                continue
            log_posterior = sum(math.log(max(c.posterior, 1e-300)) for c in combo)
            expected_cost = sum(c.expected_cost for c in combo)
            assignments.append((log_posterior, expected_cost, combo))

    if assignments:
        best_log = max(a[0] for a in assignments)
        ambiguous = [a for a in assignments if best_log - a[0] <= AMBIGUITY_LOG_ODDS]
        min_cost = min(a[1] for a in ambiguous)
        cheapest = [a for a in ambiguous if abs(a[1] - min_cost) <= 1e-12]
        chosen = max(cheapest, key=lambda a: a[0])[2]
    else:
        chosen_list: list[CandidateEvidence | None] = [None] * len(goals)
        used_ids: set[str] = set()
        used_seats: set[str] = set(occupied)
        ranked: list[tuple[float, float, int, CandidateEvidence]] = []
        for idx_g, cands_g in enumerate(per_goal):
            for c_g in cands_g:
                ranked.append((float(c_g.posterior), -float(c_g.expected_cost), idx_g, c_g))
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3].object_id, item[3].target_class))
        for _post, _ncost, idx_g, c_g in ranked:
            if chosen_list[idx_g] is not None:
                continue
            if c_g.object_id in used_ids:
                continue
            need_seat = bool(c_g.seat and c_g.seat != "tray" and not goals[idx_g].on_kind)
            if need_seat and c_g.seat in used_seats:
                continue
            chosen_list[idx_g] = c_g
            used_ids.add(c_g.object_id)
            if need_seat:
                used_seats.add(c_g.seat)
        chosen = tuple(chosen_list)

    out = []
    for index, (goal, candidates) in enumerate(zip(goals, per_goal, strict=True)):
        selected = chosen[index] if index < len(chosen) else None
        mass = sum(c.posterior for c in candidates)
        if selected is None:
            fallback_cls = goal.target_class or goal.effective_kind()
            out.append(
                GoalBinding(index, fallback_cls, goal.seat, None, 0.0, 0.0, 0.0, 0.0, 0.0, tuple(candidates))
            )
            continue
        confidence = selected.posterior / mass if mass > 0.0 else 0.0
        out.append(
            GoalBinding(
                index,
                selected.target_class,
                selected.seat,
                selected.object_id,
                selected.posterior,
                selected.class_probability,
                selected.existence,
                confidence,
                selected.expected_cost,
                tuple(candidates),
            )
        )
    return out

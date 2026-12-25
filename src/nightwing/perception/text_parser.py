"""Caption -> structured detections.

This is the bridge between "what the camera saw" (free text from the simulator
or a VLM) and the structured world model the tracker and rules operate on.

Approach: anchor on object nouns. Every noun phrase that names something we
care about ("pickup truck", "F150", "person", "dog") becomes an anchor; the
text between neighbouring anchors is scanned for that anchor's attributes
(colour, make, action, location, clothing). It is deliberately simple, fast
(~20 µs per caption) and fully deterministic, which matters because it sits on
the real-time path for every frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from ..models import Detection
from . import lexicon as L

_FRAME_PREFIX = re.compile(r"^\s*(?:frame\s*#?\s*\d+\s*[:\-–]\s*)", re.I)
_TIME_PREFIX = re.compile(r"\btime:\s*\d{1,2}:\d{2}(?::\d{2})?\s*,?", re.I)
_PLATE = re.compile(r"\b([A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{3,4})\b")
_PLATE_GENERIC = re.compile(r"\bplate(?:\s+number)?\s*[:#]?\s*([A-Z0-9]{2,4}[ -]?[A-Z0-9]{2,4}[ -]?[A-Z0-9]{0,4})\b", re.I)


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_NOUN_RE = re.compile(rf"\b({_alt(list(L.OBJECT_NOUNS) + list(L.MODELS))})\b")
_COLOR_RE = re.compile(rf"\b({_alt(L.COLORS)})\b")
_MAKE_RE = re.compile(rf"\b({_alt(L.MAKES)})\b")
_ACTION_RES = [(canon, re.compile(rf"\b(?:{'|'.join(pats)})\b")) for canon, pats in L.ACTIONS.items()]
_GARMENT_RE = re.compile(
    rf"\b(?:in|wearing)\s+(?:a|an|the)?\s*((?:[a-z-]+\s+){{0,2}}?(?:{_alt(L.GARMENTS)}))\b"
)
_CARRY_RE = re.compile(r"\b(?:carrying|holding|with)\s+(?:a|an|the)?\s*((?:[a-z-]+\s+)?(?:ladder|backpack|bag|box|crowbar|torch|flashlight|bolt cutters?))\b")
_NOUNS_LONGEST_FIRST = sorted(L.OBJECT_NOUNS.items(), key=lambda kv: -len(kv[0]))
_NUM_RE = re.compile(rf"\b({_alt(L.NUMBER_WORDS)}|\d+)\s+(?:[a-z-]+\s+){{0,2}}$")


@dataclass
class _Anchor:
    start: int
    end: int
    text: str


class CaptionParser:
    """Parses captions into `Detection`s. Zone aliases come from the property map."""

    def __init__(self, zone_aliases: dict[str, list[str]] | None = None):
        aliases = zone_aliases if zone_aliases is not None else L.ZONE_ALIASES
        self._zone_lookup: dict[str, str] = {}
        for key, words in aliases.items():
            for w in words:
                self._zone_lookup.setdefault(w.lower(), key)
        self._zone_re = re.compile(rf"\b({_alt(self._zone_lookup)})\b") if self._zone_lookup else None

    @classmethod
    def for_property(cls, prop) -> CaptionParser:
        aliases: dict[str, list[str]] = {}
        for key, zone in prop.zones.items():
            words = list(L.ZONE_ALIASES.get(key, []))
            words += [zone.name.lower(), key.replace("_", " ")]
            aliases[key] = words
        return cls(aliases)

    # ------------------------------------------------------------------ public
    def parse(self, caption: str, frame_id: int = 0, ts: datetime | None = None) -> list[Detection]:
        ts = ts or datetime.now()
        raw = _FRAME_PREFIX.sub("", caption or "")
        raw = _TIME_PREFIX.sub("", raw)
        plates = [m.group(1) for m in _PLATE.finditer(raw)] or [m.group(1).strip() for m in _PLATE_GENERIC.finditer(raw)]
        text = raw.lower()
        conf = 0.9
        if any(k in text for k in L.LOW_VISIBILITY):
            conf -= 0.2      # applies to the whole frame

        detections: list[Detection] = []
        for sentence in re.split(r"[.;\n]+|\s-\s", text):
            sentence = sentence.strip()
            if sentence:
                # hedges ("possibly a person ...") only weaken the clause they appear in
                hedged = any(k in sentence for k in L.HEDGES)
                detections.extend(self._parse_sentence(sentence, frame_id, ts, conf - (0.15 if hedged else 0.0)))

        # "Location: Gate. Person loitering." - a caption that names exactly one place
        # lends it to objects whose own sentence did not mention one.
        caption_zones = {self._zone_lookup[m.group(1)] for m in self._zone_re.finditer(text)} if self._zone_re else set()
        if len(caption_zones) == 1:
            only = next(iter(caption_zones))
            for d in detections:
                if d.zone is None:
                    d.zone, d.zone_source = only, "caption"

        # attach plates to vehicles in order of appearance
        vehicles = [d for d in detections if d.object_class == "vehicle"]
        for det, plate in zip(vehicles, plates, strict=False):  # more vehicles than plates is normal
            det.plate = re.sub(r"\s+", " ", plate.upper().replace("-", " ")).strip()
        return detections

    def zone_in(self, text: str) -> str | None:
        if not self._zone_re:
            return None
        m = self._zone_re.search(text.lower())
        return self._zone_lookup[m.group(1)] if m else None

    # ----------------------------------------------------------------- internals
    def _parse_sentence(self, s: str, frame_id: int, ts: datetime, conf: float) -> list[Detection]:
        anchors = self._anchors(s)
        if not anchors:
            return []
        zone_hits = [(m.start(), self._zone_lookup[m.group(1)]) for m in self._zone_re.finditer(s)] if self._zone_re else []
        # zone words are not object anchors, but "garage" inside "garage door" etc. is fine
        out: list[Detection] = []
        for i, a in enumerate(anchors):
            prev_end = anchors[i - 1].end if i else 0
            next_start = anchors[i + 1].start if i + 1 < len(anchors) else len(s)
            pre = s[prev_end:a.start]
            post = s[a.end:next_start]

            if _negated(pre):
                continue
            if re.search(r"\b(?:carrying|holding|with|in)\s+(?:a|an|the)?\s*$", pre) and out and \
                    L.OBJECT_NOUNS.get(a.text, ("", ""))[0] in ("package", "object"):
                # "person carrying a box": the box is an attribute of the person, not a separate object
                out[-1].descriptors.append(f"carrying {a.text}")
                continue

            det = self._build(a, pre, post, frame_id, ts, conf)
            det.zone = self._pick_zone(a, zone_hits, next_start)
            det.zone_source = "caption" if det.zone else None
            det.text = s.strip()
            out.append(det)
        return out

    def _anchors(self, s: str) -> list[_Anchor]:
        raw = [_Anchor(m.start(), m.end(), m.group(1)) for m in _NOUN_RE.finditer(s)]
        # Drop nouns that are actually part of a zone phrase ("parking" in "car park" etc.)
        if self._zone_re:
            zone_spans = [(m.start(), m.end()) for m in self._zone_re.finditer(s)]
            raw = [a for a in raw if not any(zs <= a.start and a.end <= ze for zs, ze in zone_spans)]
        # Merge "f150 pickup truck" / "tesla model 3 sedan" into one anchor.
        merged: list[_Anchor] = []
        for a in raw:
            if merged:
                prev = merged[-1]
                gap = s[prev.end:a.start]
                both_vehicle = _is_vehicle(prev.text) and _is_vehicle(a.text)
                if both_vehicle and len(gap.strip().split()) <= 1 and "and" not in gap and "," not in gap:
                    merged[-1] = _Anchor(prev.start, a.end, s[prev.start:a.end])
                    continue
            merged.append(a)
        return merged

    def _build(self, a: _Anchor, pre: str, post: str, frame_id: int, ts: datetime, conf: float) -> Detection:
        phrase = a.text
        object_class, subtype, make, model = "object", None, None, None
        for word, (m_make, m_model, m_sub) in L.MODELS.items():
            if re.search(rf"\b{re.escape(word)}\b", phrase):
                make, model, subtype, object_class = m_make, m_model, m_sub, "vehicle"
                break
        if object_class == "object":
            # longest noun wins: "pickup truck" before "truck"; a model-implied subtype is kept
            for word, (cls, sub) in _NOUNS_LONGEST_FIRST:
                if re.search(rf"\b{re.escape(word)}\b", phrase):
                    object_class, subtype = cls, sub
                    break

        near_pre = pre[-40:]
        color = None
        cm = list(_COLOR_RE.finditer(near_pre))
        if cm:
            color = L.COLORS[cm[-1].group(1)]
        if make is None:
            mm = list(_MAKE_RE.finditer(near_pre + " " + phrase))
            if mm:
                make = L.MAKES[mm[-1].group(1)]

        action = _first_action(post) or _first_action(near_pre)
        if object_class == "hazard" and action is None:
            action = "burning"

        descriptors: list[str] = []
        if object_class == "person":
            for m in _GARMENT_RE.finditer(post):
                descriptors.append(_squash(m.group(1)))
            for m in _CARRY_RE.finditer(post):
                descriptors.append("carrying " + _squash(m.group(1)))
            if subtype == "guard" and "security uniform" not in descriptors:
                descriptors.append("security uniform")

        count = 1
        nm = _NUM_RE.search(pre[-30:])
        if nm:
            tok = nm.group(1)
            count = int(tok) if tok.isdigit() else L.NUMBER_WORDS.get(tok, 1)
        elif a.text.split()[-1] in L.PLURALS:
            count = 2

        return Detection(
            frame_id=frame_id, ts=ts, object_class=object_class, subtype=subtype, color=color,
            make=make, model=model, descriptors=descriptors, action=action, count=max(1, count),
            confidence=round(max(0.1, min(conf, 0.99)), 2),
        )

    @staticmethod
    def _pick_zone(a: _Anchor, zone_hits: list[tuple[int, str]], next_start: int) -> str | None:
        if not zone_hits:
            return None
        after = [z for pos, z in zone_hits if pos >= a.end]
        if after:
            return after[0]
        before = [z for pos, z in zone_hits if pos < a.start]
        return before[-1] if before else None


# ---------------------------------------------------------------------- helpers

def _is_vehicle(text: str) -> bool:
    if text in L.MODELS:
        return True
    cls = L.OBJECT_NOUNS.get(text)
    return bool(cls and cls[0] == "vehicle")


# When a clause mentions several verbs, keep the one that matters most for security.
_ACTION_SALIENCE = [
    "climbing", "tampering", "burning", "running", "loitering", "surveilling", "crouching",
    "delivering", "entering", "exiting", "parked", "walking", "standing", "carrying", "moving",
]


def _first_action(seg: str) -> str | None:
    found = {canon for canon, rx in _ACTION_RES if rx.search(seg)}
    return next((a for a in _ACTION_SALIENCE if a in found), None)


def _negated(pre: str) -> bool:
    tail = pre[-14:]
    return bool(re.search(r"\b(?:no|without|zero)\s+(?:[a-z]+\s+)?$", tail))


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def default_parser() -> CaptionParser:
    return CaptionParser()

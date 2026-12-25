"""Frame -> detections.

Text is the contract between perception and reasoning. A frame reaches the
perceiver with a description (from the simulator or from a VLM) and, when a
VLM was asked for JSON, a list of structured objects. Structured objects win
when present; the caption parser fills in anything they leave out.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..models import Detection, Frame
from . import lexicon as L
from .text_parser import CaptionParser

_KNOWN_CLASSES = {"vehicle", "person", "animal", "package", "hazard", "object"}


class Perceiver:
    def __init__(self, parser: CaptionParser):
        self.parser = parser

    def __call__(self, frame: Frame) -> list[Detection]:
        if frame.vlm_objects:
            objs, _ = sanitize_vlm_objects(frame.vlm_objects, frame.description)
            dets = [d for o in objs if (d := self.from_vlm_object(o, frame)) is not None]
            if dets:
                return dets
            if len(objs) < len(frame.vlm_objects):
                return []   # the VLM's objects were all rejected: trust its caption-level "nothing here"
        return self.parser.parse(frame.description, frame.frame_id, frame.ts)

    def from_vlm_object(self, obj: dict[str, Any], frame: Frame) -> Detection | None:
        """Normalise one VLM JSON object (any reasonable key names) into a Detection."""
        cls = str(obj.get("class") or obj.get("type") or obj.get("category") or "").lower().strip()
        # VLMs often answer "car" or "man" as the class; reuse the caption lexicon to map it
        if cls not in _KNOWN_CLASSES:
            hit = L.OBJECT_NOUNS.get(cls) or L.OBJECT_NOUNS.get(cls.rstrip("s"))
            if not hit:
                return None
            cls, sub = hit
            obj = {"subtype": sub, **obj}
        sub = obj.get("subtype") or None
        if sub:
            sub = str(sub).lower().replace(" ", "_")
            mapped = L.OBJECT_NOUNS.get(sub.replace("_", " "))
            sub = mapped[1] if mapped and mapped[1] else sub
        color = obj.get("color") or obj.get("colour")
        color = L.COLORS.get(str(color).lower()) if color else None
        make = obj.get("make")
        make = L.MAKES.get(str(make).lower(), str(make).title()) if make else None
        zone_hint = obj.get("location") or obj.get("zone") or ""
        zone = self.parser.zone_in(str(zone_hint)) if zone_hint else None
        action = obj.get("action") or obj.get("activity")
        action = _normalise_action(str(action)) if action else None
        conf = _number(obj.get("confidence"), 0.75)
        descriptors = obj.get("descriptors") or obj.get("clothing") or []
        if not isinstance(descriptors, list):
            descriptors = [descriptors]
        return Detection(
            frame_id=frame.frame_id, ts=frame.ts, object_class=cls, subtype=sub, color=color, make=make,
            model=_text(obj.get("model")), plate=_text(obj.get("plate")), descriptors=[str(d).lower() for d in descriptors][:3],
            action=action, count=max(1, int(_number(obj.get("count"), 1))), zone=zone, zone_source="caption" if zone else None,
            confidence=max(0.0, min(1.0, conf)), text=str(obj),
        )


def _number(value: Any, default: float) -> float:
    """VLMs put anything in a numeric field: "2", null, "several", NaN. Fall back rather than fail."""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return default
    return n if math.isfinite(n) else default


def _text(value: Any) -> str | None:
    """A scalar as text (a plate can come back as a number); lists, objects and blanks are dropped."""
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return str(value).strip() or None
    return None


_NEGATED_IN_CAPTION = {
    "vehicle": re.compile(r"\bno (?:vehicles?|cars?|trucks?|traffic)\b"),
    "person": re.compile(r"\bno (?:people|persons?|pedestrians?|one|humans?)\b|\bnobody\b"),
    "animal": re.compile(r"\bno (?:animals?|dogs?)\b"),
}


def sanitize_vlm_objects(objects: list[dict[str, Any]], caption: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Reject VLM objects that are clearly not observations.

    Observed with a 3B VLM on real footage:
      * schema echo - the prompt's template copied back ("vehicle|person|...", count 0)
      * self-contradiction - caption says "no vehicles visible" while the list has a car
      * empty claims - count 0 or confidence 0
    Returns (kept objects, reasons for each rejection).
    """
    text = (caption or "").lower()
    kept, rejected = [], []
    for o in objects:
        cls = str(o.get("class") or o.get("type") or "").lower()
        sub = str(o.get("subtype") or "")
        if "|" in cls or "|" in sub or "..." in sub:
            rejected.append("schema echo")
            continue
        count = _number(o.get("count", 1) or 0, 1)
        conf = _number(o.get("confidence"), 0.75)
        if count <= 0 or conf <= 0:
            rejected.append("empty claim")
            continue
        family = cls if cls in _NEGATED_IN_CAPTION else (L.OBJECT_NOUNS.get(cls, (None,))[0] or "")
        if family in _NEGATED_IN_CAPTION and _NEGATED_IN_CAPTION[family].search(text):
            rejected.append("contradicts caption")
            continue
        kept.append(o)
    return kept, rejected


def _normalise_action(action: str) -> str | None:
    from .text_parser import _first_action  # shared salience table

    a = action.lower().strip()
    if a in L.ACTIONS:
        return a
    return _first_action(a) or None

"""Entity resolution across frames.

A patrol drone does not see the property continuously: it looks at the main
gate for a minute, flies on, and comes back half an hour later. Classic
IoU-based multi-object tracking does not apply. Instead each detection is
matched to a known entity by *attribute compatibility* (colour, make, model,
plate, clothing) plus recency and place, which is how a human analyst would
say "that's the same blue F150 as this morning".

The tracker also owns the temporal facts the rules need:
  * dwell     - how long an entity has been continuously in one zone
  * visits    - distinct arrivals on site ("entered twice today")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ..models import Detection, Entity, Event, Visit
from ..site import PropertyMap

# Subtypes that may describe the same physical vehicle under different captions.
_SUBTYPE_GROUPS = [
    {"pickup_truck", "truck"},
    {"car", "sedan", "hatchback", "suv"},
    {"van", "box_truck", "truck"},
]


@dataclass
class TrackerConfig:
    # A gap longer than this resets the dwell clock for the entity's current zone.
    presence_gap_s: dict[str, float] = field(default_factory=lambda: {
        "person": 420, "vehicle": 2400, "package": 3600, "hazard": 1800, "animal": 900, "object": 1800,
    })
    # Absence longer than this starts a new visit even without an "entering" cue.
    visit_gap_s: dict[str, float] = field(default_factory=lambda: {
        "person": 2400, "vehicle": 3000, "package": 6 * 3600, "hazard": 3600, "animal": 3600, "object": 3600,
    })
    # Attribute-less detections may only attach to an entity seen this recently...
    weak_match_window_s: float = 900
    # ...unless that entity was stationary in the same zone and has not been seen leaving:
    # a parked car is still the same car after a 90-minute gap in coverage.
    stationary_match_s: dict[str, float] = field(default_factory=lambda: {
        "vehicle": 4 * 3600, "person": 1800, "package": 6 * 3600, "hazard": 3600, "animal": 900, "object": 3600,
    })
    stationary_actions: tuple[str, ...] = ("parked", "standing", "crouching", "loitering")


class Tracker:
    def __init__(self, prop: PropertyMap | None = None, config: TrackerConfig | None = None, namespace: str = ""):
        self.prop = prop
        self.namespace = namespace          # e.g. "@oak_park" keeps ids unique when several sources share an index
        self.cfg = config or TrackerConfig()
        self.entities: dict[str, Entity] = {}
        self._counters: dict[str, int] = {}
        self._history: dict[str, list[tuple[datetime, str | None]]] = {}
        self.merges: list[tuple[str, str]] = []      # (absorbed, survivor), for the index to replay
        # Candidate lookup so matching cost does not grow with every entity ever seen:
        #   attribute index -> entities sharing a colour/make/model/plate/garment with the detection
        #   recent          -> entities seen recently enough for an attribute-less match
        self._attr_index: dict[tuple[str, str, str], set[str]] = {}
        self._recent: dict[str, dict[str, datetime]] = {}
        self._now: datetime | None = None

    # -------------------------------------------------- continuing earlier work
    def start_after(self, counters: dict[str, int]) -> None:
        """Number new entities after the ids an index already holds, so runs never overwrite each other."""
        for prefix, n in counters.items():
            self._counters[prefix] = max(self._counters.get(prefix, 0), n)

    def restore(self, entities: list[Entity]) -> None:
        """Pick up known entities after a restart: a truck seen before it is still the same truck.

        Dwell clocks restart, because nobody was watching in between.
        """
        for ent in entities:
            self.entities[ent.entity_id] = ent
            self._index_entity(ent)
            self._recent.setdefault(ent.object_class, {})[ent.entity_id] = ent.last_seen

    def forget(self, before: datetime) -> int:
        """Drop entities not seen since `before`, so memory stays flat in a service that runs for months."""
        old = {eid for eid, e in self.entities.items() if e.last_seen < before}
        for eid in old:
            del self.entities[eid]
            self._history.pop(eid, None)
        for recent in self._recent.values():
            for eid in old & recent.keys():
                del recent[eid]
        for key in list(self._attr_index):
            self._attr_index[key] -= old
            if not self._attr_index[key]:
                del self._attr_index[key]
        return len(old)

    # ------------------------------------------------------------------ public
    def update(self, detections: list[Detection], ts: datetime) -> list[Event]:
        events: list[Event] = []
        claimed: set[str] = set()
        self._now = ts
        for det in detections:
            ent = self._match(det, ts, claimed)
            if ent is None:
                # Not announced yet: an entity is logged once a second frame confirms it,
                # so one-off hallucinations never reach the operator's log.
                ent = self._create(det, ts)
                events.extend(self._start_visit(ent, det, ts, first=True))
            else:
                events.extend(self._observe(ent, det, ts))
            det.entity_id = ent.entity_id
            claimed.add(ent.entity_id)
            self._index_entity(ent)
            self._recent.setdefault(ent.object_class, {})[ent.entity_id] = ts
            hist = self._history.setdefault(ent.entity_id, [])
            hist.append((ts, det.zone or ent.last_zone))
            if len(hist) > 400:
                del hist[: len(hist) - 400]
        return events

    def consolidate(self, window_s: float = 600, horizon_s: float | None = 7200) -> list[tuple[str, str]]:
        """Merge attribute-less fragments into the one strong entity they must be.

        At night the captioner often reports "a sedan" with no colour or badge. If
        that fragment was only ever seen where and when exactly one compatible,
        well-described entity was also seen (the owner's white Tesla parked in the
        lot), it is that entity. Ambiguous fragments are left alone.
        Returns the merges performed so stored rows can be relabelled.
        """
        merged: list[tuple[str, str]] = []
        now = self._now
        for frag in list(self.entities.values()):
            if _strength(frag) > 0 or frag.entity_id not in self._history:
                continue
            if horizon_s is not None and now is not None and (now - frag.last_seen).total_seconds() > horizon_s:
                continue  # settled long ago; re-checking old fragments is wasted work
            frag_hist = self._history[frag.entity_id]
            candidates = []
            for ent in self.entities.values():
                if ent is frag or ent.object_class != frag.object_class or _strength(ent) == 0:
                    continue
                if (frag.first_seen - ent.last_seen).total_seconds() > window_s:
                    continue  # last seen before the fragment appeared: cannot be co-located
                if not _subtype_ok(ent.subtype, frag.subtype):
                    continue
                if _garments(ent.descriptors) and _garments(frag.descriptors) and \
                        not (_garments(ent.descriptors) & _garments(frag.descriptors)):
                    continue
                if _co_located(frag_hist, self._history.get(ent.entity_id, []), window_s):
                    candidates.append(ent)
            if len(candidates) == 1:
                self._absorb(candidates[0], frag)
                merged.append((frag.entity_id, candidates[0].entity_id))
        self.merges.extend(merged)
        return merged

    def _absorb(self, keep: Entity, frag: Entity) -> None:
        keep.sightings += frag.sightings
        keep.first_seen = min(keep.first_seen, frag.first_seen)
        for v in frag.visits:
            near = next((kv for kv in keep.visits
                         if abs((kv.start - v.start).total_seconds()) < 900 or kv.start <= v.start <= kv.end), None)
            if near:
                near.start, near.end = min(near.start, v.start), max(near.end, v.end)
                near.frames += v.frames
            else:
                keep.visits.append(v)
        keep.visits.sort(key=lambda v: v.start)
        hist = sorted(self._history.get(keep.entity_id, []) + self._history.pop(frag.entity_id, []))
        self._history[keep.entity_id] = hist[-400:]
        del self.entities[frag.entity_id]
        self._recent.get(frag.object_class, {}).pop(frag.entity_id, None)
        for ids in self._attr_index.values():
            ids.discard(frag.entity_id)

    def get(self, entity_id: str) -> Entity | None:
        return self.entities.get(entity_id)

    def on_site(self, ts: datetime, object_class: str | None = None) -> list[Entity]:
        out = []
        for e in self.entities.values():
            if object_class and e.object_class != object_class:
                continue
            gap = self.cfg.visit_gap_s.get(e.object_class, 3600)
            if (ts - e.last_seen).total_seconds() <= gap and not self._departed(e):
                out.append(e)
        return out

    def visits_on(self, ent: Entity, day_start: datetime, day_end: datetime) -> list[Visit]:
        return [v for v in ent.visits if day_start <= v.start < day_end]

    # --------------------------------------------------------------- matching
    def _candidates(self, det: Detection, ts: datetime) -> list[Entity]:
        cls = det.object_class
        ids: set[str] = set()
        for key in _attr_keys(cls, det.color, det.make, det.model, det.plate, det.descriptors):
            ids |= self._attr_index.get(key, set())
        recent = self._recent.setdefault(cls, {})
        horizon = max(self.cfg.visit_gap_s.get(cls, 3600), self.cfg.weak_match_window_s,
                      self.cfg.stationary_match_s.get(cls, 3600))
        stale = [eid for eid, t in recent.items() if (ts - t).total_seconds() > horizon]
        for eid in stale:
            del recent[eid]
        ids |= recent.keys()
        return [self.entities[i] for i in ids if i in self.entities]

    def _index_entity(self, ent: Entity) -> None:
        for key in _attr_keys(ent.object_class, ent.color, ent.make, ent.model, ent.plate, ent.descriptors):
            self._attr_index.setdefault(key, set()).add(ent.entity_id)

    def _match(self, det: Detection, ts: datetime, claimed: set[str]) -> Entity | None:
        best: tuple[float, float, Entity] | None = None
        # oldest entity first, so a tie never depends on set order (which changes with every process)
        for ent in sorted(self._candidates(det, ts), key=lambda e: (e.first_seen, len(e.entity_id), e.entity_id)):
            if ent.entity_id in claimed or ent.object_class != det.object_class:
                continue
            if not _compatible(ent, det):
                continue
            score = _attribute_score(ent, det)
            age = (ts - ent.last_seen).total_seconds()
            if ent.subtype and det.subtype and ent.subtype == det.subtype:
                score_tiebreak = 0.25
            else:
                score_tiebreak = 0.0
            if score == 0:
                # No shared attributes: only accept a recent entity in the same place.
                same_place = det.zone is None or det.zone == ent.last_zone
                # A parked car in the same spot is the same car until we have seen it leave,
                # even if the IR caption no longer shows its colour or badge.
                stationary = (ent.object_class in ("package", "hazard") or
                              (bool(ent.actions) and ent.actions[-1] in self.cfg.stationary_actions)) and not _visit_closed(ent)
                window = (self.cfg.stationary_match_s.get(ent.object_class, 3600) if stationary
                          else self.cfg.weak_match_window_s)
                if age > window or not same_place:
                    continue
                score = 0.5
            elif det.zone and det.zone == ent.last_zone:
                score += 0.25
            score += score_tiebreak
            key = (score, -age)
            if best is None or key > (best[0], best[1]):
                best = (score, -age, ent)
        if best is None:
            return None
        # A plate or full make+model match is decisive; weaker matches need a reasonably fresh entity
        ent = best[2]
        if best[0] < 2 and (ts - ent.last_seen).total_seconds() > 6 * 3600 and det.object_class == "person":
            return None
        return ent

    def _create(self, det: Detection, ts: datetime) -> Entity:
        prefix = {"vehicle": "veh", "person": "per", "animal": "ani", "package": "pkg", "hazard": "haz"}.get(det.object_class, "obj")
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        ent = Entity(
            entity_id=f"{prefix}-{self._counters[prefix]:03d}{self.namespace}", object_class=det.object_class, subtype=det.subtype,
            color=det.color, make=det.make, model=det.model, plate=det.plate, descriptors=list(det.descriptors),
            first_seen=ts, last_seen=ts, last_zone=det.zone, zone_since=ts, sightings=1,
            actions=[det.action] if det.action else [],
        )
        if self.prop:
            ent.allowlisted = self.prop.allowlisted(ent)
            ent.watchlisted = self.prop.watchlisted(ent)
        self.entities[ent.entity_id] = ent
        return ent

    def _observe(self, ent: Entity, det: Detection, ts: datetime) -> list[Event]:
        events: list[Event] = []
        confirming = ent.sightings == 1
        gap = (ts - ent.last_seen).total_seconds()
        _enrich(ent, det)
        if self.prop:
            ent.allowlisted = ent.allowlisted or self.prop.allowlisted(ent)
            ent.watchlisted = ent.watchlisted or self.prop.watchlisted(ent)

        visit = ent.visits[-1] if ent.visits else None
        visit_gap = self.cfg.visit_gap_s.get(ent.object_class, 3600)
        reentered = det.action == "entering" and visit is not None and _visit_closed(ent) and gap > 60
        # a long coverage gap on something that sat still in the same spot is not a new visit
        still_there = (bool(ent.actions) and ent.actions[-1] in self.cfg.stationary_actions
                       and (det.zone is None or det.zone == ent.last_zone) and det.action != "entering")
        # ...and seeing something *leave* never starts a visit (you cannot arrive by exiting)
        leaving_open_visit = det.action == "exiting" and visit is not None and not _visit_closed(ent)
        if visit is None or (gap > visit_gap and not still_there and not leaving_open_visit) or reentered:
            events.extend(self._start_visit(ent, det, ts))
            visit = ent.visits[-1]

        if confirming:
            events.append(self._event(ent.first_seen, "new_entity", ent, det,
                                      f"{ent.label} first seen at {self._zname(ent.last_zone or det.zone)}, "
                                      f"{ent.first_seen:%H:%M}."))
        presence_gap = self.cfg.presence_gap_s.get(ent.object_class, 900)
        zone = det.zone or ent.last_zone
        if zone != ent.last_zone or gap > presence_gap:
            ent.zone_since = ts
            if zone and not events:
                events.append(self._event(ts, "sighting", ent, det, f"{ent.label} spotted at {self._zname(zone)}, {ts:%H:%M}."))
        ent.last_zone = zone
        ent.last_seen = ts
        ent.sightings += 1
        was_exiting = bool(ent.actions) and ent.actions[-1] == "exiting"
        if det.action and (not ent.actions or ent.actions[-1] != det.action):
            ent.actions.append(det.action)
            ent.actions = ent.actions[-12:]
        visit.end = ts
        visit.frames += 1
        if zone and (not visit.zones or visit.zones[-1] != zone):
            visit.zones.append(zone)
        if det.action == "exiting" and not was_exiting:
            events.append(self._event(ts, "departure", ent, det, f"{ent.label} leaving via {self._zname(zone)}, {ts:%H:%M}."))
        return events

    def _start_visit(self, ent: Entity, det: Detection, ts: datetime, first: bool = False) -> list[Event]:
        ent.visits.append(Visit(start=ts, end=ts, zones=[det.zone] if det.zone else [], frames=1))
        ent.zone_since = ts
        ent.last_zone = det.zone or ent.last_zone
        ent.last_seen = ts
        if first:
            return []
        n = len(ent.visits)
        return [self._event(ts, "arrival", ent, det,
                            f"{ent.label} arrived at {self._zname(det.zone)}, {ts:%H:%M} (visit {n}).")]

    def _departed(self, ent: Entity) -> bool:
        return _visit_closed(ent)

    def _event(self, ts: datetime, kind: str, ent: Entity, det: Detection, message: str) -> Event:
        return Event(ts=ts, kind=kind, message=message, entity_id=ent.entity_id, zone=det.zone or ent.last_zone,
                     frame_id=det.frame_id)

    def _zname(self, key: str | None) -> str:
        if self.prop:
            return self.prop.zone_name(key)
        return (key or "unknown area").replace("_", " ")


# ---------------------------------------------------------------------- helpers

def _attr_keys(cls: str, color, make, model, plate, descriptors) -> list[tuple[str, str, str]]:
    keys = [(cls, a, str(v).lower()) for a, v in (("color", color), ("make", make), ("model", model),
                                                  ("plate", plate.replace(" ", "") if plate else None)) if v]
    keys += [(cls, "desc", d) for d in _garments(descriptors or [])]
    return keys


def _strength(ent: Entity) -> int:
    """How identifiable an entity is: number of distinguishing attributes it carries."""
    n = sum(1 for a in (ent.color, ent.make, ent.model, ent.plate) if a)
    return n + len(_garments(ent.descriptors))


def _co_located(a: list[tuple[datetime, str | None]], b: list[tuple[datetime, str | None]], window_s: float) -> bool:
    """True if every sighting in `a` has a sighting in `b` at the same zone within `window_s`."""
    if not a or not b:
        return False
    for ts, zone in a:
        if not any(z == zone and abs((t - ts).total_seconds()) <= window_s for t, z in b):
            return False
    return True


def _visit_closed(ent: Entity) -> bool:
    return bool(ent.actions) and ent.actions[-1] == "exiting"


def _subtype_ok(a: str | None, b: str | None) -> bool:
    if a is None or b is None or a == b:
        return True
    return any(a in g and b in g for g in _SUBTYPE_GROUPS)


def _garments(descs: list[str]) -> set[str]:
    return {d for d in descs if not d.startswith("carrying ")}


def _compatible(ent: Entity, det: Detection) -> bool:
    for attr in ("color", "make", "model"):
        a, b = getattr(ent, attr), getattr(det, attr)
        if a and b and a.lower() != b.lower():
            return False
    if ent.plate and det.plate and ent.plate.replace(" ", "") != det.plate.replace(" ", ""):
        return False
    if not _subtype_ok(ent.subtype, det.subtype):
        return False
    if ent.object_class == "person":
        ga, gb = _garments(ent.descriptors), _garments(det.descriptors)
        if ga and gb and not (ga & gb):
            return False
    if ent.object_class in ("package", "hazard", "object") and det.zone and ent.last_zone and det.zone != ent.last_zone:
        return False  # static things do not move between zones
    return True


def _attribute_score(ent: Entity, det: Detection) -> float:
    score = 0.0
    if ent.plate and det.plate:
        score += 5
    for attr, w in (("model", 2.0), ("make", 1.0), ("color", 1.0)):
        a, b = getattr(ent, attr), getattr(det, attr)
        if a and b and a.lower() == b.lower():
            score += w
    if ent.object_class == "person":
        score += 1.5 * len(_garments(ent.descriptors) & _garments(det.descriptors))
    return score


def _enrich(ent: Entity, det: Detection) -> None:
    for attr in ("color", "make", "model", "plate"):
        if getattr(ent, attr) is None and getattr(det, attr):
            setattr(ent, attr, getattr(det, attr))
    if det.subtype and (ent.subtype is None or ent.subtype in ("car", "truck")) and det.subtype not in ("car", "truck"):
        ent.subtype = det.subtype
    for d in det.descriptors:
        if d not in ent.descriptors:
            ent.descriptors.append(d)

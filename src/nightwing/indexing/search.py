"""Query layer over the frame index.

Three ways in, from most to least structured:

1. `search(QueryFilter)`      exact filters on detections (class, colour, zone, time ...)
2. `natural("show all truck events after 10pm")`
                               a small rule-based parser turns plain English into a
                               QueryFilter, then results are grouped into *sightings*
3. `fulltext("ladder")`       FTS5 BM25 over the raw captions, the safety net for
                               anything the structured layer does not model

"Sightings" are what a person means by "events": consecutive detections of the
same entity collapsed into one row with a start/end time and frame list,
instead of forty near-identical frames.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..models import Severity
from ..perception import lexicon as L
from ..perception.text_parser import CaptionParser
from .store import FrameIndex, ts_parse, ts_str


@dataclass
class QueryFilter:
    object_class: str | None = None
    subtypes: list[str] | None = None
    color: str | None = None
    make: str | None = None
    model: str | None = None
    zone: str | None = None
    action: str | None = None
    entity_id: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    # detections the pipeline did not trust enough to track are hidden unless asked for
    min_confidence: float = 0.6

    def is_empty(self) -> bool:
        return all(v is None for k, v in self.__dict__.items() if k != "min_confidence")

    def describe(self) -> str:
        parts = [f"{k}={v:%H:%M}" if isinstance(v, datetime) else f"{k}={v}"
                 for k, v in self.__dict__.items() if v is not None and k != "min_confidence"]
        return ", ".join(parts) or "no filters"


@dataclass
class Sighting:
    entity_id: str | None
    label: str
    object_class: str
    start: datetime
    end: datetime
    zones: list[str]
    frames: int
    frame_ids: list[int]
    actions: list[str]
    sample: str
    subtype: str | None = None

    def line(self, zone_name=lambda z: z) -> str:
        span = f"{self.start:%H:%M}" if (self.end - self.start).total_seconds() < 60 else f"{self.start:%H:%M}-{self.end:%H:%M}"
        where = " -> ".join(zone_name(z) for z in self.zones) or "unknown area"
        acts = f" [{', '.join(self.actions)}]" if self.actions else ""
        kind = (self.subtype or "").replace("_", " ")
        label = f"{self.label} ({kind})" if kind and kind not in self.label.lower() else self.label
        return f"{span}  {label} at {where}{acts} ({self.frames} frames, e.g. #{self.frame_ids[0]})"


@dataclass
class ParsedQuery:
    intent: str                      # sightings | alerts | count | fulltext
    filter: QueryFilter = field(default_factory=QueryFilter)
    text: str = ""
    min_severity: Severity | None = None


class SearchEngine:
    """`focused=True` limits everything without an explicit start time to `FrameIndex.focus_start()`:
    the last 24 hours on a live index, no limit on a recorded one. The HTTP API passes False."""

    def __init__(self, index: FrameIndex, parser: CaptionParser | None = None, focused: bool = True):
        self.index = index
        self.parser = parser or CaptionParser()
        self.focused = focused

    def _start(self, start: datetime | None) -> datetime | None:
        return start or (self.index.focus_start() if self.focused else None)

    # ------------------------------------------------------------- structured
    def search(self, f: QueryFilter, limit: int = 5000) -> list[dict[str, Any]]:
        sql = ["SELECT d.*, fr.description FROM detections d JOIN frames fr ON fr.frame_id = d.frame_id WHERE 1=1"]
        args: list[Any] = []
        if f.object_class:
            sql.append("AND d.object_class = ?"); args.append(f.object_class)
        if f.subtypes:
            sql.append(f"AND d.subtype IN ({','.join('?' * len(f.subtypes))})"); args += f.subtypes
        for col in ("color", "make", "model", "zone", "action", "entity_id"):
            val = getattr(f, col)
            if val:
                sql.append(f"AND lower(d.{col}) = lower(?)"); args.append(val)
        if start := self._start(f.start):
            sql.append("AND d.ts >= ?"); args.append(ts_str(start))
        if f.end:
            sql.append("AND d.ts < ?"); args.append(ts_str(f.end))
        if f.min_confidence:
            sql.append("AND d.confidence >= ?"); args.append(f.min_confidence)
        sql.append("ORDER BY d.ts LIMIT ?"); args.append(limit)
        return [dict(r) for r in self.index.query(" ".join(sql), args)]

    def sightings(self, f: QueryFilter, gap_s: float = 600, limit: int = 5000) -> list[Sighting]:
        rows = self.search(f, limit=limit)
        groups: dict[str, list[dict]] = {}
        out: list[Sighting] = []
        for r in rows:
            key = r["entity_id"] or f"anon-{r['id']}"
            g = groups.get(key)
            if g and (ts_parse(r["ts"]) - ts_parse(g[-1]["ts"])).total_seconds() > gap_s:
                out.append(self._to_sighting(g))
                g = None
            if g is None:
                groups[key] = [r]
            else:
                g.append(r)
        out.extend(self._to_sighting(g) for g in groups.values())
        out.sort(key=lambda s: s.start)
        # entity labels evolve as attributes get filled in; show the final one
        labels = {r["entity_id"]: r["label"] for r in self.index.query("SELECT entity_id, label FROM entities")}
        for s in out:
            if s.entity_id in labels:
                s.label = labels[s.entity_id]
        return out

    @staticmethod
    def _to_sighting(rows: list[dict]) -> Sighting:
        zones: list[str] = []
        actions: list[str] = []
        for r in rows:
            if r["zone"] and (not zones or zones[-1] != r["zone"]):
                zones.append(r["zone"])
            if r["action"] and r["action"] not in actions:
                actions.append(r["action"])
        frame_ids = [r["frame_id"] for r in rows]
        return Sighting(
            entity_id=rows[0]["entity_id"], label=rows[-1]["label"], object_class=rows[0]["object_class"],
            start=ts_parse(rows[0]["ts"]), end=ts_parse(rows[-1]["ts"]), zones=zones, frames=len(set(frame_ids)),
            frame_ids=sorted(set(frame_ids)), actions=actions, sample=rows[0]["description"],
            subtype=next((r["subtype"] for r in reversed(rows) if r["subtype"]), None),
        )

    # -------------------------------------------------------------- full text
    def fulltext(self, text: str, start: datetime | None = None, end: datetime | None = None,
                 limit: int = 20) -> list[dict[str, Any]]:
        terms = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = ("SELECT f.frame_id, f.ts, f.camera_zone, snippet(frames_fts, 0, '[', ']', ' ... ', 12) AS snippet, "
               "bm25(frames_fts) AS score FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid "
               "WHERE frames_fts MATCH ?")
        args: list[Any] = [match]
        if start := self._start(start):
            sql += " AND f.ts >= ?"; args.append(ts_str(start))
        if end:
            sql += " AND f.ts < ?"; args.append(ts_str(end))
        sql += " ORDER BY score LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.index.query(sql, args)]

    # ------------------------------------------------------------------ other
    def alerts(self, min_severity: Severity | str | None = None, start: datetime | None = None,
               end: datetime | None = None, category: str | None = None, limit: int = 1000, offset: int = 0,
               newest_first: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM alerts WHERE 1=1"
        args: list[Any] = []
        start = self._start(start)
        if min_severity:
            sql += " AND severity_rank >= ?"; args.append(Severity.parse(min_severity).rank)
        if start:
            sql += " AND ts >= ?"; args.append(ts_str(start))
        if end:
            sql += " AND ts < ?"; args.append(ts_str(end))
        if category:
            sql += " AND category = ?"; args.append(category)
        sql += " ORDER BY ts DESC, alert_id DESC" if newest_first else " ORDER BY ts, alert_id"
        sql += " LIMIT ? OFFSET ?"
        args += [limit, offset]
        rows = [dict(r) for r in self.index.query(sql, args)]
        for r in rows:
            r["frame_ids"] = json.loads(r["frame_ids"] or "[]")
        return rows

    def entities(self, object_class: str | None = None) -> list[dict[str, Any]]:
        since = self._start(None)
        sql, args = "SELECT * FROM entities WHERE 1=1", []
        if object_class:
            sql += " AND object_class = ?"; args.append(object_class)
        if since:
            sql += " AND last_seen >= ?"; args.append(ts_str(since))
        return [decode_entity(r, since) for r in self.index.query(sql + " ORDER BY first_seen", args)]

    def entity(self, entity_id: str) -> dict[str, Any] | None:
        rows = self.index.query("SELECT * FROM entities WHERE entity_id = ?", (entity_id,))
        return decode_entity(rows[0], self._start(None)) if rows else None

    def resolve_entity(self, text: str) -> list[dict[str, Any]]:
        """Entities matching a free-text description such as 'blue F150' or 'person in a hoodie'."""
        probe = self.parser.parse(text)
        ents = self.entities()
        if not probe:
            words = set(re.findall(r"[a-z0-9]+", text.lower()))
            return [e for e in ents if words & set(re.findall(r"[a-z0-9]+", (e["label"] or "").lower()))]
        p = probe[0]
        out = []
        for e in ents:
            if e["object_class"] != p.object_class:
                continue
            ok = all(not getattr(p, a) or (e[a] or "").lower() == getattr(p, a).lower() for a in ("color", "make", "model"))
            if p.subtype and e["subtype"] and p.subtype not in ("car", "truck") and p.subtype != e["subtype"]:
                ok = False
            if p.descriptors and not set(p.descriptors) & set(e["descriptors"]):
                ok = False
            if ok:
                out.append(e)
        return out

    def frame(self, frame_id: int) -> dict[str, Any] | None:
        rows = self.index.query("SELECT * FROM frames WHERE frame_id = ?", (frame_id,))
        if not rows:
            return None
        fr = dict(rows[0])
        fr["detections"] = [dict(r) for r in self.index.query(
            "SELECT object_class, label, action, zone, zone_source, entity_id, confidence FROM detections WHERE frame_id=?",
            (frame_id,))]
        tel = self.index.query("SELECT * FROM telemetry WHERE ts <= ? ORDER BY ts DESC LIMIT 1", (fr["ts"],))
        fr["telemetry"] = dict(tel[0]) if tel else None
        return fr

    def stats(self, start: datetime | None = None, end: datetime | None = None) -> dict[str, Any]:
        where, args = _range("ts", self._start(start), end)
        by_class = {r[0]: r[1] for r in self.index.query(
            f"SELECT object_class, COUNT(DISTINCT entity_id) FROM detections {where} GROUP BY object_class", args)}
        by_zone = {r[0]: r[1] for r in self.index.query(
            f"SELECT zone, COUNT(*) FROM detections {where} GROUP BY zone ORDER BY 2 DESC", args)}
        frames = self.index.query(f"SELECT COUNT(*), COUNT(DISTINCT mission_id) FROM frames {where}", args)[0]
        alerts = {r[0]: r[1] for r in self.index.query(
            f"SELECT severity, COUNT(*) FROM alerts {where} GROUP BY severity", args)}
        return {"frames": frames[0], "missions": frames[1], "entities_by_class": by_class,
                "detections_by_zone": by_zone, "alerts_by_severity": alerts}

    # --------------------------------------------------------------- natural
    def parse_query(self, q: str) -> ParsedQuery:
        return NLQueryParser(self.parser, self._day_start()).parse(q)

    def natural(self, q: str) -> tuple[ParsedQuery, list[Any]]:
        pq = self.parse_query(q)
        if pq.intent == "alerts":
            return pq, self.alerts(pq.min_severity, pq.filter.start, pq.filter.end)
        if pq.intent == "fulltext":
            return pq, self.fulltext(pq.text, pq.filter.start, pq.filter.end)
        res = self.sightings(pq.filter)
        if not res and pq.text:
            pq.intent = "fulltext"
            return pq, self.fulltext(pq.text, pq.filter.start, pq.filter.end)
        return pq, res

    def _day_start(self) -> datetime | None:
        v = self.index.get_meta("day_start")
        if v:
            return datetime.fromisoformat(v)
        span = self.index.time_span()
        return span[0] if span else None


# ------------------------------------------------------------- query parsing

_STOPWORDS = {
    "show", "me", "all", "the", "a", "an", "of", "any", "events", "event", "find", "list", "were", "was", "there",
    "what", "which", "when", "did", "does", "do", "in", "on", "at", "near", "by", "is", "are", "and", "or", "with",
    "frames", "frame", "times", "time", "see", "seen", "today", "video", "footage", "please", "for", "from", "to",
}

_OBJECT_QUERY_TERMS: dict[str, tuple[str, list[str] | None]] = {
    "truck": ("vehicle", ["pickup_truck", "truck", "box_truck"]),
    "trucks": ("vehicle", ["pickup_truck", "truck", "box_truck"]),
    "pickup": ("vehicle", ["pickup_truck"]), "pickups": ("vehicle", ["pickup_truck"]),
    "car": ("vehicle", None), "cars": ("vehicle", None), "vehicle": ("vehicle", None), "vehicles": ("vehicle", None),
    "suv": ("vehicle", ["suv"]), "suvs": ("vehicle", ["suv"]), "sedan": ("vehicle", ["sedan"]),
    "van": ("vehicle", ["van"]), "vans": ("vehicle", ["van"]),
    "person": ("person", None), "people": ("person", None), "persons": ("person", None), "someone": ("person", None),
    "humans": ("person", None), "human": ("person", None), "intruder": ("person", None), "intruders": ("person", None),
    "man": ("person", None), "men": ("person", None), "woman": ("person", None), "visitors": ("person", None),
    "animal": ("animal", None), "animals": ("animal", None), "dog": ("animal", ["dog"]), "dogs": ("animal", ["dog"]),
    "package": ("package", None), "packages": ("package", None), "parcel": ("package", None), "delivery": ("package", None),
    "smoke": ("hazard", ["smoke"]), "fire": ("hazard", ["fire"]), "hazard": ("hazard", None), "hazards": ("hazard", None),
}

_ACTION_QUERY_TERMS = {
    "loitering": "loitering", "loiter": "loitering", "climbing": "climbing", "climb": "climbing",
    "entering": "entering", "entered": "entering", "arriving": "entering", "leaving": "exiting", "exiting": "exiting",
    "left": "exiting", "parked": "parked", "running": "running", "walking": "walking", "crouching": "crouching",
}

_PERIODS = {
    "after hours": (22, 30), "after-hours": (22, 30), "quiet hours": (22, 30), "out of hours": (22, 30),
    "this morning": (6, 12), "morning": (6, 12), "afternoon": (12, 17), "this afternoon": (12, 17),
    "evening": (17, 21), "this evening": (17, 21), "tonight": (21, 30), "last night": (21, 30),
    "overnight": (21, 30), "night": (21, 30), "midnight": (23.5, 24.5), "noon": (11.5, 12.5),
}

_TIME = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?"


class NLQueryParser:
    def __init__(self, caption_parser: CaptionParser, day_start: datetime | None):
        self.cp = caption_parser
        self.day_start = day_start or datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    def parse(self, q: str) -> ParsedQuery:
        text = q.lower().strip()
        pq = ParsedQuery(intent="sightings")
        f = pq.filter

        if re.search(r"\balerts?\b|\balarms?\b|\bincidents?\b", text):
            pq.intent = "alerts"
            for sev in ("critical", "high", "medium", "low"):
                if sev in text:
                    pq.min_severity = Severity(sev)
                    break

        f.start, f.end = self._time_range(text)

        words = re.findall(r"[a-z0-9-]+", text)
        for w in words:
            if w in _OBJECT_QUERY_TERMS and f.object_class is None:
                f.object_class, f.subtypes = _OBJECT_QUERY_TERMS[w]
            if w in _ACTION_QUERY_TERMS and f.action is None:
                f.action = _ACTION_QUERY_TERMS[w]
        for surface, canon in L.COLORS.items():
            if re.search(rf"\b{surface}\b", text):
                f.color = canon
        for surface, canon in L.MAKES.items():
            if re.search(rf"\b{surface}\b", text):
                f.make = canon
        for surface, (make, model, _sub) in L.MODELS.items():
            if re.search(rf"\b{re.escape(surface)}\b", text):
                f.model, f.make, f.object_class = model, make, "vehicle"
                f.subtypes = None
        f.zone = self.cp.zone_in(text)
        if f.color or f.make:
            f.object_class = f.object_class or "vehicle"

        leftover = [w for w in words if w not in _STOPWORDS and not re.fullmatch(r"\d+|am|pm|after|before|between|around", w)]
        pq.text = " ".join(leftover)
        structured = any([f.object_class, f.zone, f.action, f.color, f.make])
        if pq.intent != "alerts" and not structured:
            pq.intent = "fulltext"
        return pq

    # ------------------------------------------------------------------ time
    def _at(self, hh: int, mm: int = 0) -> datetime:
        t = self.day_start.replace(hour=hh % 24, minute=mm, second=0)
        if t < self.day_start:
            t += timedelta(days=1)
        return t

    def _clock(self, h: str, m: str | None, ampm: str | None) -> tuple[int, int]:
        hh, mm = int(h), int(m or 0)
        if ampm == "pm" and hh < 12:
            hh += 12
        if ampm == "am" and hh == 12:
            hh = 0
        return hh, mm

    def _time_range(self, text: str) -> tuple[datetime | None, datetime | None]:
        m = re.search(rf"between\s+{_TIME}\s+(?:and|-|to)\s+{_TIME}", text)
        if m:
            h1, m1, ap1, h2, m2, ap2 = m.groups()
            ap1 = ap1 or ap2
            a = self._at(*self._clock(h1, m1, ap1))
            b = self._at(*self._clock(h2, m2, ap2))
            if b <= a:
                b += timedelta(days=1)
            return a, b
        m = re.search(rf"(after|since|from)\s+{_TIME}", text)
        if m and (m.group(3) or m.group(4) or ":" in m.group(0)):
            return self._at(*self._clock(*m.groups()[1:])), None
        m = re.search(rf"before\s+{_TIME}", text)
        if m and (m.group(2) or m.group(3) or ":" in m.group(0)):
            return None, self._at(*self._clock(*m.groups()))
        m = re.search(rf"(?:around|at|about)\s+{_TIME}", text)
        if m and (m.group(2) or m.group(3)):
            t = self._at(*self._clock(*m.groups()))
            return t - timedelta(minutes=30), t + timedelta(minutes=30)
        for phrase, (h1, h2) in sorted(_PERIODS.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{phrase}\b", text):
                base = self.day_start.replace(hour=0, minute=0, second=0)
                a, b = base + timedelta(hours=h1), base + timedelta(hours=h2)
                if a < self.day_start:
                    a, b = a + timedelta(days=1), b + timedelta(days=1)
                return a, b
        return None, None


def decode_entity(row, since: datetime | None = None) -> dict[str, Any]:
    """Entity row with its JSON columns decoded, and only the visits that reach past `since`."""
    r = dict(row)
    for key in ("visits", "descriptors", "actions"):
        r[key] = json.loads(r[key] or "[]")
    if since:
        r["visits"] = [v for v in r["visits"] if v["end"] >= ts_str(since)]
        r["n_visits"] = len(r["visits"])
        if r["visits"]:
            r["first_seen"] = max(r["first_seen"], r["visits"][0]["start"])
    return r


def _range(col: str, start: datetime | None, end: datetime | None) -> tuple[str, list[Any]]:
    clauses, args = [], []
    if start:
        clauses.append(f"{col} >= ?"); args.append(ts_str(start))
    if end:
        clauses.append(f"{col} < ?"); args.append(ts_str(end))
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", args

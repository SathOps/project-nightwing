"""Context management for the analyst.

A 24-hour patrol day is ~4,500 frames and ~10,000 detections. Feeding that
to a language model is wasteful at best and impossible on a small local
model. Instead the agent sees a *bounded* situation brief and pulls detail
on demand through tools (retrieval rather than stuffing).

Memory is hierarchical:

    frames  ->  15-min window digests  ->  situation brief (fixed token budget)
                       |                          |
                 stored in SQLite           rebuilt per question

Window digests are written while the pipeline runs, so building the brief
is a cheap read and its size does not grow with the length of the footage:
old, quiet windows are collapsed into a single count line, and the budget
is enforced by dropping the least salient lines first.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..indexing.search import decode_entity
from ..indexing.store import FrameIndex, ts_parse, ts_str
from ..models import Alert, Detection, Event, Frame, Severity
from ..site import PropertyMap


def approx_tokens(text: str) -> int:
    """~4 characters per token is close enough for budgeting English prose."""
    return max(1, len(text) // 4)


@dataclass
class _Window:
    start: datetime
    end: datetime
    frames: int = 0
    missions: set[str] = field(default_factory=set)
    classes: Counter = field(default_factory=Counter)
    entities: dict[str, str] = field(default_factory=dict)       # entity_id -> label
    notable: list[tuple[datetime, str, float]] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)


_EVENT_WEIGHT = {"arrival": 2.0, "new_entity": 1.5, "departure": 1.5, "sighting": 0.5}


class SituationMemory:
    def __init__(self, prop: PropertyMap, index: FrameIndex | None = None, window_min: int = 15):
        self.prop = prop
        self.index = index
        self.window = timedelta(minutes=window_min)
        self._cur: _Window | None = None
        self.closed: list[dict[str, Any]] = []

    # ------------------------------------------------------------- ingestion
    def observe(self, frame: Frame, detections: list[Detection], events: list[Event], alerts: list[Alert],
                labels: dict[str, str]) -> None:
        w = self._window_for(frame.ts)
        w.frames += 1
        if frame.mission_id:
            w.missions.add(frame.mission_id)
        for d in detections:
            w.classes[d.object_class] += 1
            if d.entity_id:
                w.entities[d.entity_id] = labels.get(d.entity_id, d.label)
        for e in events:
            weight = _EVENT_WEIGHT.get(e.kind, 0.3)
            w.notable.append((e.ts, e.message, weight))
        for a in alerts:
            w.alerts.append(a)
            w.notable.append((a.ts, f"ALERT [{a.severity.value}] {a.message}", 3.0 + a.severity.rank))

    def observe_alerts(self, ts: datetime, alerts: list[Alert]) -> None:
        if not alerts:
            return
        w = self._window_for(ts)
        for a in alerts:
            w.alerts.append(a)
            w.notable.append((a.ts, f"ALERT [{a.severity.value}] {a.message}", 3.0 + a.severity.rank))

    def flush(self) -> None:
        if self._cur is not None:
            self._close(self._cur)
            self._cur = None

    def _window_for(self, ts: datetime) -> _Window:
        if self._cur is not None and ts >= self._cur.end:
            self._close(self._cur)
            self._cur = None
        if self._cur is None:
            minute = (ts.minute // int(self.window.total_seconds() // 60)) * int(self.window.total_seconds() // 60)
            start = ts.replace(minute=minute, second=0, microsecond=0)
            self._cur = _Window(start=start, end=start + self.window)
        return self._cur

    def _close(self, w: _Window) -> None:
        text, salience = self._digest(w)
        stats = {"frames": w.frames, "missions": sorted(w.missions), "classes": dict(w.classes),
                 "entities": w.entities, "alerts": [a.alert_id for a in w.alerts]}
        rec = {"start": w.start, "end": w.end, "text": text, "salience": salience, "stats": stats}
        if self.index is None:
            self.closed.append(rec)
        else:
            self.index.add_summary(w.start, w.end, text, stats, salience)

    def checkpoint(self) -> None:
        """Store the digest of the window still in progress, so a live index is never 15 minutes behind."""
        if self._cur is not None and self.index is not None:
            text, salience = self._digest(self._cur)
            self.index.add_summary(self._cur.start, self._cur.end, text, {"partial": True}, salience)

    def _digest(self, w: _Window) -> tuple[str, float]:
        head = f"{w.start:%H:%M}-{w.end:%H:%M}"
        if w.frames == 0:
            return f"{head} no coverage.", 0.0
        seen = ", ".join(sorted(set(w.entities.values()))) or "nothing"
        notable = sorted(w.notable, key=lambda n: (-n[2], n[0]))[:4]
        notable_txt = " ".join(n[1] for n in sorted(notable, key=lambda n: n[0]))
        salience = sum(n[2] for n in w.notable) + 0.1 * len(w.entities)
        line = f"{head} ({w.frames} frames): seen {seen}."
        if notable_txt:
            line += f" {notable_txt}"
        return line, round(salience, 2)

    # ------------------------------------------------------------ the brief
    def brief(self, now: datetime | None = None, budget_tokens: int = 1200, detail_windows: int = 4) -> str:
        """Situation brief for the LLM, guaranteed to fit `budget_tokens`."""
        windows = self._load_windows()
        if now is not None:
            windows = [w for w in windows if w["start"] <= now]
        lines: list[tuple[float, tuple, str]] = []    # (priority, display order, text); higher priority survives trimming

        span = (windows[0]["start"], windows[-1]["end"]) if windows else None
        header = f"Site: {self.prop.describe()}"
        if span:
            header += f"\nCoverage: {span[0]:%Y-%m-%d %H:%M} to {span[1]:%Y-%m-%d %H:%M}."
        lines.append((100, (0,), header))

        alerts = self._alerts()
        if alerts:
            top = sorted(alerts, key=lambda a: (-a["severity_rank"], a["ts"]))[:8]
            txt = "Alerts so far (most severe first):\n" + "\n".join(
                f"- {a['ts'][11:16]} [{a['severity']}] {a['message']}" for a in top)
            if len(alerts) > len(top):
                txt += f"\n- ... and {len(alerts) - len(top)} lower-severity alerts"
            lines.append((90, (1,), txt))
        else:
            lines.append((90, (1,), "Alerts so far: none."))

        ents = self._entities()
        if ents:
            # confirmed (2+ frames) things that matter, most important first
            interesting = [e for e in ents if e["object_class"] in ("vehicle", "person", "hazard", "package")
                           and (e["sightings"] >= 2 or e["object_class"] == "hazard")]
            interesting.sort(key=lambda e: (not e["watchlisted"], e["object_class"] != "hazard",
                                            bool(e["allowlisted"]), -e["n_visits"], e["first_seen"]))
            txt = "Entities tracked (label | visits | first-last seen | notes):\n" + "\n".join(
                f"- {e['entity_id']} {e['label']} | {e['n_visits']} visit(s) | {e['first_seen'][11:16]}-{e['last_seen'][11:16]}"
                + (f" | allowlisted: {e['allowlisted']}" if e["allowlisted"] else "")
                + (f" | WATCHLIST: {e['watchlisted']}" if e["watchlisted"] else "")
                for e in interesting[:25])
            lines.append((80, (2,), txt))

        recent = windows[-detail_windows:]
        older = windows[:-detail_windows] if len(windows) > detail_windows else []
        notable_old = sorted([w for w in older if w["salience"] >= 3.0], key=lambda w: -w["salience"])
        quiet = len(older) - len(notable_old)
        for rank, w in enumerate(notable_old):
            lines.append((60 - rank * 0.5, (3, w["start"]), w["text"]))
        if quiet:
            lines.append((55, (3, datetime.max), f"{quiet} other 15-minute windows were routine (no alerts or arrivals)."))
        for i, w in enumerate(recent):
            lines.append((70 + i, (4, w["start"]), "Most recent: " + w["text"]))

        # Enforce the budget greedily by priority. A block that does not fit whole keeps its
        # header and as many of its (already importance-ordered) lines as fit.
        kept: list[tuple[tuple, str]] = []
        used = 0
        for _, order, text in sorted(lines, key=lambda x: -x[0]):
            cost = approx_tokens(text) + 1
            if used + cost <= budget_tokens:
                kept.append((order, text))
                used += cost
                continue
            head, *rows = text.split("\n")
            if not rows:
                continue
            partial = [head]
            used_block = approx_tokens(head) + 1
            for row in rows:
                if used + used_block + approx_tokens(row) + 1 > budget_tokens - 12:   # 12 = "... N more" line
                    break
                partial.append(row)
                used_block += approx_tokens(row) + 1
            if len(partial) > 1:
                omitted = len(rows) - (len(partial) - 1)
                partial.append(f"- ... {omitted} more (use tools for detail)")
                block = "\n".join(partial)
                kept.append((order, block))
                used += approx_tokens(block) + 1
        return "\n".join(t for _, t in sorted(kept, key=lambda x: x[0]))

    # -------------------------------------------------------------- sources
    def _load_windows(self) -> list[dict[str, Any]]:
        if self.index is not None:
            rows = self.index.query("SELECT window_start, window_end, text, salience FROM summaries "
                                    "WHERE window_end >= ? ORDER BY window_start", (self._since(),))
            return [{"start": ts_parse(r[0]), "end": ts_parse(r[1]), "text": r[2], "salience": r[3]} for r in rows]
        return [{"start": w["start"], "end": w["end"], "text": w["text"], "salience": w["salience"]} for w in self.closed]

    def _alerts(self) -> list[dict[str, Any]]:
        if self.index is None:
            return []
        return [dict(r) for r in self.index.query("SELECT ts, severity, severity_rank, message FROM alerts WHERE ts >= ? ORDER BY ts", (self._since(),))]

    def _entities(self) -> list[dict[str, Any]]:
        if self.index is None:
            return []
        since = self.index.focus_start()
        return [decode_entity(r, since) for r in self.index.query(
            "SELECT * FROM entities WHERE last_seen >= ? ORDER BY first_seen", (self._since(),))]

    def _since(self) -> str:
        """Lower time bound for the brief: the last 24 h on a live index, everything on a recorded one."""
        since = self.index.focus_start() if self.index is not None else None
        return ts_str(since) if since else ""


def severity_counts(alerts: list[Alert]) -> dict[str, int]:
    c = Counter(a.severity.value for a in alerts)
    return {s.value: c.get(s.value, 0) for s in Severity}

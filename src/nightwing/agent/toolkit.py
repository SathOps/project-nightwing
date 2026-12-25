"""The analyst's capabilities as plain Python methods.

Every method returns short, citation-rich text (times and frame numbers) rather
than raw rows. Two consumers share them:

* `tools.py` wraps them as LangChain tools for the LLM agent
* `offline.py` calls them directly when no LLM is available

Keeping one implementation means the two analysts can never disagree about the
facts, only about how they phrase them.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from ..indexing.search import QueryFilter, SearchEngine, Sighting
from ..indexing.store import FrameIndex, ts_parse
from ..models import Severity
from ..site import PropertyMap
from .memory import SituationMemory

MAX_LINES = 15


class AnalystToolkit:
    def __init__(self, index: FrameIndex, prop: PropertyMap, memory: SituationMemory | None = None):
        self.index = index
        self.prop = prop
        self.search = SearchEngine(index)
        self.search.parser = self.search.parser.for_property(prop)
        self.memory = memory or SituationMemory(prop, index)

    # ---------------------------------------------------------------- helpers
    def zname(self, key: str | None) -> str:
        return self.prop.zone_name(key)

    def day_start(self) -> datetime:
        v = self.index.get_meta("day_start")
        if v:
            return datetime.fromisoformat(v)
        span = self.index.time_span()
        return span[0] if span else datetime.now()

    def span(self) -> tuple[datetime, datetime] | None:
        """First and last frame time, within the focus window on a live index."""
        span, since = self.index.time_span(), self.index.focus_start()
        return (max(span[0], since), span[1]) if span and since else span

    def clock(self, hhmm: str | None) -> datetime | None:
        """'23:30' -> datetime inside the indexed day (rolls past midnight)."""
        if not hhmm:
            return None
        hhmm = hhmm.strip()
        try:
            if "T" in hhmm or len(hhmm) > 8:
                return datetime.fromisoformat(hhmm)
            hh, mm = (int(x) for x in hhmm.split(":")[:2])
        except ValueError:
            return None
        start = self.day_start()
        t = start.replace(hour=hh % 24, minute=mm, second=0)
        return t + timedelta(days=1) if t < start else t

    def _fmt_sightings(self, rows: list[Sighting], limit: int = MAX_LINES) -> str:
        if not rows:
            return "No matching sightings in the index."
        lines = [s.line(self.zname) for s in rows[:limit]]
        more = f"\n... {len(rows) - limit} more" if len(rows) > limit else ""
        ents = {s.entity_id for s in rows}
        note = ("(Each line is one patrol pass that saw the entity. Passes are not visits or entries: "
                "use entity_profile to count visits.)")
        return f"{len(rows)} sighting(s) of {len(ents)} distinct entity(ies) {note}\n" + "\n".join(lines) + more

    # ----------------------------------------------------------------- tools
    def search_footage(self, query: str) -> str:
        pq, res = self.search.natural(query)
        head = f"[interpreted as {pq.intent}: {pq.filter.describe()}{'; text=' + pq.text if pq.intent == 'fulltext' else ''}]\n"
        if pq.intent == "alerts":
            return head + self._fmt_alerts(res)
        if pq.intent == "fulltext":
            if not res:
                return head + "No frames matched."
            return head + "\n".join(f"#{r['frame_id']} {r['ts'][11:16]} {self.zname(r['camera_zone'])}: {r['snippet']}"
                                    for r in res[:MAX_LINES])
        return head + self._fmt_sightings(res)

    def find_sightings(self, object_class: str | None = None, color: str | None = None, make: str | None = None,
                       model: str | None = None, zone: str | None = None, action: str | None = None,
                       start_time: str | None = None, end_time: str | None = None) -> str:
        zone_key = self.search.parser.zone_in(zone) if zone else None
        f = QueryFilter(object_class=object_class or None, color=color or None, make=make or None,
                        model=model or None, zone=zone_key, action=action or None,
                        start=self.clock(start_time), end=self.clock(end_time))
        return f"[filter: {f.describe()}]\n" + self._fmt_sightings(self.search.sightings(f))

    def list_alerts(self, min_severity: str = "info", start_time: str | None = None, end_time: str | None = None,
                    category: str | None = None) -> str:
        try:
            sev = Severity.parse(min_severity or "info")
        except ValueError:
            sev = Severity.INFO
        rows = self.search.alerts(sev, self.clock(start_time), self.clock(end_time), category or None)
        return self._fmt_alerts(rows)

    def _fmt_alerts(self, rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "No alerts in that range."
        lines = [f"{r['alert_id']} {r['ts'][11:16]} [{r['severity']}/{r['category']}] {r['message']}"
                 + (f" (frame #{r['frame_ids'][0]})" if r.get("frame_ids") else "") for r in rows[:25]]
        more = f"\n... {len(rows) - 25} more" if len(rows) > 25 else ""
        return f"{len(rows)} alert(s):\n" + "\n".join(lines) + more

    def entity_profile(self, description: str) -> str:
        """Everything known about an entity, by id ('veh-002') or description ('blue F150')."""
        ents = [self.search.entity(description.strip())] if description.strip()[:4] in ("veh-", "per-", "pkg-", "haz-", "ani-") else []
        ents = [e for e in ents if e] or self.search.resolve_entity(description)
        if not ents:
            return f"No tracked entity matches '{description}'."
        out = []
        for e in ents[:5]:
            visits = e["visits"]
            vtxt = "; ".join(f"visit {i + 1}: {v['start'][11:16]}-{v['end'][11:16]} via "
                             + " -> ".join(self.zname(z) for z in v["zones"]) for i, v in enumerate(visits))
            flags = []
            if e["allowlisted"]:
                flags.append(f"allowlisted as '{e['allowlisted']}'")
            if e["watchlisted"]:
                flags.append(f"WATCHLIST: {e['watchlisted']}")
            alerts = self.index.query("SELECT ts, severity, message FROM alerts WHERE entity_id=? ORDER BY ts", (e["entity_id"],))
            atxt = "; ".join(f"{a['ts'][11:16]} [{a['severity']}] {a['message']}" for a in alerts) or "none"
            arrivals = " and ".join(v["start"][11:16] for v in visits)
            out.append(
                f"{e['entity_id']} {e['label']}" + (f" (plate {e['plate']})" if e["plate"] else "")
                + f": ENTERED THE PROPERTY {len(visits)} TIME(S) (arrivals at {arrivals}); {e['sightings']} frame sightings, first {e['first_seen'][11:16]}, last {e['last_seen'][11:16]}"
                + f" at {self.zname(e['last_zone'])}. {vtxt}. Actions seen: {', '.join(e['actions']) or 'n/a'}."
                + (f" {'; '.join(flags)}." if flags else "") + f" Alerts: {atxt}."
            )
        if len(ents) > 5:
            out.append(f"... and {len(ents) - 5} more matches")
        return "\n".join(out)

    def list_entities(self, object_class: str | None = None) -> str:
        ents = [e for e in self.search.entities(object_class or None) if e["sightings"] >= 2 or e["object_class"] == "hazard"]
        if not ents:
            return "No confirmed entities."
        by_class = Counter(e["object_class"] for e in ents)
        head = "Confirmed entities (seen in 2+ frames): " + ", ".join(f"{n} {c}" for c, n in by_class.most_common())
        lines = [f"- {e['entity_id']} {e['label']}: {len(e['visits'])} visit(s), {e['first_seen'][11:16]}-{e['last_seen'][11:16]}, "
                 f"last at {self.zname(e['last_zone'])}" + (" (known)" if e["allowlisted"] else "")
                 + (" (WATCHLIST)" if e["watchlisted"] else "") for e in ents[:30]]
        return head + "\n" + "\n".join(lines)

    def frame_details(self, frame_id: int) -> str:
        fr = self.search.frame(int(frame_id))
        if not fr:
            return f"Frame #{frame_id} is not in the index."
        t = fr["telemetry"] or {}
        dets = "; ".join(f"{d['label']} ({d['action'] or 'n/a'}, {self.zname(d['zone'])} via {d['zone_source']}, "
                         f"conf {d['confidence']:.2f}, {d['entity_id'] or 'untracked'})" for d in fr["detections"]) or "none"
        pose = (f"drone at ({t.get('x_m', 0):.0f}, {t.get('y_m', 0):.0f}) m, {t.get('alt_m', 0):.0f} m AGL, "
                f"heading {t.get('heading_deg', 0):.0f} deg, battery {t.get('battery_pct', 0):.0f}%") if t else "no telemetry"
        return (f"Frame #{fr['frame_id']} at {fr['ts']} (mission {fr['mission_id']}), camera on {self.zname(fr['camera_zone'])}; "
                f"{pose}.\nCaption: {fr['description']}\nDetections: {dets}")

    def timeline(self, start_time: str | None = None, end_time: str | None = None) -> str:
        start, end = self.clock(start_time) or self.index.focus_start(), self.clock(end_time)
        rows = self.index.query("SELECT window_start, text, salience FROM summaries ORDER BY window_start")
        rows = [r for r in rows if (not start or ts_parse(r[0]) >= start - timedelta(minutes=15))
                and (not end or ts_parse(r[0]) < end)]
        notable = [r for r in rows if r[2] >= 1.0] or rows
        if not notable:
            return "No coverage in that range."
        lines = [r[1] for r in notable[:20]]
        skipped = len(rows) - len(notable)
        return "\n".join(lines) + (f"\n({skipped} routine windows omitted)" if skipped > 0 else "")

    def site_overview(self) -> str:
        st = self.search.stats()
        span = self.span()
        ents = self.search.entities()
        confirmed = Counter(e["object_class"] for e in ents if e["sightings"] >= 2 or e["object_class"] == "hazard")
        span_txt = f"{span[0]:%Y-%m-%d %H:%M} to {span[1]:%Y-%m-%d %H:%M}" if span else "no footage"
        return (f"{self.prop.name}: footage {span_txt}, {st['frames']} frames over {st['missions']} sorties. "
                f"Confirmed entities: {dict(confirmed)}. Alerts by severity: {st['alerts_by_severity']}. "
                f"Busiest zones (detections): {', '.join(f'{self.zname(z)} {n}' for z, n in list(st['detections_by_zone'].items())[:5])}.")

    def recommend_actions(self) -> str:
        alerts = self.search.alerts(Severity.LOW)
        if not alerts:
            return "No open alerts; keep the regular patrol schedule."
        recs: list[tuple[int, str]] = []
        seen_rules: set[str] = set()
        for a in sorted(alerts, key=lambda r: (-r["severity_rank"], r["ts"])):
            if a["rule_id"] in seen_rules:
                continue
            seen_rules.add(a["rule_id"])
            if a.get("recommendation"):
                recs.append((a["severity_rank"], f"[{a['severity']}] {a['ts'][11:16]} {a['title']}: {a['recommendation']}"))
        # patterns across the day, not just individual alerts
        quiet_people = [a for a in alerts if a["rule_id"] in ("after_hours_person", "loitering", "perimeter_breach")]
        zones = Counter(a["zone"] for a in quiet_people if a["zone"])
        if zones:
            z, n = zones.most_common(1)[0]
            recs.append((3, f"[pattern] {n} after-hours person alert(s) involved the {self.zname(z)}: add a night "
                            f"overwatch hold there between 23:00 and 03:00 and consider a fixed IR camera."))
        safety = [a for a in alerts if a["category"] == "safety"]
        if len(safety) >= 3:
            recs.append((2, f"[pattern] {len(safety)} flight-safety alerts today: schedule a battery and GNSS health "
                            f"check before tonight's sorties."))
        alert_recs = sorted([r for r in recs if "[pattern]" not in r[1]], key=lambda r: -r[0])[:6]
        pattern_recs = [r for r in recs if "[pattern]" in r[1]]
        return "\n".join(f"{i + 1}. {r}" for i, (_, r) in enumerate(alert_recs + pattern_recs))

    def situation_brief(self, budget_tokens: int = 1200) -> str:
        return self.memory.brief(budget_tokens=budget_tokens)

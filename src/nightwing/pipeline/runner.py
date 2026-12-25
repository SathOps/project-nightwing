"""The real-time pipeline.

    telemetry ─┐
               ├─> reorder buffer ─> fuse ─> perceive ─> geo-zone ─> track ─> rules ─┬─> sinks (log / alerts)
    frames ────┘    (watermark)                                                         ├─> frame index (SQLite)
                                                                                        └─> situation memory

Design notes
* Telemetry and frames arrive as two streams. A small watermark buffer puts
  them back in time order if the transport delivers them late or shuffled.
* Each frame is fused with the latest telemetry sample (if it is fresh) so a
  detection can be placed on the property map by projecting the camera ray.
* Alerting is entirely deterministic and runs inline; nothing on this path
  waits for an LLM.
"""

from __future__ import annotations

import heapq
import itertools
import json
import logging
import statistics
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime

from ..agent.memory import SituationMemory
from ..indexing.store import FrameIndex, ts_parse, ts_str
from ..models import Alert, Entity, Event, Frame, Telemetry, Visit
from ..perception.perceiver import Perceiver
from ..perception.text_parser import CaptionParser
from ..rules.engine import RuleEngine
from ..site import PropertyMap
from ..tracking.tracker import Tracker
from .sinks import Sink

Item = Telemetry | Frame
log = logging.getLogger(__name__)

# Duplicate detection and latency percentiles look back this far; both must stay bounded in a long-running service.
SEEN_FRAMES = 200_000
LATENCY_SAMPLES = 200_000


@dataclass
class RunStats:
    frames: int = 0
    telemetry: int = 0
    detections: int = 0
    events: int = 0
    alerts: int = 0
    duplicates: int = 0
    late: int = 0
    stale_telemetry: int = 0
    geo_zoned: int = 0
    caption_zoned: int = 0
    zone_disagreements: int = 0
    untrusted: int = 0
    merged: int = 0
    unreadable: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_SAMPLES))
    wall_s: float = 0.0

    def summary(self) -> dict[str, float | int]:
        lat = sorted(self.latencies_ms) or [0.0]
        return {
            "frames": self.frames, "telemetry": self.telemetry, "detections": self.detections,
            "events": self.events, "alerts": self.alerts, "duplicates_dropped": self.duplicates,
            "late_items": self.late, "frames_without_fresh_telemetry": self.stale_telemetry,
            "zones_from_caption": self.caption_zoned, "zones_from_geo_projection": self.geo_zoned,
            "zone_disagreements": self.zone_disagreements,
            "low_confidence_untracked": self.untrusted, "fragments_merged": self.merged,
            "unreadable_frames": self.unreadable,
            "frame_latency_p50_ms": round(statistics.median(lat), 3),
            "frame_latency_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 3),
            "frame_latency_max_ms": round(lat[-1], 3),
            "throughput_fps": round(self.frames / self.wall_s, 1) if self.wall_s else 0.0,
            "wall_s": round(self.wall_s, 2),
        }


class Pipeline:
    def __init__(
        self,
        prop: PropertyMap,
        index: FrameIndex | None = None,
        rules: RuleEngine | None = None,
        perceiver: Perceiver | None = None,
        sinks: Iterable[Sink] = (),
        memory: SituationMemory | None = None,
        tracker: Tracker | None = None,
        telemetry_stale_s: float = 5.0,
        reorder_window_s: float = 5.0,
        min_track_confidence: float = 0.6,
        consolidate_every: int = 250,
        keep_history: bool = True,
    ):
        self.prop = prop
        self.index = index if index is not None else FrameIndex(":memory:")
        self.rules = rules or RuleEngine(prop)
        self.perceive = perceiver or Perceiver(CaptionParser.for_property(prop))
        self.sinks = list(sinks)
        self.memory = memory or SituationMemory(prop, self.index)
        self.tracker = tracker or Tracker(prop)
        self.min_conf = min_track_confidence
        self.consolidate_every = consolidate_every
        self.stale_s = telemetry_stale_s
        self.reorder_s = reorder_window_s
        self.stats = RunStats()
        self.keep_history = keep_history     # False in a service: alerts and events live in the index, not in memory
        self.alerts: list[Alert] = []
        self.events: list[Event] = []
        self._last_tel: Telemetry | None = None
        self._seen_frames: OrderedDict[int, None] = OrderedDict()
        self._last_ts: datetime | None = None
        self._started = False
        self._touched: set[str] = set()      # entities changed since the last checkpoint
        # never reuse ids an earlier run left in this index: alert and entity ids are primary keys
        self.rules.start_after(self.index.last_alert_number())
        self.tracker.start_after(self.index.entity_counters(self.tracker.namespace))

    # ---------------------------------------------------------------- driving
    def run(self, stream: Iterable[Item], realtime: bool = False, speed: float = 1.0,
            on_item: Callable[[Item], None] | None = None) -> RunStats:
        t0 = time.perf_counter()
        prev_ts: datetime | None = None
        for item in self._reordered(stream):
            if realtime and prev_ts is not None:
                delay = (item.ts - prev_ts).total_seconds() / max(speed, 1e-6)
                if delay > 0:
                    time.sleep(min(delay, 2.0))
            prev_ts = item.ts
            self.process(item)
            if on_item:
                on_item(item)
        self.finish()
        self.stats.wall_s += time.perf_counter() - t0
        return self.stats

    def _reordered(self, stream: Iterable[Item]) -> Iterable[Item]:
        """Watermark buffer: hold items until we are `reorder_s` past them, emit in time order."""
        heap: list[tuple[datetime, int, int, Item]] = []
        seq = itertools.count()
        high: datetime | None = None
        for item in stream:
            prio = 0 if isinstance(item, Telemetry) else 1
            heapq.heappush(heap, (item.ts, prio, next(seq), item))
            high = item.ts if high is None or item.ts > high else high
            while heap and (high - heap[0][0]).total_seconds() >= self.reorder_s:
                yield heapq.heappop(heap)[3]
        while heap:
            yield heapq.heappop(heap)[3]

    # -------------------------------------------------------------- per item
    def process(self, item: Item) -> tuple[list[Event], list[Alert]]:
        if not self._started:
            self._started = True
            if self.index.get_meta("day_start") is None:
                self.index.set_meta("day_start", item.ts.isoformat())
            self.index.set_meta("site", self.prop.name)
        if self._last_ts is not None and item.ts < self._last_ts:
            self.stats.late += 1
        self._last_ts = item.ts if self._last_ts is None else max(self._last_ts, item.ts)
        if isinstance(item, Telemetry):
            return [], self._on_telemetry(item)
        return self._on_frame(item)

    def _on_telemetry(self, t: Telemetry) -> list[Alert]:
        self.stats.telemetry += 1
        self._last_tel = t
        self.index.add_telemetry(t)
        alerts = self.rules.on_telemetry(t)
        if alerts:
            self.index.add_alerts(alerts)
            self._emit([], alerts)
            self.memory.observe_alerts(t.ts, alerts)
        return alerts

    def _on_frame(self, frame: Frame) -> tuple[list[Event], list[Alert]]:
        if frame.frame_id in self._seen_frames:
            self.stats.duplicates += 1
            return [], []
        self._seen_frames[frame.frame_id] = None
        if len(self._seen_frames) > SEEN_FRAMES:
            self._seen_frames.popitem(last=False)
        t0 = time.perf_counter()

        tel = self._last_tel
        if tel is not None and abs((frame.ts - tel.ts).total_seconds()) > self.stale_s:
            tel = None
        if tel is None:
            self.stats.stale_telemetry += 1
        camera_zone = self.prop.camera_zone(tel)

        try:
            detections = self.perceive(frame)
        except Exception:  # noqa: BLE001 - model output is untrusted; index the frame even if it cannot be parsed
            log.exception("could not read frame %d; indexing it without detections", frame.frame_id)
            detections = []
            self.stats.unreadable += 1
        for d in detections:
            if d.zone is None and camera_zone is not None:
                d.zone, d.zone_source = camera_zone, "geo"
                self.stats.geo_zoned += 1
            elif d.zone is not None:
                self.stats.caption_zoned += 1
                if camera_zone is not None and camera_zone != d.zone:
                    self.stats.zone_disagreements += 1

        # Low-confidence detections (hedged captions in IR) are indexed for search but
        # are not allowed to create or move tracked entities, or to raise alerts.
        trusted = [d for d in detections if d.confidence >= self.min_conf]
        self.stats.untrusted += len(detections) - len(trusted)
        events = self.tracker.update(trusted, frame.ts)
        alerts = self.rules.on_frame(frame, trusted, self.tracker)

        self.index.add_frame(frame, tel, camera_zone, detections)
        self.index.add_events(events)
        self.index.add_alerts(alerts)
        self._touched.update(d.entity_id for d in trusted if d.entity_id)
        labels = {d.entity_id: self.tracker.entities[d.entity_id].label for d in detections if d.entity_id}
        self.memory.observe(frame, detections, events, alerts, labels)
        self._emit(events, alerts)

        self.stats.frames += 1
        self.stats.detections += len(detections)
        self.stats.latencies_ms.append((time.perf_counter() - t0) * 1000)
        if self.consolidate_every and self.stats.frames % self.consolidate_every == 0:
            self._consolidate()
        return events, alerts

    def _consolidate(self, final: bool = False) -> None:
        merges = self.tracker.consolidate(horizon_s=None if final else 7200)
        if merges:
            self.index.flush()
            self.index.reassign_entities(merges)
            self._touched.update(survivor for _, survivor in merges)
            self.stats.merged += len(merges)

    def _emit(self, events: list[Event], alerts: list[Alert]) -> None:
        if self.keep_history:
            self.events.extend(events)
            self.alerts.extend(alerts)
        self.stats.events += len(events)
        self.stats.alerts += len(alerts)
        for s in self.sinks:
            try:
                if events:
                    s.events(events)
                if alerts:
                    s.alerts(alerts)
            except Exception:  # noqa: BLE001 - a full disk behind one sink must not stop alerts reaching the others
                log.exception("sink %s failed", type(s).__name__)

    # ---------------------------------------------------------- long-running use
    def checkpoint(self) -> None:
        """Make everything processed so far visible to readers of the index, without ending the run."""
        self.index.flush()
        self.index.upsert_entities(self.tracker.entities[i] for i in self._touched if i in self.tracker.entities)
        self._touched.clear()
        self.memory.checkpoint()
        self.index.flush()

    def resume(self) -> int:
        """Restore tracked entities and duplicate detection from the index after a restart.

        Alert cooldowns are not restored: after a restart an ongoing incident may alert once more,
        which is the safe direction to be wrong in. Returns the number of entities restored.
        """
        entities = [Entity(
            entity_id=r["entity_id"], object_class=r["object_class"], subtype=r["subtype"], color=r["color"],
            make=r["make"], model=r["model"], plate=r["plate"], descriptors=json.loads(r["descriptors"] or "[]"),
            first_seen=ts_parse(r["first_seen"]), last_seen=ts_parse(r["last_seen"]), last_zone=r["last_zone"],
            zone_since=ts_parse(r["last_seen"]), sightings=r["sightings"],
            visits=[Visit(start=ts_parse(v["start"]), end=ts_parse(v["end"]), zones=v["zones"], frames=v["frames"])
                    for v in json.loads(r["visits"] or "[]")],
            actions=json.loads(r["actions"] or "[]"),
        ) for r in self.index.query("SELECT * FROM entities")]
        for e in entities:      # re-evaluated, not restored: the lists may have been edited in between
            e.allowlisted, e.watchlisted = self.prop.allowlisted(e), self.prop.watchlisted(e)
        self.tracker.restore(entities)
        ids = self.index.query("SELECT frame_id FROM frames ORDER BY ts DESC LIMIT ?", (SEEN_FRAMES,))
        self._seen_frames = OrderedDict((r[0], None) for r in reversed(ids))
        return len(entities)

    def forget(self, before: datetime) -> dict[str, int]:
        """Apply a retention limit to the index and to everything held in memory."""
        self.checkpoint()
        self.tracker.forget(before)
        self.rules.forget(before)
        removed = self.index.prune(before)
        if any(removed.values()):
            log.info("retention: removed rows before %s: %s", ts_str(before), removed)
        return removed

    def finish(self) -> None:
        self._consolidate(final=True)
        self.memory.flush()
        self.index.flush()
        self.index.upsert_entities(self.tracker.entities.values())
        self.index.flush()
        for s in self.sinks:
            s.close()

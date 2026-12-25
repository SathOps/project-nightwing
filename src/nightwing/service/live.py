"""A pipeline that never finishes: live telemetry and frames in, alerts out.

`LiveService` owns one `Pipeline` for one site and adds what a long-running process needs:
serialised ingestion, a checkpoint after every batch so readers see new data at once,
recovery after a restart, and a retention limit. It knows nothing about HTTP; see `api.py`.

Exactly one instance may run per index, which a lock file enforces: entity tracking and alert
cooldowns live in memory, so two writers would each see half of the picture.
"""

from __future__ import annotations

import fcntl
import logging
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from ..agent.analyst import SecurityAnalyst
from ..agent.llm import LLMChoice
from ..agent.toolkit import AnalystToolkit
from ..config import ConfigError
from ..indexing.search import SearchEngine
from ..indexing.store import FrameIndex
from ..models import Alert, Frame, Telemetry
from ..pipeline.runner import Pipeline
from ..pipeline.sinks import Sink, WebhookSink
from ..site import PropertyMap

log = logging.getLogger(__name__)

FOCUS = timedelta(hours=24)              # how far back the analyst looks on a live index
RETENTION_EVERY = timedelta(hours=1)     # in footage time, so replays behave like the real thing


@dataclass
class IngestResult:
    telemetry: int
    frames: int
    duplicates: int
    alerts: list[Alert]


class LiveService:
    def __init__(self, db: str | Path, prop: PropertyMap | None = None, sinks: Iterable[Sink] = (),
                 retention_days: float | None = None, llm: LLMChoice | None = None):
        if retention_days is not None and retention_days < 1:
            raise ConfigError("retention must be at least 1 day (the analyst works on the last 24 hours)")
        self.prop = prop or PropertyMap.load()
        self._instance_lock = _lock(db)
        self.index = FrameIndex(db)
        source = self.index.get_meta("source")
        if source != "live" and self.index.count("frames"):
            self.index.close()
            self._instance_lock.close()
            raise ConfigError(f"{db} holds recorded footage; give the live service its own index (--db)")
        self.index.set_meta("source", "live")
        self.sinks = list(sinks)
        self.retention = timedelta(days=retention_days) if retention_days else None
        self.pipeline = Pipeline(self.prop, self.index, sinks=self.sinks, keep_history=False)
        restored = self.pipeline.resume()
        self._lock = threading.Lock()
        self._next_frame_id = (self.index.query("SELECT COALESCE(MAX(frame_id), 0) FROM frames")[0][0]) + 1
        day_start = self.index.get_meta("day_start")
        self._focus = datetime.fromisoformat(day_start) if day_start else None
        self._last_prune: datetime | None = None
        self._last_ingest: float | None = None
        self.started = time.time()
        self.search = SearchEngine(self.index, focused=False)
        self.toolkit = AnalystToolkit(self.index, self.prop)
        self.analyst = SecurityAnalyst(self.toolkit, llm)
        log.info("live index %s ready: %d frames, %d entities restored, analyst %s", db, self.index.count("frames"),
                 restored, self.analyst.mode)

    # ----------------------------------------------------------------- ingest
    def ingest(self, telemetry: list[Telemetry], frames: list[tuple[int | None, Frame]]) -> IngestResult:
        """Process one batch in time order. A frame without an id gets the next free one.

        Sending an id makes retries safe: a frame id that was already processed is skipped.
        """
        with self._lock:
            before = self.pipeline.stats.duplicates
            items: list[Telemetry | Frame] = list(telemetry)
            for fid, frame in frames:
                frame.frame_id = self._next_frame_id if fid is None else fid
                self._next_frame_id = max(self._next_frame_id, frame.frame_id + 1)
                items.append(frame)
            # telemetry first at equal times, so a frame is always fused with the pose it was taken from
            items.sort(key=lambda it: (it.ts, isinstance(it, Frame)))
            alerts: list[Alert] = []
            try:
                for item in items:
                    alerts += self.pipeline.process(item)[1]
            finally:
                self.pipeline.checkpoint()       # whatever was processed is stored, even if a later item failed
            if items:
                self._last_ingest = time.time()
                self._advance(items[-1].ts)
            duplicates = self.pipeline.stats.duplicates - before
        return IngestResult(len(telemetry), len(frames) - duplicates, duplicates, alerts)

    def _advance(self, now: datetime) -> None:
        """Slide the analyst's 24 h window and apply retention, both in footage time."""
        focus = now - FOCUS
        if self._focus is None or focus - self._focus >= timedelta(minutes=1):
            self._focus = focus
            self.index.set_meta("day_start", focus.replace(microsecond=0).isoformat())
        if self.retention and (self._last_prune is None or now - self._last_prune >= RETENTION_EVERY):
            self._last_prune = now
            self.pipeline.forget(now - self.retention)

    # ----------------------------------------------------------------- status
    def healthy(self) -> bool:
        try:
            self.index.query("SELECT 1 FROM frames LIMIT 1")
            return True
        except Exception:  # noqa: BLE001 - any failure to read means not ready
            log.exception("index is not readable")
            return False

    def metrics(self) -> dict[str, tuple[str, str, float]]:
        """{name: (type, help, value)}, all prefixed with nightwing_ by the exporter."""
        s = self.pipeline.stats
        out = {
            "frames_total": ("counter", "Frames processed since start.", s.frames),
            "telemetry_total": ("counter", "Telemetry samples processed since start.", s.telemetry),
            "detections_total": ("counter", "Detections indexed since start.", s.detections),
            "alerts_total": ("counter", "Alerts raised since start.", s.alerts),
            "duplicate_frames_total": ("counter", "Frames skipped because their id was already processed.", s.duplicates),
            "late_items_total": ("counter", "Items that arrived older than one already processed.", s.late),
            "frames_without_telemetry_total": ("counter", "Frames with no telemetry within 5 s.", s.stale_telemetry),
            "unreadable_frames_total": ("counter", "Frames indexed without detections because parsing failed.",
                                        s.unreadable),
            "tracked_entities": ("gauge", "Entities held in memory.", len(self.pipeline.tracker.entities)),
            "uptime_seconds": ("gauge", "Seconds since the service started.", time.time() - self.started),
        }
        if self._last_ingest is not None:
            out["seconds_since_ingest"] = ("gauge", "Seconds since the last batch; alert on this to notice a silent dock.",
                                           time.time() - self._last_ingest)
        for sink in self.sinks:
            if isinstance(sink, WebhookSink):
                out["webhook_sent_total"] = ("counter", "Alerts delivered to the webhook.", sink.sent)
                out["webhook_failed_total"] = ("counter", "Alerts given up on after all retries.", sink.failures)
                out["webhook_dropped_total"] = ("counter", "Alerts dropped because the queue was full.", sink.dropped)
        return out

    def close(self) -> None:
        with self._lock:
            self.pipeline.finish()
            self.index.close()
            self._instance_lock.close()


def _lock(db: str | Path) -> IO[str]:
    """Hold `<db>.lock` for as long as the service runs. The OS releases it even after a crash."""
    path = Path(f"{db}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ConfigError(f"another `nightwing serve` is already using {db}") from None
    return handle

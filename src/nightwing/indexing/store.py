"""Frame-by-frame index on SQLite.

Why SQLite: the analyst runs on the dock's edge computer, next to the drone.
SQLite is embedded (no server to babysit), handles millions of rows on modest
hardware, gives us FTS5 full-text search with BM25 ranking out of the box, and
in WAL mode the dashboard and agent can read while the pipeline writes.

Layout:
  frames        one row per frame: time, mission, caption, camera zone, drone pose
  frames_fts    FTS5 index over captions (porter stemming: "trucks" finds "truck")
  detections    one row per recognised object, foreign-keyed to its frame
  entities      tracked things with their visit log
  events/alerts the pipeline's log and alert stream
  telemetry     1 Hz flight log
  summaries     15-minute window digests used by the agent's memory
  embeddings    optional CLIP vectors for semantic / text-to-image search

Timestamps are stored as ISO-8601 text ('YYYY-MM-DD HH:MM:SS'), which sorts
correctly, is time-zone neutral and is readable in any SQLite browser.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import Alert, Detection, Entity, Event, Frame, Telemetry

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS frames (
    frame_id     INTEGER PRIMARY KEY,
    ts           TEXT NOT NULL,
    mission_id   TEXT,
    description  TEXT NOT NULL,
    camera_zone  TEXT,
    source       TEXT,
    image_path   TEXT,
    lat REAL, lon REAL, alt_m REAL, heading_deg REAL,
    n_objects    INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS idx_frames_zone_ts ON frames(camera_zone, ts);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    description, content='frames', content_rowid='frame_id', tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS detections (
    id           INTEGER PRIMARY KEY,
    frame_id     INTEGER NOT NULL REFERENCES frames(frame_id),
    ts           TEXT NOT NULL,
    object_class TEXT NOT NULL,
    subtype TEXT, color TEXT, make TEXT, model TEXT, plate TEXT,
    action TEXT, zone TEXT, zone_source TEXT,
    entity_id    TEXT,
    label        TEXT,
    descriptors  TEXT,
    count        INTEGER DEFAULT 1,
    confidence   REAL
);
CREATE INDEX IF NOT EXISTS idx_det_class_ts ON detections(object_class, ts);
CREATE INDEX IF NOT EXISTS idx_det_zone_ts ON detections(zone, ts);
CREATE INDEX IF NOT EXISTS idx_det_entity_ts ON detections(entity_id, ts);
CREATE INDEX IF NOT EXISTS idx_det_subtype ON detections(subtype, ts);
CREATE INDEX IF NOT EXISTS idx_det_frame ON detections(frame_id);

CREATE TABLE IF NOT EXISTS entities (
    entity_id    TEXT PRIMARY KEY,
    object_class TEXT, label TEXT, subtype TEXT, color TEXT, make TEXT, model TEXT, plate TEXT,
    descriptors  TEXT,
    first_seen   TEXT, last_seen TEXT, last_zone TEXT,
    sightings    INTEGER, n_visits INTEGER, visits TEXT,
    allowlisted  TEXT, watchlisted TEXT, actions TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, entity_id TEXT, zone TEXT, frame_id INTEGER, message TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_entity ON events(entity_id, ts);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, ts TEXT, rule_id TEXT, severity TEXT, severity_rank INTEGER, category TEXT,
    title TEXT, message TEXT, zone TEXT, entity_id TEXT, frame_ids TEXT, recommendation TEXT, escalation INTEGER
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);

CREATE TABLE IF NOT EXISTS telemetry (
    ts TEXT PRIMARY KEY, mission_id TEXT, mode TEXT, x_m REAL, y_m REAL, lat REAL, lon REAL, alt_m REAL,
    heading_deg REAL, speed_mps REAL, gimbal_pitch_deg REAL, battery_pct REAL, gps_sats INTEGER,
    wind_mps REAL, link_quality REAL
);

CREATE TABLE IF NOT EXISTS summaries (
    window_start TEXT PRIMARY KEY, window_end TEXT, text TEXT, stats TEXT, salience REAL
);

CREATE TABLE IF NOT EXISTS embeddings (
    frame_id INTEGER PRIMARY KEY, model TEXT, dim INTEGER, vec BLOB
);
"""

TS_FMT = "%Y-%m-%d %H:%M:%S"


def ts_str(ts: datetime) -> str:
    return ts.strftime(TS_FMT)


def ts_parse(s: str) -> datetime:
    return datetime.strptime(s[:19], TS_FMT)


class FrameIndex:
    """Write-batched SQLite store. Safe to read from other connections while writing."""

    def __init__(self, path: str | Path = ":memory:", batch_size: int = 500, reset: bool = False):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            if reset:
                for suffix in ("", "-wal", "-shm"):
                    p = Path(self.path + suffix)
                    if p.exists():
                        p.unlink()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.batch_size = batch_size
        self._lock = threading.RLock()
        self._buf: dict[str, list[tuple]] = {k: [] for k in ("frames", "fts", "det", "events", "alerts", "tel")}
        self._pending = 0

    # ------------------------------------------------------------------ writes
    def add_frame(self, frame: Frame, telemetry: Telemetry | None, camera_zone: str | None,
                  detections: list[Detection]) -> None:
        t = telemetry
        with self._lock:
            self._buf["frames"].append((
                frame.frame_id, ts_str(frame.ts), frame.mission_id, frame.description, camera_zone, frame.source,
                frame.image_path, t.lat if t else None, t.lon if t else None, t.alt_m if t else None,
                t.heading_deg if t else None, len(detections),
            ))
            self._buf["fts"].append((frame.frame_id, frame.description))
            for d in detections:
                self._buf["det"].append((
                    d.frame_id, ts_str(d.ts), d.object_class, d.subtype, d.color, d.make, d.model, d.plate,
                    d.action, d.zone, d.zone_source, d.entity_id, d.label, json.dumps(d.descriptors), d.count,
                    d.confidence,
                ))
            self._bump(1 + len(detections))

    def add_events(self, events: Iterable[Event]) -> None:
        with self._lock:
            for e in events:
                self._buf["events"].append((ts_str(e.ts), e.kind, e.entity_id, e.zone, e.frame_id, e.message))
                self._bump()

    def add_alerts(self, alerts: Iterable[Alert]) -> None:
        with self._lock:
            for a in alerts:
                self._buf["alerts"].append((
                    a.alert_id, ts_str(a.ts), a.rule_id, a.severity.value, a.severity.rank, a.category, a.title,
                    a.message, a.zone, a.entity_id, json.dumps(a.frame_ids), a.recommendation, int(a.escalation),
                ))
                self._bump()

    def add_telemetry(self, t: Telemetry) -> None:
        with self._lock:
            self._buf["tel"].append((
                ts_str(t.ts), t.mission_id, t.mode.value, t.x_m, t.y_m, t.lat, t.lon, t.alt_m, t.heading_deg,
                t.speed_mps, t.gimbal_pitch_deg, t.battery_pct, t.gps_sats, t.wind_mps, t.link_quality,
            ))
            self._bump()

    def upsert_entities(self, entities: Iterable[Entity]) -> None:
        rows = [(
            e.entity_id, e.object_class, e.label, e.subtype, e.color, e.make, e.model, e.plate,
            json.dumps(e.descriptors), ts_str(e.first_seen), ts_str(e.last_seen), e.last_zone, e.sightings,
            len(e.visits), json.dumps([{"start": ts_str(v.start), "end": ts_str(v.end), "zones": v.zones,
                                        "frames": v.frames} for v in e.visits]),
            e.allowlisted, e.watchlisted, json.dumps(e.actions),
        ) for e in entities]
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def add_summary(self, start: datetime, end: datetime, text: str, stats: dict[str, Any], salience: float) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?)",
                              (ts_str(start), ts_str(end), text, json.dumps(stats), salience))

    def add_embeddings(self, rows: Iterable[tuple[int, str, int, bytes]]) -> None:
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)", list(rows))
            self.conn.commit()

    def reassign_entities(self, merges: Iterable[tuple[str, str]]) -> None:
        """Relabel rows after the tracker merges a fragment into another entity."""
        with self._lock:
            for old, new in merges:
                for table in ("detections", "events", "alerts"):
                    self.conn.execute(f"UPDATE {table} SET entity_id=? WHERE entity_id=?", (new, old))  # noqa: S608
                self.conn.execute("DELETE FROM entities WHERE entity_id=?", (old,))
            self.conn.commit()

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))
            self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def flush(self) -> None:
        with self._lock:
            b = self._buf
            cur = self.conn.cursor()
            if b["frames"]:
                cur.executemany("INSERT OR IGNORE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", b["frames"])
                cur.executemany("INSERT OR IGNORE INTO frames_fts(rowid, description) VALUES (?,?)", b["fts"])
            if b["det"]:
                cur.executemany(
                    "INSERT INTO detections(frame_id, ts, object_class, subtype, color, make, model, plate, action, "
                    "zone, zone_source, entity_id, label, descriptors, count, confidence) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", b["det"])
            if b["events"]:
                cur.executemany("INSERT INTO events(ts, kind, entity_id, zone, frame_id, message) VALUES (?,?,?,?,?,?)",
                                b["events"])
            if b["alerts"]:
                cur.executemany("INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", b["alerts"])
            if b["tel"]:
                cur.executemany("INSERT OR REPLACE INTO telemetry VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", b["tel"])
            self.conn.commit()
            for v in b.values():
                v.clear()
            self._pending = 0

    def _bump(self, n: int = 1) -> None:
        self._pending += n
        if self._pending >= self.batch_size:
            self.flush()

    # ------------------------------------------------------------------- reads
    def query(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def count(self, table: str) -> int:
        return self.query(f"SELECT COUNT(*) FROM {table}")[0][0]  # noqa: S608 - table names are internal

    def time_span(self) -> tuple[datetime, datetime] | None:
        row = self.query("SELECT MIN(ts), MAX(ts) FROM frames")[0]
        if not row[0]:
            return None
        return ts_parse(row[0]), ts_parse(row[1])

    def close(self) -> None:
        self.flush()
        self.conn.close()

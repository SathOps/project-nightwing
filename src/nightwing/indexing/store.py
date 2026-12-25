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

Timestamps are stored as site-local ISO-8601 text ('YYYY-MM-DD HH:MM:SS'), which
sorts correctly and is readable in any SQLite browser. Values that carry a UTC
offset must go through `PropertyMap.to_local_time` first; the live API does this.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import Alert, Detection, Entity, Event, Frame, Telemetry

SCHEMA_VERSION = 1

SCHEMA = """
PRAGMA busy_timeout = 10000;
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
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self.conn.row_factory = sqlite3.Row
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            self.conn.close()
            raise ValueError(f"{self.path} was written by a newer Nightwing (index schema {version}, "
                             f"this version reads {SCHEMA_VERSION})")
        self.conn.executescript(SCHEMA)
        self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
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
        rows = self.query("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(rows[0][0]) if rows else default

    def flush(self) -> None:
        """Write everything buffered in one transaction: all of it lands, or none of it does."""
        with self._lock:
            try:
                self._write_buffers()
            except sqlite3.Error:
                self.conn.rollback()      # buffers are kept, so the next flush retries them
                raise

    def _write_buffers(self) -> None:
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

    # ------------------------------------------------------- continuing an index
    def last_alert_number(self) -> int:
        """Highest N among the ALT-N ids already stored (0 for a fresh index)."""
        return self.query("SELECT COALESCE(MAX(CAST(substr(alert_id, 5) AS INTEGER)), 0) FROM alerts")[0][0]

    def entity_counters(self, namespace: str = "") -> dict[str, int]:
        """{'veh': 12, 'per': 4, ...} for the ids already used under `namespace`."""
        out: dict[str, int] = {}
        for (eid,) in self.query("SELECT entity_id FROM entities UNION SELECT DISTINCT entity_id FROM detections "
                                 "WHERE entity_id IS NOT NULL"):
            m = re.fullmatch(r"([a-z]+)-(\d+)(.*)", eid)
            if m and m.group(3) == namespace:
                out[m.group(1)] = max(out.get(m.group(1), 0), int(m.group(2)))
        return out

    def focus_start(self) -> datetime | None:
        """Start of the window the analyst talks about: the last 24 h on a live index, None (everything) otherwise.

        Answers cite times as HH:MM, so on an index holding weeks of footage they are only
        unambiguous when they are limited to one day.
        """
        if self.get_meta("source") != "live":
            return None
        v = self.get_meta("day_start")
        return datetime.fromisoformat(v) if v else None

    def prune(self, before: datetime) -> dict[str, int]:
        """Delete everything older than `before` (retention). Returns rows removed per table."""
        cut = (ts_str(before),)
        self.flush()
        removed: dict[str, int] = {}
        with self._lock:
            cur = self.conn.cursor()
            try:
                # an external-content FTS table has to be told the old text of each row it forgets
                cur.execute("INSERT INTO frames_fts(frames_fts, rowid, description) "
                            "SELECT 'delete', frame_id, description FROM frames WHERE ts < ?", cut)
                cur.execute("DELETE FROM embeddings WHERE frame_id IN (SELECT frame_id FROM frames WHERE ts < ?)", cut)
                removed["embeddings"] = cur.rowcount
                for table, col in (("detections", "ts"), ("events", "ts"), ("alerts", "ts"), ("telemetry", "ts"),
                                   ("summaries", "window_end"), ("entities", "last_seen"), ("frames", "ts")):
                    cur.execute(f"DELETE FROM {table} WHERE {col} < ?", cut)  # noqa: S608 - names are literals above
                    removed[table] = cur.rowcount
                self.conn.commit()
            except sqlite3.Error:
                self.conn.rollback()
                raise
        return removed

    def close(self) -> None:
        self.flush()
        self.conn.close()

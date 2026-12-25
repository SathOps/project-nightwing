"""Real footage -> keyframes -> VLM captions -> the same pipeline as simulated data.

The drone's pose for each keyframe comes from a DJI .SRT sidecar when one sits
next to the video; otherwise the clip is treated as a hover over `zone` so the
geo-projection still places detections on the property map.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from ..config import ConfigError, rel
from ..indexing.store import FrameIndex
from ..models import FlightMode, Frame, Telemetry
from ..perception.video import parse_dji_srt, sample_keyframes, video_info
from ..perception.vlm import VLM, VLMResult
from ..site import PropertyMap, bearing_deg
from .runner import Pipeline
from .sinks import Sink

log = logging.getLogger(__name__)
MAX_CONSECUTIVE_FAILURES = 5     # after this many, the backend is down rather than hiccuping

# CLIP tags worth turning into words the caption parser understands
_TAG_OBJECTS = {"a parked car", "a moving car on a road", "a pickup truck", "a van", "a bus", "a person walking",
                "a group of people", "a bicycle", "a dog", "smoke or fire"}


@dataclass
class KeyframeRecord:
    frame_id: int
    t_s: float
    ts: str
    change: int
    caption: str
    objects: list[dict] = field(default_factory=list)
    tags: list[tuple[str, float]] = field(default_factory=list)
    latency_s: float = 0.0
    image: str = ""
    detections: list[str] = field(default_factory=list)


@dataclass
class IngestReport:
    video: str
    vlm: str
    duration_s: float
    raw_frames: int
    keyframes: int
    vlm_seconds: float
    alerts: list[str]
    records: list[KeyframeRecord]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str))


def describe_for_log(r: VLMResult, tag_threshold: float = 0.25) -> str:
    """Caption text that goes into the index: the VLM sentence plus confident CLIP object tags."""
    if not r.caption.strip():
        return "VLM returned no usable description."
    text = r.caption.strip().rstrip(".") + "."
    extra = [t for t, p in r.tags if p >= tag_threshold and t in _TAG_OBJECTS]
    if extra and not r.objects:
        text += " Likely also " + "; ".join(extra) + "."
    return text


def hover_telemetry(prop: PropertyMap, zone: str, ts: datetime, alt: float = 35.0) -> Telemetry:
    cx, cy = prop.zones[zone].centroid
    dx, dy = cx - prop.dock[0], cy - prop.dock[1]
    d = math.hypot(dx, dy) or 1.0
    hx, hy = cx - alt * dx / d, cy - alt * dy / d
    lat, lon = prop.to_latlon(hx, hy)
    return Telemetry(ts=ts, mission_id="video", mode=FlightMode.HOLD, x_m=hx, y_m=hy, lat=lat, lon=lon, alt_m=alt,
                     heading_deg=bearing_deg(hx, hy, cx, cy), gimbal_pitch_deg=-45.0, battery_pct=80.0)


def ingest_video(
    path: str | Path,
    prop: PropertyMap,
    index: FrameIndex,
    vlm: VLM,
    start: datetime,
    zone: str = "parking",
    out_dir: str | Path = "results/video",
    every_s: float = 1.0,
    min_change: int = 20,
    max_gap_s: float = 8.0,
    max_frames: int | None = None,
    embed: bool = True,
    sinks: Iterable[Sink] = (),
    on_record=None,
) -> IngestReport:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"video not found: {path}")
    if zone not in prop.zones:
        raise ConfigError(f"zone {zone!r} is not on the site map (expected {', '.join(prop.zones)})")
    out = Path(out_dir) / f"{path.stem}_{vlm.name}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    info = video_info(path)

    srt_path = path.with_suffix(".SRT") if path.with_suffix(".SRT").exists() else path.with_suffix(".srt")
    srt = parse_dji_srt(srt_path.read_text()) if srt_path.exists() else []

    base_id = (index.query("SELECT COALESCE(MAX(frame_id), 0) FROM frames")[0][0] or 0) + 1
    from ..tracking.tracker import Tracker

    pipe = Pipeline(prop, index, sinks=sinks, tracker=Tracker(prop, namespace=f"@{path.stem[:12]}"))
    records: list[KeyframeRecord] = []
    images, ids = [], []
    vlm_total = 0.0
    failed_in_a_row = 0

    for n, kf in enumerate(sample_keyframes(path, every_s=every_s, min_change=min_change, max_gap_s=max_gap_s,
                                            max_frames=max_frames)):
        ts = start + timedelta(seconds=kf.t_s)
        fid = base_id + n
        img_path = out / "frames" / f"{fid:06d}.jpg"
        cv2.imwrite(str(img_path), kf.image, [cv2.IMWRITE_JPEG_QUALITY, 82])

        try:
            result = vlm.describe(kf.image)
            failed_in_a_row = 0
        except Exception as exc:  # noqa: BLE001 - one bad frame must not throw away the rest of the clip
            failed_in_a_row += 1
            log.warning("%s failed on keyframe at %.1fs: %s: %s", vlm.name, kf.t_s, type(exc).__name__, exc)
            if failed_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                log.error("%d keyframes failed in a row; stopping here and keeping what was indexed", failed_in_a_row)
                break
            result = VLMResult(caption="")
        vlm_total += result.latency_s
        if srt:
            near = min(srt, key=lambda s: abs(s["t_s"] - kf.t_s))
            x, y = prop.to_local(near["lat"], near["lon"])
            tel = Telemetry(ts=ts, mission_id="video", mode=FlightMode.HOLD, x_m=x, y_m=y, lat=near["lat"],
                            lon=near["lon"], alt_m=near["alt_m"], gimbal_pitch_deg=-45.0)
        else:
            tel = hover_telemetry(prop, zone, ts)
        frame = Frame(frame_id=fid, ts=ts, mission_id=f"video:{path.stem}",
                      description=f"Frame {fid}: {describe_for_log(result)}", source=f"vlm:{vlm.name}",
                      image_path=rel(img_path), vlm_objects=result.objects or None)
        pipe.process(tel)
        _, alerts = pipe.process(frame)

        cam_zone = prop.camera_zone(tel)
        dets = [f"{d.label} ({d.action or '-'}, {prop.zone_name(d.zone or cam_zone)}, {d.confidence:.2f})"
                for d in pipe.perceive(frame)]     # same zone the pipeline indexed (caption, else geo-projection)
        rec = KeyframeRecord(fid, round(kf.t_s, 2), ts.isoformat(sep=" "), kf.change, result.caption,
                             result.objects, result.tags, round(result.latency_s, 3), rel(img_path), dets)
        records.append(rec)
        if on_record:
            on_record(rec)
        images.append(kf.image)
        ids.append(fid)

    pipe.finish()
    if embed and images:
        from ..indexing.semantic import SemanticIndex
        from ..perception.vlm import clip_model

        enc = clip_model()
        sem = SemanticIndex(index, enc)
        for i in range(0, len(images), 32):
            sem.add(ids[i:i + 32], enc.embed_images(images[i:i + 32]))

    report = IngestReport(
        video=rel(path), vlm=f"{vlm.name}:{getattr(vlm, 'model_id', '')}", duration_s=round(info["duration_s"], 1),
        raw_frames=int(info["frames"]), keyframes=len(records), vlm_seconds=round(vlm_total, 1),
        alerts=[a.message for a in pipe.alerts], records=records,
    )
    report.save(out / "report.json")
    return report

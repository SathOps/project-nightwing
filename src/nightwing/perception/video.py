"""Frame sampling for real footage.

A drone hovering over a gate produces 30 near-identical frames per second.
Sending all of them to a VLM is slow and pointless, so we sample at a fixed
rate and then keep only *keyframes*: frames whose perceptual hash differs
enough from the last kept one, plus a heartbeat frame every `max_gap_s` so a
static scene is still re-checked (someone may walk in slowly).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SampledFrame:
    index: int              # frame number in the source video
    t_s: float              # seconds from start of video
    image: np.ndarray       # BGR
    dhash: int
    change: int             # Hamming distance to the previous kept frame (64 = first frame)


def dhash(image: np.ndarray, size: int = 8) -> int:
    """Difference hash: robust to compression and small exposure changes, sensitive to layout changes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int(np.packbits(diff.flatten()).view(">u8")[0]) if size == 8 else int("".join("1" if b else "0" for b in diff.flatten()), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def sample_keyframes(path: str | Path, every_s: float = 0.5, min_change: int = 10, max_gap_s: float = 4.0,
                     max_frames: int | None = None) -> Iterator[SampledFrame]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every_s)))
    last_hash: int | None = None
    last_t = -1e9
    kept = 0
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = idx / fps
                h = dhash(frame)
                change = 64 if last_hash is None else hamming(h, last_hash)
                if last_hash is None or change >= min_change or (t - last_t) >= max_gap_s:
                    yield SampledFrame(idx, t, frame, h, change)
                    last_hash, last_t = h, t
                    kept += 1
                    if max_frames and kept >= max_frames:
                        break
            idx += 1
    finally:
        cap.release()


def video_info(path: str | Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return {"fps": fps, "frames": n, "duration_s": n / fps if fps else 0.0,
                "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}
    finally:
        cap.release()


# ------------------------------------------------------------------ DJI telemetry

_SRT_FIELD = re.compile(r"\[(\w+)\s*:\s*([-\d.]+)")
_SRT_TIME = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->")


def parse_dji_srt(text: str) -> list[dict[str, float]]:
    """Parse the per-frame telemetry DJI drones embed in .SRT sidecar files.

    Returns [{t_s, lat, lon, alt_m}] using whichever of latitude/longitude/rel_alt/abs_alt
    the firmware wrote. Unknown fields are ignored, so it degrades gracefully across models.
    """
    out: list[dict[str, float]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        tm = _SRT_TIME.search(block)
        if not tm:
            continue
        h, m, s, ms = (int(x) for x in tm.groups())
        fields = {k.lower(): float(v) for k, v in _SRT_FIELD.findall(block)}
        lat = fields.get("latitude", fields.get("lat"))
        lon = fields.get("longitude", fields.get("lon", fields.get("longtitude")))
        if lat is None or lon is None:
            continue
        out.append({"t_s": h * 3600 + m * 60 + s + ms / 1000, "lat": lat, "lon": lon,
                    "alt_m": fields.get("rel_alt", fields.get("altitude", fields.get("abs_alt", 0.0)))})
    return out

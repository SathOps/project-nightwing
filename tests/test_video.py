"""Real-footage path: keyframes, VLM output parsing, DJI telemetry, ingest with a fake VLM."""

from datetime import datetime

import cv2
import numpy as np
import pytest

from nightwing.config import ConfigError
from nightwing.indexing.store import FrameIndex
from nightwing.models import Frame
from nightwing.perception.perceiver import Perceiver
from nightwing.perception.video import dhash, hamming, parse_dji_srt, sample_keyframes
from nightwing.perception.vlm import VLMResult, parse_vlm_json
from nightwing.pipeline.video_ingest import ingest_video


@pytest.fixture
def clip(tmp_path):
    """4 s at 10 fps: 2 s of a static scene, then a red box (a 'car') slides in."""
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(40):
        img = np.full((120, 160, 3), 90, np.uint8)
        cv2.rectangle(img, (10, 80), (150, 110), (60, 60, 60), -1)
        if i >= 20:
            x = 10 + (i - 20) * 5
            cv2.rectangle(img, (x, 20), (x + 50, 60), (0, 0, 220), -1)
        w.write(img)
    w.release()
    return path


def test_static_scene_is_not_resent_to_the_vlm(clip):
    kfs = list(sample_keyframes(clip, every_s=0.2, min_change=6, max_gap_s=100))
    times = [k.t_s for k in kfs]
    assert times[0] == 0.0
    assert all(t >= 2.0 for t in times[1:])     # nothing new during the static first 2 s
    assert len(kfs) < 20                         # 20 candidates, far fewer keyframes


def test_dhash_is_stable_under_small_noise():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    noisy = np.clip(img.astype(int) + rng.integers(-3, 3, img.shape), 0, 255).astype(np.uint8)
    assert hamming(dhash(img), dhash(noisy)) <= 4


@pytest.mark.parametrize("raw", [
    '{"caption": "A red car parked on the road.", "objects": [{"class": "vehicle", "subtype": "car", "color": "red"}]}',
    '```json\n{"caption": "A red car parked on the road.", "objects": [{"class": "car", "color": "red"}]}\n```',
    'Sure! {"caption": "A red car parked on the road.", "objects": [{"type": "car", "colour": "Red"}]} hope this helps',
])
def test_vlm_json_is_parsed_leniently(raw):
    caption, objs = parse_vlm_json(raw)
    assert caption == "A red car parked on the road." and len(objs) == 1


def test_vlm_objects_become_detections(parser):
    f = Frame(frame_id=1, ts=datetime(2026, 11, 30, 10), description="x",
              vlm_objects=[{"class": "car", "color": "red", "action": "parked", "location": "driveway", "confidence": 0.9},
                           {"class": "man", "action": "walking"}, {"class": "tree"}])
    dets = Perceiver(parser)(f)
    assert [(d.object_class, d.color, d.action, d.zone) for d in dets] == [
        ("vehicle", "red", "parked", "driveway"), ("person", None, "walking", None)]


def test_dji_srt_parsing():
    srt = """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
[iso: 100] [latitude: 18.520812] [longitude: 73.856901] [rel_alt: 35.200 abs_alt: 590.1]</font>

2
00:00:01,000 --> 00:00:01,033
[latitude: 18.520900] [longitude: 73.857000] [rel_alt: 36.000]
"""
    pts = parse_dji_srt(srt)
    assert len(pts) == 2 and pts[1]["t_s"] == 1.0 and pts[0]["alt_m"] == pytest.approx(35.2)


class FakeVLM:
    name = "fake"
    model_id = "fake-1"

    def describe(self, image):
        red = int((image[:, :, 2] > 200).sum())
        if red > 300:
            return VLMResult("A red car moving along the road.",
                             [{"class": "vehicle", "subtype": "car", "color": "red", "action": "moving"}], model="fake")
        return VLMResult("An empty road beside a building.", model="fake")


def test_ingest_video_end_to_end(clip, prop, tmp_path):
    idx = FrameIndex(tmp_path / "v.db")
    rep = ingest_video(clip, prop, idx, FakeVLM(), datetime(2026, 11, 30, 10), zone="driveway",
                       out_dir=tmp_path / "out", every_s=0.2, min_change=6, embed=False)
    assert rep.keyframes == idx.count("frames")
    assert idx.query("SELECT COUNT(*) FROM detections WHERE color='red'")[0][0] >= 1
    assert idx.query("SELECT zone FROM detections LIMIT 1")[0][0] == "driveway"   # from the hover pose
    assert (tmp_path / "out" / "clip_fake" / "report.json").exists()


def test_vlm_output_guard_rejects_echoes_and_contradictions(parser):
    from nightwing.perception.perceiver import sanitize_vlm_objects

    caption = "Aerial view of houses and trees, no vehicles or people visible."
    objs = [{"class": "vehicle|person|animal", "subtype": "car|truck|...", "count": 0},
            {"class": "vehicle", "subtype": "car", "count": 1, "confidence": 0.9},
            {"class": "animal", "subtype": "dog", "count": 1, "confidence": 0.7}]
    kept, reasons = sanitize_vlm_objects(objs, caption)
    assert [o["subtype"] for o in kept] == ["dog"]
    assert reasons == ["schema echo", "contradicts caption"]
    f = Frame(frame_id=1, ts=datetime(2026, 11, 30, 10), description=caption, vlm_objects=objs[:2])
    assert Perceiver(parser)(f) == []      # everything rejected -> trust the caption's "nothing here"


def test_truncated_vlm_json_salvages_caption():
    caption, objs = parse_vlm_json('{"caption": "A white van parked by the gate", "objects": [{"class": "vehi')
    assert caption == "A white van parked by the gate" and objs == []
    assert parse_vlm_json("{")[0] == ""


class FlakyVLM:
    """Fails on the chosen calls (1-based), like a model server that times out."""

    name, model_id = "flaky", "flaky"

    def __init__(self, fail_on):
        self.fail_on, self.calls = fail_on, 0

    def describe(self, image):
        self.calls += 1
        if self.calls in self.fail_on:
            raise TimeoutError("model did not answer")
        return VLMResult(caption="A red car parked in the driveway.")


def test_one_failed_vlm_call_does_not_lose_the_clip(clip, prop, tmp_path):
    index = FrameIndex(":memory:")
    rep = ingest_video(clip, prop, index, FlakyVLM({2}), datetime(2026, 11, 30, 10), every_s=0.2, min_change=0,
                       out_dir=tmp_path, embed=False)
    assert rep.keyframes == 20 and index.count("frames") == 20
    assert [bool(r.caption) for r in rep.records[:3]] == [True, False, True]


def test_a_dead_vlm_stops_early_and_keeps_what_was_indexed(clip, prop, tmp_path):
    index, vlm = FrameIndex(":memory:"), FlakyVLM(set(range(4, 100)))
    rep = ingest_video(clip, prop, index, vlm, datetime(2026, 11, 30, 10), every_s=0.2, min_change=0,
                       out_dir=tmp_path, embed=False)
    assert vlm.calls == 8                          # 3 good, then 5 failures in a row
    assert rep.records[2].caption and (tmp_path / "clip_flaky" / "report.json").exists()


def test_ingest_names_the_mistake(clip, prop, tmp_path):
    index = FrameIndex(":memory:")
    for path, zone, message in ((tmp_path / "no.mp4", "parking", "video not found"), (clip, "roof", "not on the site map")):
        with pytest.raises(ConfigError, match=message):
            ingest_video(path, prop, index, FlakyVLM(set()), datetime(2026, 11, 30, 10), zone=zone, out_dir=tmp_path)

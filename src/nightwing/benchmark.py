"""Scalability benchmark.

Generates synthetic patrol footage of increasing length (a rotating cast of
hundreds of vehicles and people), pushes it through the full pipeline into a
fresh SQLite index, and measures:

* ingest throughput (frames/s through parse -> track -> rules -> index)
* index size on disk
* latency of the queries the agent actually issues
* size of the situation brief the LLM receives (must stay flat as footage grows)
"""

from __future__ import annotations

import os
import random
import statistics
import tempfile
import time
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from .agent.memory import approx_tokens
from .agent.toolkit import AnalystToolkit
from .indexing.store import FrameIndex
from .models import Frame, Telemetry
from .pipeline.runner import Pipeline
from .pipeline.video_ingest import hover_telemetry
from .site import PropertyMap

_COLORS = ["white", "black", "silver", "grey", "red", "blue", "green", "brown"]
_CARS = [("Toyota", "Innova"), ("Hyundai", "Creta"), ("Maruti", "Swift"), ("Honda", "City"), ("Tata", "Nexon"),
         ("Mahindra", "Thar"), ("Ford", "F150"), ("Kia", "Seltos"), ("Tesla", "Model 3")]
_GARMENTS = ["hoodie", "jacket", "shirt", "kurta", "raincoat", "uniform"]
_V_ACTIONS = ["entering through the {z}", "parked at the {z}", "leaving via the {z}", "moving along the {z}"]
_P_ACTIONS = ["walking across the {z}", "standing near the {z}", "waiting at the {z}", "crouching beside the {z}"]


def synthetic_stream(n_frames: int, prop: PropertyMap, seed: int = 0, cast: int = 800) -> Iterator[Telemetry | Frame]:
    rng = random.Random(seed)
    vehicles = [(rng.choice(_COLORS), *rng.choice(_CARS), f"MH{rng.randint(1, 50):02d} {rng.choice('ABCDEFGH')}"
                 f"{rng.choice('KLMNPRST')} {rng.randint(1000, 9999)}") for _ in range(cast // 2)]
    people = [(rng.choice(_COLORS), rng.choice(_GARMENTS)) for _ in range(cast // 2)]
    zones = list(prop.zones)
    start = datetime(2026, 11, 1, 6, 0)
    on_site_v: list[tuple] = []
    on_site_p: list[tuple] = []
    for i in range(n_frames):
        ts = start + timedelta(seconds=4 * i)
        if i % 400 == 0:  # the cast on site rotates
            on_site_v = rng.sample(vehicles, 6)
            on_site_p = rng.sample(people, 8)
        zone = zones[(i // 12) % len(zones)]
        zname = prop.zone_name(zone)
        parts = []
        if rng.random() < 0.3:
            c, mk, md, plate = rng.choice(on_site_v)
            text = f"a {c} {mk} {md} {rng.choice(_V_ACTIONS).format(z=zname)}"
            if rng.random() < 0.3:
                text += f", plate {plate}"
            parts.append(text)
        if rng.random() < 0.25:
            c, g = rng.choice(on_site_p)
            parts.append(f"a person in a {c} {g} {rng.choice(_P_ACTIONS).format(z=zname)}")
        desc = ("; ".join(parts) + ".") if parts else f"No activity at the {zname}."
        yield hover_telemetry(prop, zone, ts)
        yield Frame(frame_id=i + 1, ts=ts, mission_id=f"m{i // 120}", description=f"Frame {i + 1}: {desc[:1].upper()}{desc[1:]}")


def _timed(fn, repeat: int = 5) -> float:  # fn is called immediately, so closing over loop variables is safe
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 2)


def run_benchmark(sizes: list[int], console=None) -> list[dict]:
    prop = PropertyMap.load()
    rows = []
    for n in sizes:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "bench.db"
            index = FrameIndex(db, batch_size=2000)
            pipe = Pipeline(prop, index)
            t0 = time.perf_counter()
            pipe.run(synthetic_stream(n, prop))
            ingest_s = time.perf_counter() - t0
            index.flush()
            size_mb = sum(os.path.getsize(p) for p in Path(tmp).glob("bench.db*")) / 1e6

            tk = AnalystToolkit(index, prop)
            some_entity = index.query("SELECT entity_id FROM entities WHERE object_class='vehicle' LIMIT 1")[0][0]
            brief = tk.situation_brief(1200)
            row = {
                "frames": n,
                "footage_hours": round(n * 4 / 3600, 1),
                "ingest_fps": int(n / ingest_s),
                "index_mb": round(size_mb, 1),
                "entities": index.count("entities"),
                "q_nl_trucks_ms": _timed(lambda: tk.search_footage("show all truck events")),
                "q_people_gate_night_ms": _timed(lambda: tk.search_footage("people at the main gate after 22:00")),
                "q_fulltext_ms": _timed(lambda: tk.search.fulltext("crouching raincoat")),
                "q_entity_profile_ms": _timed(lambda: tk.entity_profile(some_entity)),
                "brief_build_ms": _timed(lambda: tk.situation_brief(1200), repeat=3),
                "brief_tokens": approx_tokens(brief),
            }
            rows.append(row)
            if console:
                console.print(f"[dim]{n:,} frames: {row['ingest_fps']:,} fps, {row['index_mb']} MB, "
                              f"NL query {row['q_nl_trucks_ms']} ms, brief {row['brief_tokens']} tokens[/]")
            index.close()
    return rows

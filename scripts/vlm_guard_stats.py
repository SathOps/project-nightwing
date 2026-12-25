"""How often VLM object lists fail the output guard (schema echo, self-contradiction, empty claims).

    python scripts/vlm_guard_stats.py results/video/*_ollama/report.json results/vlm_comparison*.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from nightwing.perception.perceiver import sanitize_vlm_objects


def records(path: str):
    data = json.load(open(path))
    if "records" in data:                       # ingest report
        yield from data["records"]
    else:                                       # comparison file: only generative backends have objects
        for name, rows in data["rows"].items():
            if name != "blip":
                yield from rows


def main(paths: list[str]) -> None:
    total = Counter()
    for p in paths:
        c = Counter()
        for r in records(p):
            kept, rejected = sanitize_vlm_objects(r.get("objects") or [], r.get("caption", ""))
            c["frames"] += 1
            c["object_entries"] += len(r.get("objects") or [])
            c["kept"] += len(kept)
            c["frames_with_kept_objects"] += bool(kept)
            for reason in rejected:
                c[reason] += 1
        total += c
        print(p, dict(c))
    print("TOTAL", dict(total))


if __name__ == "__main__":
    main(sys.argv[1:])

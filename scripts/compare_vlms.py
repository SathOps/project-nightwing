"""Run several VLM backends on the same keyframes and write a side-by-side table.

    python scripts/compare_vlms.py --video data/videos/oak_park_residential.webm --n 8
    python scripts/compare_vlms.py --vlms blip,ollama,gemini

Output: results/vlm_comparison.{json,md} and the frames under results/vlm_comparison/
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import cv2

from nightwing.config import RESULTS_DIR, load_dotenv, rel
from nightwing.perception.perceiver import sanitize_vlm_objects
from nightwing.perception.video import sample_keyframes
from nightwing.perception.vlm import PROMPT_VERSION, make_vlm


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="append", default=None)
    ap.add_argument("--n", type=int, default=6, help="keyframes per video")
    default = ["blip", "ollama"] + (["gemini"] if os.environ.get("GOOGLE_API_KEY") else [])
    ap.add_argument("--vlms", default=",".join(default))
    args = ap.parse_args()
    videos = args.video or ["data/videos/glencoe_station.webm", "data/videos/oak_park_residential.webm"]

    out_dir = RESULTS_DIR / "vlm_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for v in videos:
        kfs = list(sample_keyframes(v, every_s=1.0, min_change=20, max_gap_s=8))
        step = max(1, len(kfs) // args.n)
        for k in kfs[::step][: args.n]:
            p = out_dir / f"{Path(v).stem}_{k.t_s:06.1f}.jpg"
            cv2.imwrite(str(p), k.image)
            frames.append((rel(p), k.image))

    table: dict[str, list[dict]] = {}
    for name in args.vlms.split(","):
        try:
            vlm = make_vlm(name)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {name}: {exc}")
            continue
        rows = []
        for path, img in frames:
            r = vlm.describe(img)
            rows.append({"frame": path, "caption": r.caption, "objects": r.objects, "tags": r.tags,
                         "latency_s": round(r.latency_s, 2)})
            print(f"[{name}] {r.latency_s:5.1f}s {r.caption[:100]}")
        table[name] = rows

    def guard_stats(rows):
        reasons: list[str] = []
        kept = 0
        for r in rows:
            k, rej = sanitize_vlm_objects(r["objects"], r["caption"])
            kept += len(k)
            reasons += rej
        return {"object_entries": sum(len(r["objects"]) for r in rows), "kept_by_guard": kept,
                "schema_echo": reasons.count("schema echo"), "contradicts_caption": reasons.count("contradicts caption"),
                "empty_claim": reasons.count("empty claim")}

    summary = {n: {"median_latency_s": round(statistics.median(r["latency_s"] for r in rows), 2),
                   "mean_caption_words": round(statistics.mean(len(r["caption"].split()) for r in rows), 1),
                   "frames_with_objects": sum(1 for r in rows if r["objects"]), **guard_stats(rows)}
               for n, rows in table.items()}
    out = {"prompt_version": PROMPT_VERSION, "summary": summary, "rows": table}
    (RESULTS_DIR / "vlm_comparison.json").write_text(json.dumps(out, indent=2))
    md = ["| frame | " + " | ".join(table) + " |", "|---" * (len(table) + 1) + "|"]
    for i, (path, _) in enumerate(frames):
        cells = [table[n][i]["caption"].replace("|", "/") for n in table]
        md.append(f"| `{Path(path).name}` | " + " | ".join(cells) + " |")
    md += ["", "| backend | median latency | mean caption words | frames with structured objects |", "|---|---|---|---|"]
    md += [f"| {n} | {s['median_latency_s']} s | {s['mean_caption_words']} | {s['frames_with_objects']}/{len(frames)} |"
           for n, s in summary.items()]
    (RESULTS_DIR / "vlm_comparison.md").write_text("\n".join(md))
    print("\n".join(md[-(len(summary) + 2):]))


if __name__ == "__main__":
    main()

"""Builds the report figures from the result files in results/ and the main index.

    python report/make_figures.py
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical slots 1-3 and the fixed status palette (light surface)
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
SEV = {"critical": "#d03b3b", "high": "#ec835a", "medium": "#fab219", "low": "#6da7ec", "info": "#9a9893"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": SURF,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False,
})


def fig_robustness() -> None:
    xs, f1, rec, prec = [], [], [], []
    for n in range(5):
        p = RES / f"eval_noise_x{n}.json"
        if not p.exists():
            continue
        agg = json.loads(p.read_text())["aggregate"]
        xs.append(n)
        f1.append(agg["detection_f1"][0])
        rec.append(agg["alert_recall"][0])
        prec.append(agg["alert_precision"][0])
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for ys, color, label in [(rec, S1, "Alert recall"), (prec, S2, "Alert precision"), (f1, S3, "Detection F1")]:
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8.5)
    ax.set_xticks(xs, [f"×{x}" for x in xs])
    ax.set_xlabel("caption noise multiplier (miss rate, attribute dropout, distractors)")
    ax.set_ylim(0.75, 1.02)
    ax.set_xlim(-0.2, max(xs) + 1.1)
    ax.set_title("Robustness to noisier captions (mean of 5 seeds)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", dpi=200)
    plt.close(fig)


def fig_scalability() -> None:
    rows = json.loads((RES / "benchmark.json").read_text())
    hours = [r["footage_hours"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    panels = [("ingest_fps", "Ingest throughput (frames/s)", S1), ("q_nl_trucks_ms", "NL query latency (ms)", S2),
              ("brief_tokens", "Agent brief size (tokens)", S3)]
    for ax, (key, title, color) in zip(axes, panels, strict=True):
        ys = [r[key] for r in rows]
        ax.plot(hours, ys, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2)
        for k, (x, y) in enumerate(zip(hours, ys, strict=True)):
            ax.annotate(f"{y:,.0f}" if y >= 100 else f"{y:g}", (x, y), xytext=(0, 7 if k % 2 == 0 else -13),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("hours of footage")
        ax.set_ylim(0, max(ys) * 1.3)
        ax.set_xlim(-25, max(hours) * 1.15)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    fig.tight_layout()
    fig.savefig(OUT / "scalability.png", dpi=200)
    plt.close(fig)


def fig_timeline() -> None:
    db = sqlite3.connect(ROOT / "data" / "nightwing.db")
    alerts = db.execute("SELECT ts, severity, title FROM alerts ORDER BY ts").fetchall()
    missions = db.execute("SELECT mission_id, MIN(ts), MAX(ts) FROM telemetry WHERE mode != 'docked' GROUP BY 1").fetchall()
    t0 = datetime.fromisoformat(db.execute("SELECT MIN(ts) FROM frames").fetchone()[0][:13] + ":00")

    def hrs(s: str) -> float:
        return (datetime.fromisoformat(s) - t0).total_seconds() / 3600

    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    for _, a, b in missions:
        ax.add_patch(Rectangle((hrs(a), -0.35), max(hrs(b) - hrs(a), 0.05), 0.7, color="#b7d3f6", lw=0))
    order = ["low", "medium", "high", "critical"]
    for ts, sev, _title in alerts:
        y = 1 + order.index(sev) if sev in order else 1
        ax.plot(hrs(ts), y, "o", color=SEV[sev], ms=7, mec="white", mew=1.2)
    labelled = {"Loitering", "Perimeter breach", "Fire or smoke", "Repeat vehicle", "Geofence breach", "Watchlist match",
                "Low battery"}
    for ts, sev, title in alerts:
        if title in labelled:
            labelled.discard(title)
            y = 1 + order.index(sev)
            ax.annotate(title, (hrs(ts), y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_yticks([0, 1, 2, 3, 4], ["sorties", "low", "medium", "high", "critical"])
    ticks = list(range(0, 25, 3))
    ax.set_xticks(ticks, [f"{(t0.hour + t) % 24:02d}:00" for t in ticks])
    ax.set_xlim(-0.3, 24.3)
    ax.set_ylim(-0.7, 4.9)
    ax.grid(axis="y", visible=False)
    ax.set_title("The simulated day: 48 patrol sorties and every alert, by severity", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "timeline.png", dpi=200)
    plt.close(fig)


def fig_keyframes() -> None:
    reps = {}
    for p in sorted((RES / "video").glob("*_blip/report.json")):
        r = json.loads(p.read_text())
        reps[Path(r["video"]).stem.replace("_", " ")] = (r["raw_frames"], r["keyframes"])
    if not reps:
        return
    fig, ax = plt.subplots(figsize=(7.4, 1.8))
    names = list(reps)
    for i, n in enumerate(names):
        raw, kf = reps[n]
        ax.barh(i, raw, color="#cde2fb", height=0.55)
        ax.barh(i, kf, color=S1, height=0.55)
        ax.annotate(f"{kf} of {raw:,} frames sent to the VLM ({100 * (1 - kf / raw):.1f}% fewer calls)",
                    (raw, i), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("frames (dark: keyframes sent to the VLM; light: all frames)")
    ax.set_xlim(0, max(r for r, _ in reps.values()) * 2.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("Keyframe selection on the two sample clips", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "keyframes.png", dpi=200)
    plt.close(fig)


def fig_site_3d() -> None:
    """The site as a 3D model: extruded zones, two flight tracks at true altitude, camera sight-lines."""
    import math

    import numpy as np
    import yaml
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    prop = yaml.safe_load((ROOT / "config" / "property.yaml").read_text())
    db = sqlite3.connect(ROOT / "data" / "nightwing.db")
    heights = {"building": 9.0, "perimeter": 2.6, "entry": 3.2, "access": 0.25, "open": 0.12}
    override = {"garage": 5.0, "warehouse": 11.0}
    colours = {"building": "#94a3b8", "perimeter": "#64748b", "entry": "#cbd5e1", "access": "#475569", "open": "#4d7a5c"}

    fig = plt.figure(figsize=(7.2, 5.2))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)   # draw order = zorder below
    ax.set_facecolor("white")
    gf = prop["geofence"]
    gx = [p[0] for p in gf] + [gf[0][0]]
    gy = [p[1] for p in gf] + [gf[0][1]]
    ax.plot(gx, gy, [0] * len(gx), color=SEV["critical"], lw=1, ls="--")
    for key, z in prop["zones"].items():
        poly = z["polygon"]
        x0, x1 = min(p[0] for p in poly), max(p[0] for p in poly)
        y0, y1 = min(p[1] for p in poly), max(p[1] for p in poly)
        h = override.get(key, heights.get(z["kind"], 0.2))
        c = colours.get(z["kind"], "#888888")
        v = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0],
                      [x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]])
        faces = [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]], [v[0], v[1], v[5], v[4]],
                 [v[2], v[3], v[7], v[6]], [v[1], v[2], v[6], v[5]], [v[4], v[7], v[3], v[0]]]
        ax.add_collection3d(Poly3DCollection(faces, facecolor=c, edgecolor="#334155", linewidths=0.3, alpha=0.9,
                                             zorder=1))
        if z["kind"] in ("building", "entry"):
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, h + 2, z["name"], fontsize=6.5, color=INK, ha="center",
                    zorder=20, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})

    def track(mission):
        return db.execute("SELECT x_m, y_m, alt_m, heading_deg, gimbal_pitch_deg, mode FROM telemetry "
                          "WHERE mission_id=? ORDER BY ts", (mission,)).fetchall()

    for mission, colour, label in (("patrol-1201-0230", S1, "patrol sortie 02:30"),
                                   ("night-watch", S2, "night-watch sortie 23:50")):
        rows = track(mission)
        if rows:
            ax.plot([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], color=colour, lw=1.8,
                    label=label, zorder=10)
    for x, y, alt, hdg, pitch, mode in track("patrol-1201-0230")[::7]:
        if mode != "hold":
            continue
        d = alt / math.tan(math.radians(-min(pitch, -5)))
        tx, ty = x + d * math.sin(math.radians(hdg)), y + d * math.cos(math.radians(hdg))
        ax.plot([x, tx], [y, ty], [alt, 0.3], color="#0ea5e9", lw=0.6, alpha=0.7, zorder=5)
        ax.scatter([tx], [ty], [0.3], color="#0ea5e9", s=5, zorder=6)
    ax.scatter([0], [0], [0], marker="s", color=INK, s=18, zorder=12)
    ax.set_xlim(-70, 85)
    ax.set_ylim(-75, 70)
    ax.set_zlim(0, 45)
    ax.set_box_aspect((155, 145, 68))      # height exaggerated 1.5x so the flight altitude reads
    ax.view_init(elev=28, azim=-58)
    ax.set_xlabel("east (m)", fontsize=7, labelpad=-2)
    ax.set_ylabel("north (m)", fontsize=7, labelpad=-2)
    ax.set_zlabel("alt (m)", fontsize=7, labelpad=-4)
    ax.tick_params(labelsize=6, pad=-2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.96, 1))
        axis.pane.set_edgecolor("#e4e3df")
    ax.grid(True, color="#e4e3df", lw=0.4)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=S1, lw=1.8, label="patrol sortie 02:30"),
               Line2D([], [], color=S2, lw=1.8, label="night-watch sortie 23:50"),
               Line2D([], [], color="#0ea5e9", lw=1, label="camera line of sight"),
               Line2D([], [], color=SEV["critical"], lw=1, ls="--", label="geofence")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False, ncol=2, bbox_to_anchor=(0.02, 0.98))
    fig.subplots_adjust(left=-0.05, right=1.03, top=1.06, bottom=-0.04)
    fig.savefig(OUT / "site_3d.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_dashboard() -> None:
    """Crop the README's dashboard screenshots (docs/images) to their content area for the PDF."""
    from PIL import Image

    crops = {  # (left, top, right, bottom) in the 1440x1240 captures; drops the sidebar, hero header and tab bar
        "overview": (372, 300, 1368, 1225),
        "replay": (372, 300, 1368, 1205),
        "safety": (372, 316, 1368, 1215),
        "video": (372, 300, 1368, 960),
    }
    for name, box in crops.items():
        src = ROOT / "docs" / "images" / f"dashboard_{name}.jpg"
        if src.exists():
            Image.open(src).crop(box).save(OUT / f"dashboard_{name}.jpg", quality=88, optimize=True)


if __name__ == "__main__":
    for fn in (fig_robustness, fig_scalability, fig_timeline, fig_site_3d, fig_keyframes, fig_dashboard):
        fn()
        print("ok", fn.__name__)

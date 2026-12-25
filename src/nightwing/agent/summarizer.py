"""Video summarisation.

Two levels, both grounded in the index rather than in raw frames:

* `one_sentence()`  - the whole footage in one sentence
* `key_events()`    - a short ranked timeline used by the summary view

The deterministic version is always available. When an LLM is configured,
`polish()` rewrites the same facts into nicer prose, and the facts list is
the only thing it sees, so it has nothing to hallucinate from.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..indexing.store import ts_str
from ..models import Severity
from .toolkit import AnalystToolkit

log = logging.getLogger(__name__)

_CLASS_WORDS = {"vehicle": ("vehicle", "vehicles"), "person": ("person", "people"),
                "animal": ("animal", "animals"), "package": ("package", "packages"), "hazard": ("hazard", "hazards")}


def _n(count: int, cls: str) -> str:
    one, many = _CLASS_WORDS.get(cls, (cls, cls + "s"))
    return f"{count} {one if count == 1 else many}"


def facts(tk: AnalystToolkit) -> dict[str, Any]:
    span = tk.span()
    stats = tk.search.stats()
    ents = [e for e in tk.search.entities() if e["sightings"] >= 2 or e["object_class"] == "hazard"]
    alerts = tk.search.alerts(Severity.LOW)
    hours = round((span[1] - span[0]).total_seconds() / 3600) if span else 0
    repeat = [e for e in ents if e["object_class"] == "vehicle" and len(e["visits"]) >= 2 and not e["allowlisted"]]
    security = [a for a in alerts if a["category"] == "security"]
    # one line per incident type: cite when it *started*, rank by the worst severity it reached
    first: dict[str, dict] = {}
    worst: dict[str, int] = {}
    for a in sorted(security, key=lambda r: r["ts"]):
        if a["rule_id"] in ("repeat_vehicle", "after_hours_person", "unattended_object"):
            continue  # covered by the repeat-vehicle phrase or by the incidents themselves
        first.setdefault(a["rule_id"], a)
        worst[a["rule_id"]] = max(worst.get(a["rule_id"], 0), a["severity_rank"])
    ranked = sorted(first.values(), key=lambda r: (-worst[r["rule_id"]], r["ts"]))
    top = sorted(ranked[:3], key=lambda r: r["ts"])
    return {
        "site": tk.prop.name, "hours": hours, "sorties": stats["missions"], "frames": stats["frames"],
        "minutes": max(1, round((span[1] - span[0]).total_seconds() / 60)) if span else 0,
        "classes": Counter(e["object_class"] for e in ents),
        "repeat_vehicles": [(e["label"], [v["start"][11:16] for v in e["visits"]]) for e in repeat],
        "top_alerts": [(a["ts"][11:16], a["title"], tk.zname(a["zone"])) for a in top],
        "n_alerts": len(tk.search.alerts()),
        "n_critical": sum(1 for a in tk.search.alerts() if a["severity"] == "critical"),
    }


def one_sentence(tk: AnalystToolkit) -> str:
    f = facts(tk)
    if not f["frames"]:
        return "No footage has been indexed yet."
    cls = f["classes"]
    seen = " and ".join(_n(cls[c], c) for c in ("vehicle", "person") if cls.get(c)) or "no vehicles or people"
    parts = []
    for label, times in f["repeat_vehicles"][:1]:
        parts.append(f"a {label.lower().replace('ford', 'Ford').replace('f150', 'F150')} that entered "
                     f"{'twice' if len(times) == 2 else str(len(times)) + ' times'} ({' and '.join(times)})")
    for ts, title, zone in f["top_alerts"]:
        parts.append(f"{_phrase(title, zone)} at {ts}")
    if parts:
        notable = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        tail = f"; the main events were {notable}"
    else:
        tail = "; nothing unusual happened"
    crit = f", {f['n_critical']} of them critical" if f["n_critical"] else ""
    if f["hours"] >= 1:
        span = f"Over {f['hours']} hours and {f['sorties']} patrol sorties"
    else:
        span = f"Across {f['minutes']} minutes of footage from {f['sorties']} clip(s)"
    return f"{span} the drone logged {seen} at {f['site']}{tail}, with {f['n_alerts']} alerts in total{crit}."


def _phrase(title: str, zone: str) -> str:
    t = title.lower()
    if "loiter" in t:
        return f"a person loitering at the {zone}"
    if "perimeter" in t:
        return f"someone climbing the {zone}"
    if "fire" in t or "smoke" in t:
        return f"smoke at the {zone}"
    if "watchlist" in t:
        return f"a watchlisted vehicle at the {zone}"
    if "after-hours" in t:
        return f"an after-hours intruder at the {zone}"
    return f"{t} at the {zone}"


def key_events(tk: AnalystToolkit, limit: int = 14) -> list[str]:
    """Medium+ alerts plus arrivals of confirmed entities, in time order. Alerts are never dropped."""
    since = tk.index.focus_start()
    after = (ts_str(since) if since else "",)
    alerts = [(r[0], f"{r[0][11:16]} [{r[1]}] {r[2]}") for r in tk.index.query(
        "SELECT ts, severity, message FROM alerts WHERE severity_rank >= 2 AND ts >= ? ORDER BY ts", after)]
    confirmed = {e["entity_id"] for e in tk.search.entities() if e["sightings"] >= 2 and e["object_class"] != "animal"}
    arrivals = [(r[0], f"{r[0][11:16]} {r[2]}") for r in tk.index.query(
        "SELECT ts, entity_id, message FROM events WHERE kind IN ('arrival','new_entity') AND ts >= ? ORDER BY ts", after)
        if r[1] in confirmed]
    keep = alerts + arrivals[: max(0, limit - len(alerts))]
    return [m for _, m in sorted(keep)]


def polish(tk: AnalystToolkit, chat_model) -> str:
    """LLM rewrite of the deterministic summary. Falls back to the draft if the model fails."""
    base = one_sentence(tk)
    try:
        msg = chat_model.invoke([
            SystemMessage(content=(
                "You edit one-sentence security summaries for a property owner. Rewrite the draft so it reads "
                "naturally. Do not add, drop or change any fact, time or number. One sentence, at most 55 words.")),
            HumanMessage(content=f"Draft:\n{base}\n\nRewritten sentence:"),
        ])
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        text = text.strip().strip('"')
    except Exception:  # noqa: BLE001 - summary must never fail the caller
        log.warning("summary rewrite failed; using the deterministic sentence", exc_info=True)
        return base
    # fact-preservation check: every time and number in the draft must survive the rewrite
    must_keep = set(re.findall(r"\d{1,2}:\d{2}|\b\d+\b", base))
    if not (10 < len(text) < 600) or not must_keep <= set(re.findall(r"\d{1,2}:\d{2}|\b\d+\b", text)):
        return base
    return text


# ------------------------------------------------------------ real-clip summary

def clip_summary(records: list[dict], chat_model=None) -> str:
    """One-sentence narrative of a real clip from its keyframe captions.

    With a chat model, the time-ordered captions are condensed into one sentence. Without one,
    a deterministic sentence is built from the objects the VLM reported most often.
    """
    if not records:
        return "The clip produced no keyframes."
    duration = records[-1]["t_s"]
    if chat_model is not None:
        lines = "\n".join(f"t={r['t_s']:.0f}s: {r['caption']}" for r in records)
        try:
            msg = chat_model.invoke([
                SystemMessage(content=("You summarise drone patrol clips for a security log. Using only the "
                                       "frame captions given, write ONE sentence (max 40 words) saying what the "
                                       "drone saw and anything that changed over the clip. No speculation.")),
                HumanMessage(content=f"Clip length {duration:.0f} s. Keyframe captions:\n{lines}"),
            ])
            text = (msg.content if isinstance(msg.content, str) else str(msg.content)).strip().strip('"')
            if 10 < len(text) < 400:
                return text
        except Exception:  # noqa: BLE001 - fall through to the deterministic sentence
            log.warning("clip summary failed; using the deterministic sentence", exc_info=True)
    counts: Counter = Counter()
    for r in records:
        for o in r.get("objects") or []:
            cls = str(o.get("subtype") or o.get("class") or "").lower()
            if cls:
                counts[f"{cls}s" if not cls.endswith("s") else cls] += 1
        if not r.get("objects"):  # BLIP runs: fall back to confident CLIP tags
            for tag, p in r.get("tags") or []:
                if p >= 0.25:
                    counts[tag.removeprefix("a ").removeprefix("an ")] += 1
    top = ", ".join(k for k, _ in counts.most_common(3)) or "no notable objects"
    scene = records[len(records) // 2]["caption"].rstrip(".")
    return f"A {duration:.0f}-second clip ({len(records)} keyframes) mostly showing {top}; mid-clip: {scene.lower()}."

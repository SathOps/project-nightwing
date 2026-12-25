"""Scores a pipeline run against the simulator's ground truth.

The simulator knows, for every frame, which scripted actors were inside the
camera footprint. That lets us measure the whole chain instead of eyeballing
logs:

* detection precision / recall   (caption -> parser, per object class)
* zone accuracy                  (caption mention or geo-projection)
* entity resolution              (fragmentation: entities per real actor;
                                  purity: share of an entity's detections that
                                  belong to its majority actor)
* alert precision / recall       (vs. the scenario's expected_alerts, +/- tolerance)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from .models import Alert, Detection, Frame
from .simulation.scenario import Scenario

_KIND_TO_CLASS = {"vehicle": "vehicle", "person": "person", "package": "package", "hazard": "hazard", "animal": "animal"}


@dataclass
class EvalReport:
    detection: dict[str, dict[str, float]] = field(default_factory=dict)
    zone_accuracy: float = 0.0
    entity: dict[str, Any] = field(default_factory=dict)
    alerts: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"detection": self.detection, "zone_accuracy": self.zone_accuracy, "entity": self.entity,
                "alerts": self.alerts}


class FrameRecorder:
    """Collects (frame, detections) pairs during a run for later scoring."""

    def __init__(self) -> None:
        self.records: list[tuple[Frame, list[Detection]]] = []

    def wrap(self, perceiver):
        def _perceive(frame: Frame) -> list[Detection]:
            dets = perceiver(frame)
            self.records.append((frame, dets))
            return dets
        return _perceive


def evaluate(scenario: Scenario, records: list[tuple[Frame, list[Detection]]], alerts: list[Alert],
             tolerance_min: float = 10, merges: list[tuple[str, str]] | None = None) -> EvalReport:
    rep = EvalReport()
    remap = dict(merges or [])

    def resolve(eid: str | None) -> str | None:
        seen = set()
        while eid in remap and eid not in seen:
            seen.add(eid)
            eid = remap[eid]
        return eid

    # ---------------------------------------------------------- detections
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    zone_ok = zone_n = 0
    actor_entities: dict[str, Counter] = defaultdict(Counter)
    entity_actors: dict[str, Counter] = defaultdict(Counter)

    for frame, dets in records:
        truth = [t for t in (frame.truth or []) if t.get("actor")]
        # real but unscripted background objects (birds, a cat) are neither hits nor false alarms
        background = Counter(t["class"] for t in (frame.truth or []) if t.get("kind") == "distractor" and t.get("real"))
        unmatched = list(range(len(truth)))
        for d in dets:
            match = None
            for i in unmatched:
                if _KIND_TO_CLASS.get(truth[i]["kind"]) == d.object_class:
                    match = i
                    break
            if match is None:
                if background[d.object_class] > 0:
                    background[d.object_class] -= 1
                else:
                    fp[d.object_class] += 1
                continue
            unmatched.remove(match)
            t = truth[match]
            tp[d.object_class] += 1
            zone_n += 1
            zone_ok += int(d.zone == t["zone"])
            eid = resolve(d.entity_id)
            if eid:
                actor_entities[t["actor"]][eid] += 1
                entity_actors[eid][t["actor"]] += 1
        for i in unmatched:
            fn[_KIND_TO_CLASS.get(truth[i]["kind"], "other")] += 1

    classes = sorted(set(tp) | set(fp) | set(fn))
    for c in classes + ["overall"]:
        t = sum(tp.values()) if c == "overall" else tp[c]
        p_ = sum(fp.values()) if c == "overall" else fp[c]
        n_ = sum(fn.values()) if c == "overall" else fn[c]
        prec = t / (t + p_) if t + p_ else 0.0
        rec = t / (t + n_) if t + n_ else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rep.detection[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
                            "tp": t, "fp": p_, "fn": n_}
    rep.zone_accuracy = round(zone_ok / zone_n, 3) if zone_n else 0.0

    # ----------------------------------------------------- entity resolution
    frag = {a: len(c) for a, c in actor_entities.items()}
    # main entity coverage: share of an actor's detections that landed on its dominant entity
    coverage = {a: round(c.most_common(1)[0][1] / sum(c.values()), 3) for a, c in actor_entities.items()}
    purity_num = sum(c.most_common(1)[0][1] for c in entity_actors.values())
    purity_den = sum(sum(c.values()) for c in entity_actors.values())
    rep.entity = {
        "actors": len(actor_entities),
        "entities_per_actor": frag,
        "dominant_entity_coverage": coverage,
        "mean_coverage": round(sum(coverage.values()) / len(coverage), 3) if coverage else 0.0,
        "purity": round(purity_num / purity_den, 3) if purity_den else 0.0,
    }

    # ---------------------------------------------------------------- alerts
    tol = timedelta(minutes=tolerance_min)
    matched_alerts: set[str] = set()
    hits, misses = [], []
    for exp in scenario.expected_alerts:
        cand = [a for a in alerts if a.rule_id == exp.rule and abs(a.ts - exp.at) <= tol
                and a.alert_id not in matched_alerts]
        if cand:
            best = min(cand, key=lambda a: abs(a.ts - exp.at))
            matched_alerts.add(best.alert_id)
            hits.append({"rule": exp.rule, "expected": f"{exp.at:%H:%M}", "fired": f"{best.ts:%H:%M:%S}",
                         "delay_s": int((best.ts - exp.at).total_seconds())})
        else:
            misses.append({"rule": exp.rule, "expected": f"{exp.at:%H:%M}"})
    matched_keys = {(a.rule_id, a.entity_id) for a in alerts if a.alert_id in matched_alerts}
    extra = [a for a in alerts if a.alert_id not in matched_alerts
             and not (a.escalation and (a.rule_id, a.entity_id) in matched_keys)]
    n_exp = len(scenario.expected_alerts)
    precision = len(hits) / (len(hits) + len(extra)) if hits or extra else 0.0
    rep.alerts = {
        "expected": n_exp, "hits": len(hits), "misses": misses, "unexpected": [
            {"rule": a.rule_id, "at": f"{a.ts:%H:%M}", "message": a.message} for a in extra],
        "recall": round(len(hits) / n_exp, 3) if n_exp else 0.0,
        "precision": round(precision, 3),
        "matched": hits,
    }
    return rep


# ---------------------------------------------------------------------- driver

def run_evaluation(scenario_path, seeds: int = 1, noise: float = 1.0, zone_omit: float | None = None) -> dict[str, Any]:
    """Run the scenario `seeds` times with re-drawn caption noise and aggregate the metrics."""
    import statistics

    from .indexing.store import FrameIndex
    from .perception.perceiver import Perceiver
    from .perception.text_parser import CaptionParser
    from .pipeline.runner import Pipeline
    from .simulation.simulator import Simulator
    from .site import PropertyMap

    prop = PropertyMap.load()
    runs = []
    for i in range(seeds):
        sc = Scenario.load(scenario_path)
        sc.seed = sc.seed + i
        for key in ("miss_rate", "attribute_dropout", "distractor_rate"):
            sc.noise[key] = min(0.95, float(sc.noise.get(key, 0.0)) * noise)
        if zone_omit is not None:
            sc.noise["zone_omit_rate"] = zone_omit
        rec = FrameRecorder()
        pipe = Pipeline(prop, FrameIndex(":memory:"), perceiver=rec.wrap(Perceiver(CaptionParser.for_property(prop))))
        stats = pipe.run(Simulator(sc, prop).stream())
        rep = evaluate(sc, rec.records, pipe.alerts, merges=pipe.tracker.merges).as_dict()
        rep["seed"] = sc.seed
        rep["throughput_fps"] = stats.summary()["throughput_fps"]
        runs.append(rep)

    def series(fn) -> list[float]:
        return [fn(r) for r in runs]

    metrics = {
        "detection_precision": series(lambda r: r["detection"]["overall"]["precision"]),
        "detection_recall": series(lambda r: r["detection"]["overall"]["recall"]),
        "detection_f1": series(lambda r: r["detection"]["overall"]["f1"]),
        "zone_accuracy": series(lambda r: r["zone_accuracy"]),
        "entity_coverage": series(lambda r: r["entity"]["mean_coverage"]),
        "entity_purity": series(lambda r: r["entity"]["purity"]),
        "entities_per_actor": series(lambda r: statistics.mean(r["entity"]["entities_per_actor"].values() or [0])),
        "alert_recall": series(lambda r: r["alerts"]["recall"]),
        "alert_precision": series(lambda r: r["alerts"]["precision"]),
        "alert_delay_s": series(lambda r: statistics.mean([m["delay_s"] for m in r["alerts"]["matched"]] or [0])),
    }
    lower_is_better = {"entities_per_actor", "alert_delay_s"}
    aggregate = {k: (round(statistics.mean(v), 4), round(max(v) if k in lower_is_better else min(v), 4))
                 for k, v in metrics.items()}
    from .config import rel

    return {"scenario": rel(scenario_path), "seeds": seeds, "noise": noise, "zone_omit": zone_omit,
            "aggregate": aggregate, "runs": runs}

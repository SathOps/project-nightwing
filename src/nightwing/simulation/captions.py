"""Renders what the camera sees into the kind of sentence a VLM would write.

Noise is deliberate. A real captioner misses objects, drops attributes
("a blue pickup" instead of "a blue Ford F150"), cannot see colour in IR
footage and occasionally hallucinates. The downstream pipeline has to cope
with all of that, so the simulator produces it on purpose (seeded, so every
run is reproducible).
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Any

from ..site import PropertyMap
from .scenario import Actor, Scenario

SUBTYPE_WORDS = {
    "pickup_truck": "pickup truck", "suv": "SUV", "sedan": "sedan", "van": "van",
    "box_truck": "box truck", "hatchback": "hatchback", "motorcycle": "motorcycle",
}

VEHICLE_ACTIONS = {
    "entering": ["entering through the {z}", "driving in through the {z}", "pulling in at the {z}"],
    "exiting": ["leaving via the {z}", "driving out through the {z}", "exiting at the {z}"],
    "parked": ["parked at the {z}", "parked in the {z}", "stationary near the {z}", "idling at the {z}"],
    "moving": ["moving along the {z}", "driving up the {z}", "passing through the {z}"],
}
VEHICLE_ACTIONS_NOZONE = {
    "entering": ["entering", "pulling in"], "exiting": ["driving away", "leaving"],
    "parked": ["parked", "stationary"], "moving": ["moving slowly", "driving"],
}
PERSON_ACTIONS = {
    "standing": ["standing near the {z}", "standing still by the {z}", "waiting at the {z}"],
    "loitering": ["pacing back and forth at the {z}", "lingering by the {z}", "hanging around the {z}"],
    "walking": ["walking across the {z}", "walking along the {z}", "strolling through the {z}"],
    "climbing": ["climbing over the {z}", "scaling the {z}"],
    "crouching": ["crouching beside the {z}", "kneeling in the shadows near the {z}"],
    "running": ["running along the {z}", "running toward the {z}"],
    "delivering": ["making a delivery at the {z}", "dropping off a delivery at the {z}"],
}
PERSON_ACTIONS_NOZONE = {
    "standing": ["standing still", "waiting"], "loitering": ["pacing back and forth", "lingering"],
    "walking": ["walking"], "climbing": ["climbing a fence"], "crouching": ["crouching low"],
    "running": ["running"], "delivering": ["making a delivery"],
}
EMPTY = ["{Z} clear, no activity.", "No activity at the {z}.", "Empty {z}, nothing moving.", "Nothing of note at the {z}."]
# (text, class it parses to, real?) - real distractors exist but are not scripted actors;
# unreal ones are hallucinations the pipeline must not act on.
DISTRACTORS = [
    ("birds circling above the {z}", "animal", True),
    ("possibly a person partially hidden by foliage near the {z}", "person", False),
    ("a cat sitting on the wall by the {z}", "animal", True),
]


class CaptionWriter:
    def __init__(self, prop: PropertyMap, scenario: Scenario, rng: random.Random):
        self.prop = prop
        self.sc = scenario
        self.rng = rng
        n = scenario.noise
        self.miss = float(n.get("miss_rate", 0.05))
        self.drop = float(n.get("attribute_dropout", 0.15))
        self.zone_omit = float(n.get("zone_omit_rate", 0.2))
        self.distract = float(n.get("distractor_rate", 0.03))
        self.ir_rate = float(n.get("night_ir_rate", 0.75))

    def describe(self, ts: datetime, zone: str | None) -> tuple[str, list[dict[str, Any]]]:
        rng = self.rng
        if zone is None:
            return "Rooftops and tree canopy between zones, nothing of note.", []

        zname = self.prop.zone_name(zone)
        dark = ts.hour >= 18 or ts.hour < 6 or (ts.hour == 6 and ts.minute < 20)
        ir = dark and rng.random() < self.ir_rate
        omit_zone = rng.random() < self.zone_omit

        phrases: list[str] = []
        truth: list[dict[str, Any]] = []
        for actor in self.sc.actors:
            st = actor.state(ts)
            if st is None or st.zone != zone:
                continue
            truth.append({"actor": actor.id, "kind": actor.kind, "zone": zone, "action": st.action})
            if rng.random() < self.miss:
                continue
            phrases.append(self._phrase(actor, st.action, zname, ir, omit_zone, st.at == ts))

        if rng.random() < self.distract:
            text, cls, real = rng.choice(DISTRACTORS)
            phrases.append(text.format(z=zname))
            truth.append({"actor": None, "kind": "distractor", "class": cls, "real": real, "zone": zone, "action": None})

        if not phrases:
            text = rng.choice(EMPTY).format(z=zname, Z=zname[:1].upper() + zname[1:])
        else:
            body = "; ".join(phrases)
            body = body[:1].upper() + body[1:] + "."
            text = ("Low-light IR view: " + body) if ir else body
        return text, truth

    # ------------------------------------------------------------------ phrases
    def _phrase(self, actor: Actor, action: str | None, zname: str, ir: bool, omit_zone: bool, fresh: bool) -> str:
        rng = self.rng
        a = actor.attrs
        drop = rng.random() < (self.drop * (2 if ir else 1))

        if actor.kind == "vehicle":
            color = None if ir else a.get("color")
            noun = SUBTYPE_WORDS.get(a.get("subtype", ""), "vehicle")
            if drop or ir:
                subject = " ".join(p for p in [color, noun] if p)
                subject = ("an " if subject[:1] in "aeiouAEIOU" or subject.startswith("SUV") else "a ") + subject
            else:
                make_model = f"{a.get('make', '')} {a.get('model', '')}".strip()
                subject = " ".join(p for p in [color, make_model] if p)
                if rng.random() < 0.5:
                    subject += f" {noun}"
                subject = ("a " if not subject[:1].isupper() else "") + subject
                subject = subject[:1].upper() + subject[1:]
            act = action or "parked"
            verb = rng.choice((VEHICLE_ACTIONS_NOZONE if omit_zone else VEHICLE_ACTIONS).get(act, ["near the {z}"]))
            text = f"{subject} {verb.format(z=zname)}"
            if a.get("plate") and not ir and act in ("entering", "parked") and rng.random() < 0.6:
                text += f", plate {a['plate']}"
            return text

        if actor.kind == "person":
            descs = a.get("descriptors", [])
            sub = a.get("subtype")
            noun = {"courier": "courier", "guard": "security guard", "worker": "worker"}.get(sub or "", "")
            if not noun:
                noun = "figure" if ir else rng.choice(["person", "person", "man", "individual"])
            subject = f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"
            if descs and not drop:
                subject += f" in {_article(descs[0])}"
            act = action or "standing"
            verb = rng.choice((PERSON_ACTIONS_NOZONE if omit_zone else PERSON_ACTIONS).get(act, ["near the {z}"]))
            return f"{subject} {verb.format(z=zname)}"

        if actor.kind == "package":
            color = "" if ir else (a.get("color", "") + " ")
            loc = "" if omit_zone else f" by the {zname}"
            return rng.choice([f"a {color}package left{loc}", f"an unattended {color}parcel{loc}"]).replace("  ", " ")

        if actor.kind == "hazard":
            loc = "" if omit_zone else f" near the {zname}"
            if a.get("subtype") == "fire":
                return f"flames visible{loc}"
            return rng.choice([f"smoke rising from behind the {zname}", f"grey smoke billowing{loc}"])

        if actor.kind == "animal":
            color = "" if ir else (a.get("color", "") + " ")
            loc = "" if omit_zone else f" across the {zname}"
            return f"a {color}{a.get('subtype', 'animal')} wandering{loc}".replace("  ", " ")

        return f"an object near the {zname}"


def _article(phrase: str) -> str:
    if phrase.endswith(("overalls", "s")) and not phrase.endswith("dress"):
        return phrase
    return ("an " if phrase[:1] in "aeiou" else "a ") + phrase

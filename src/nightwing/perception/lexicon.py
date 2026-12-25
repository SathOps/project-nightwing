"""Vocabulary used to turn free-text frame descriptions into structured detections.

Everything is plain data so it can be extended without touching parser logic.
Keys are lowercase surface forms; values are canonical labels.
"""

from __future__ import annotations

COLORS: dict[str, str] = {
    "white": "white", "pearl white": "white", "black": "black", "silver": "silver",
    "grey": "grey", "gray": "grey", "dark grey": "grey", "dark gray": "grey",
    "red": "red", "maroon": "maroon", "blue": "blue", "dark blue": "blue", "navy": "blue",
    "navy blue": "blue", "light blue": "blue", "green": "green", "dark green": "green",
    "yellow": "yellow", "orange": "orange", "brown": "brown", "beige": "beige", "gold": "gold",
}

# surface form -> (object_class, subtype)
OBJECT_NOUNS: dict[str, tuple[str, str | None]] = {
    # vehicles
    "pickup truck": ("vehicle", "pickup_truck"), "pick-up truck": ("vehicle", "pickup_truck"),
    "pickup": ("vehicle", "pickup_truck"), "pickups": ("vehicle", "pickup_truck"),
    "box truck": ("vehicle", "box_truck"), "delivery truck": ("vehicle", "box_truck"),
    "delivery van": ("vehicle", "van"), "minivan": ("vehicle", "van"), "van": ("vehicle", "van"),
    "vans": ("vehicle", "van"), "suv": ("vehicle", "suv"), "suvs": ("vehicle", "suv"),
    "sedan": ("vehicle", "sedan"), "sedans": ("vehicle", "sedan"), "hatchback": ("vehicle", "hatchback"),
    "car": ("vehicle", "car"), "cars": ("vehicle", "car"), "truck": ("vehicle", "truck"),
    "trucks": ("vehicle", "truck"), "lorry": ("vehicle", "truck"), "jeep": ("vehicle", "suv"),
    "motorcycle": ("vehicle", "motorcycle"), "motorcycles": ("vehicle", "motorcycle"),
    "motorbike": ("vehicle", "motorcycle"), "scooter": ("vehicle", "scooter"),
    "bicycle": ("vehicle", "bicycle"), "bicycles": ("vehicle", "bicycle"), "cyclist": ("person", "cyclist"),
    "auto-rickshaw": ("vehicle", "auto_rickshaw"), "rickshaw": ("vehicle", "auto_rickshaw"),
    "bus": ("vehicle", "bus"), "tractor": ("vehicle", "tractor"),
    "vehicle": ("vehicle", None), "vehicles": ("vehicle", None),
    # people
    "person": ("person", None), "persons": ("person", None), "people": ("person", None),
    "man": ("person", None), "men": ("person", None), "woman": ("person", None), "women": ("person", None),
    "individual": ("person", None), "individuals": ("person", None), "figure": ("person", None),
    "pedestrian": ("person", None), "pedestrians": ("person", None), "someone": ("person", None),
    "intruder": ("person", None), "stranger": ("person", None), "visitor": ("person", None),
    "worker": ("person", "worker"), "workers": ("person", "worker"), "courier": ("person", "courier"),
    "delivery person": ("person", "courier"), "delivery man": ("person", "courier"),
    "delivery driver": ("person", "courier"), "guard": ("person", "guard"), "child": ("person", "child"),
    "children": ("person", "child"), "kid": ("person", "child"), "gardener": ("person", "worker"),
    # animals
    "dog": ("animal", "dog"), "dogs": ("animal", "dog"), "cat": ("animal", "cat"), "cow": ("animal", "cow"),
    "cows": ("animal", "cow"), "cattle": ("animal", "cow"), "deer": ("animal", "deer"),
    "monkey": ("animal", "monkey"), "monkeys": ("animal", "monkey"), "bird": ("animal", "bird"),
    "birds": ("animal", "bird"), "goat": ("animal", "goat"), "goats": ("animal", "goat"),
    # objects and hazards
    "package": ("package", "package"), "parcel": ("package", "package"), "box": ("package", "box"),
    "bag": ("package", "bag"), "duffel bag": ("package", "bag"), "suitcase": ("package", "bag"),
    "ladder": ("object", "ladder"),
    "fire": ("hazard", "fire"), "flames": ("hazard", "fire"), "smoke": ("hazard", "smoke"),
}

PLURALS = {
    "pickups", "vans", "suvs", "sedans", "cars", "trucks", "motorcycles", "bicycles", "vehicles",
    "persons", "people", "men", "women", "individuals", "pedestrians", "workers", "children",
    "dogs", "cows", "cattle", "monkeys", "birds", "goats",
}

MAKES: dict[str, str] = {
    "ford": "Ford", "toyota": "Toyota", "honda": "Honda", "tesla": "Tesla", "hyundai": "Hyundai",
    "maruti": "Maruti", "suzuki": "Suzuki", "maruti suzuki": "Maruti", "mahindra": "Mahindra",
    "tata": "Tata", "kia": "Kia", "bmw": "BMW", "mercedes": "Mercedes", "audi": "Audi",
    "volkswagen": "Volkswagen", "vw": "Volkswagen", "nissan": "Nissan", "chevrolet": "Chevrolet",
    "royal enfield": "Royal Enfield", "skoda": "Skoda", "renault": "Renault", "mg": "MG",
}

# model surface form -> (make, canonical model, subtype)
MODELS: dict[str, tuple[str, str, str]] = {
    "f150": ("Ford", "F150", "pickup_truck"), "f-150": ("Ford", "F150", "pickup_truck"),
    "f 150": ("Ford", "F150", "pickup_truck"), "ranger": ("Ford", "Ranger", "pickup_truck"),
    "transit": ("Ford", "Transit", "van"), "endeavour": ("Ford", "Endeavour", "suv"),
    "model 3": ("Tesla", "Model 3", "sedan"), "model y": ("Tesla", "Model Y", "suv"),
    "camry": ("Toyota", "Camry", "sedan"), "corolla": ("Toyota", "Corolla", "sedan"),
    "innova": ("Toyota", "Innova", "van"), "fortuner": ("Toyota", "Fortuner", "suv"),
    "hilux": ("Toyota", "Hilux", "pickup_truck"), "creta": ("Hyundai", "Creta", "suv"),
    "i20": ("Hyundai", "i20", "hatchback"), "verna": ("Hyundai", "Verna", "sedan"),
    "swift": ("Maruti", "Swift", "hatchback"), "dzire": ("Maruti", "Dzire", "sedan"),
    "ertiga": ("Maruti", "Ertiga", "van"), "eeco": ("Maruti", "Eeco", "van"),
    "thar": ("Mahindra", "Thar", "suv"), "scorpio": ("Mahindra", "Scorpio", "suv"),
    "bolero": ("Mahindra", "Bolero", "suv"), "nexon": ("Tata", "Nexon", "suv"),
    "ace": ("Tata", "Ace", "box_truck"), "honda city": ("Honda", "City", "sedan"),
    "civic": ("Honda", "Civic", "sedan"), "activa": ("Honda", "Activa", "scooter"),
    "classic 350": ("Royal Enfield", "Classic 350", "motorcycle"),
    "seltos": ("Kia", "Seltos", "suv"),
}

# canonical action -> surface patterns (regex fragments, matched with word boundaries)
ACTIONS: dict[str, list[str]] = {
    "entering": [r"enter(?:s|ing)?", r"driv(?:es|ing) in", r"pull(?:s|ing) in", r"arriv(?:es|ing)",
                 r"turn(?:s|ing) into", r"com(?:es|ing) in", r"rolling in"],
    "exiting": [r"exit(?:s|ing)?", r"leav(?:es|ing)", r"depart(?:s|ing)", r"driv(?:es|ing) out",
                r"pull(?:s|ing) out", r"head(?:s|ing) out", r"driv(?:es|ing) away"],
    "climbing": [r"climb(?:s|ing)?", r"scal(?:es|ing)", r"jump(?:s|ing) over", r"hop(?:s|ping) over"],
    "tampering": [r"tamper(?:s|ing)?(?: with)?", r"pry(?:ing)?", r"forc(?:es|ing)", r"try(?:ing)? the (?:door|handle|lock)",
                  r"trying (?:door|car) handles", r"cutting"],
    "loitering": [r"loiter(?:s|ing)?", r"linger(?:s|ing)?", r"pac(?:es|ing)", r"hang(?:s|ing) around",
                  r"lurk(?:s|ing)?"],
    "running": [r"run(?:s|ning)", r"sprint(?:s|ing)", r"flee(?:s|ing)"],
    "delivering": [r"deliver(?:s|ing)", r"drop(?:s|ping) off", r"plac(?:es|ing) a (?:parcel|package|box)"],
    "surveilling": [r"photograph(?:s|ing)", r"taking (?:photos|pictures)", r"film(?:s|ing)", r"peer(?:s|ing)",
                    r"look(?:s|ing) (?:into|over|through)", r"watch(?:es|ing) the house"],
    "crouching": [r"crouch(?:es|ing)", r"hid(?:es|ing)", r"kneel(?:s|ing)"],
    "carrying": [r"carr(?:ies|ying)", r"hold(?:s|ing)"],
    "parked": [r"parked", r"stationary", r"idl(?:es|ing)", r"stopped"],
    "walking": [r"walk(?:s|ing)", r"stroll(?:s|ing)", r"cross(?:es|ing)", r"wander(?:s|ing)", r"roam(?:s|ing)"],
    "standing": [r"stand(?:s|ing)", r"wait(?:s|ing)", r"sit(?:s|ting)", r"still"],
    "moving": [r"driv(?:es|ing)", r"mov(?:es|ing)", r"revers(?:es|ing)", r"pass(?:es|ing)", r"travel(?:s|ling|ing)"],
    "burning": [r"burn(?:s|ing)", r"rising", r"billowing"],
}

# Optional aliases per zone key; zone display names from the property file are added automatically.
ZONE_ALIASES: dict[str, list[str]] = {
    "main_gate": ["main gate", "front gate", "entrance gate", "entry gate", "gate", "entrance", "gatehouse"],
    "driveway": ["driveway", "drive way", "access road"],
    "garage": ["garage", "garage door", "garage entrance"],
    "front_lawn": ["front lawn", "front yard", "lawn"],
    "backyard": ["backyard", "back yard", "rear garden", "garden", "patio"],
    "warehouse": ["warehouse", "storage shed", "shed", "loading dock", "loading bay"],
    "parking": ["parking lot", "parking area", "car park", "parking"],
    "east_fence": ["east fence", "eastern fence", "east perimeter", "eastern perimeter", "east wall"],
    "west_fence": ["west fence", "western fence", "west perimeter", "western perimeter", "west wall"],
    "north_fence": ["north fence", "northern fence", "north perimeter", "northern perimeter", "back wall"],
}

GARMENTS = [
    "hoodie", "jacket", "shirt", "t-shirt", "uniform", "overalls", "coat", "raincoat", "cap",
    "helmet", "kurta", "saree", "vest", "hi-vis vest", "sweater", "tracksuit", "mask", "balaclava",
]

NUMBER_WORDS = {
    "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "a couple of": 2, "a pair of": 2, "several": 3, "a group of": 3, "a few": 3,
}

LOW_VISIBILITY = ["ir view", "infrared", "thermal", "night vision", "low light", "low-light", "grainy", "blurry", "dark frame"]
HEDGES = ["possibly", "appears to be", "what looks like", "unclear", "might be", "likely", "partially visible", "partially occluded"]
NEGATIONS = ["no ", "without ", "zero ", "nobody", "nothing", "no one"]

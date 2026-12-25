"""Caption -> detection parsing (the object-detection logic for text frames)."""

from datetime import datetime

import pytest

TS = datetime(2026, 11, 30, 12, 0)


def one(parser, text):
    dets = parser.parse(text, 1, TS)
    assert len(dets) == 1, [d.label for d in dets]
    return dets[0]


def test_truck_logged_with_make_model_and_zone(parser):
    d = one(parser, "Frame 1: Blue Ford F150 spotted at garage, 12:00.")
    assert (d.object_class, d.subtype, d.color, d.make, d.model, d.zone) == \
        ("vehicle", "pickup_truck", "blue", "Ford", "F150", "garage")
    assert d.label == "Blue Ford F150"


def test_model_implies_make_and_type(parser):
    d = one(parser, "a white Model 3 parked in the car park")
    assert (d.make, d.model, d.subtype, d.zone, d.action) == ("Tesla", "Model 3", "sedan", "parking", "parked")


def test_person_with_clothing_action_and_zone(parser):
    d = one(parser, "a person in a dark hoodie pacing back and forth at the main gate")
    assert d.object_class == "person"
    assert d.descriptors == ["dark hoodie"]
    assert d.action == "loitering"
    assert d.zone == "main_gate"


def test_multiple_objects_in_one_caption(parser):
    dets = parser.parse("A white Maruti Eeco van parked at the driveway; a courier in a brown uniform "
                        "making a delivery at the garage.", 1, TS)
    assert [(d.object_class, d.zone) for d in dets] == [("vehicle", "driveway"), ("person", "garage")]


@pytest.mark.parametrize("text", ["Main gate clear, no activity.", "No activity at the parking lot.",
                                  "Empty driveway, nothing moving.", "", "Rooftops and tree canopy between zones."])
def test_empty_frames_produce_no_detections(parser, text):
    assert parser.parse(text, 1, TS) == []


def test_negated_object_is_ignored(parser):
    assert parser.parse("no vehicles at the main gate", 1, TS) == []


def test_plate_is_extracted(parser):
    d = one(parser, "A grey Hyundai Creta idling at the gate, plate MH14 KD 7781")
    assert d.plate == "MH14 KD 7781" and d.action == "parked" and d.zone == "main_gate"


def test_carried_item_becomes_descriptor_not_object(parser):
    d = one(parser, "a man carrying a ladder walking along the east fence")
    assert "carrying ladder" in d.descriptors and d.zone == "east_fence"


def test_count_and_plurals(parser):
    assert one(parser, "two men standing by the warehouse").count == 2
    assert one(parser, "an aerial view of a parking lot with cars").count >= 2


def test_ir_and_hedges_lower_confidence_per_clause(parser):
    dets = parser.parse("Low-light IR view: a figure standing by the main gate; possibly a person "
                        "partially hidden by foliage near the main gate.", 1, TS)
    real, hedged = dets
    assert real.confidence == pytest.approx(0.7)
    assert hedged.confidence == pytest.approx(0.55)


def test_brief_style_time_location_format(parser):
    d = one(parser, "Time: 00:01, Location: Gate. Person loitering.")
    assert d.zone == "main_gate" and d.action == "loitering"


def test_security_action_salience(parser):
    assert one(parser, "a person walking then climbing over the west fence").action == "climbing"


def test_hazard(parser):
    d = one(parser, "grey smoke billowing near the warehouse")
    assert d.object_class == "hazard" and d.subtype == "smoke" and d.zone == "warehouse"

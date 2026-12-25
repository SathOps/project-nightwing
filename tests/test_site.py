"""Property geometry: zones, geofence and camera ground projection."""

import math
from datetime import datetime

import pytest

from nightwing.models import FlightMode, Telemetry
from nightwing.site import camera_ground_point, point_in_polygon


def test_point_in_polygon_including_boundary():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert point_in_polygon((10, 5), sq)
    assert not point_in_polygon((11, 5), sq)


@pytest.mark.parametrize("heading,expect", [(0, (0, 35)), (90, (35, 0)), (180, (0, -35))])
def test_ground_point_at_45_degrees_is_altitude_away(heading, expect):
    gx, gy = camera_ground_point(0, 0, 35, heading, -45)
    assert (round(gx, 6), round(gy, 6)) == pytest.approx(expect)


def test_nadir_looks_straight_down():
    gx, gy = camera_ground_point(3, 4, 50, 123, -90)
    assert math.isclose(gx, 3, abs_tol=1e-6) and math.isclose(gy, 4, abs_tol=1e-6)


def test_camera_zone_from_telemetry(prop):
    # hovering 35 m north of the main gate, looking south at -45 deg
    cx, cy = prop.zones["main_gate"].centroid
    t = Telemetry(ts=datetime(2026, 11, 30), mode=FlightMode.HOLD, x_m=cx, y_m=cy + 35, alt_m=35,
                  heading_deg=180, gimbal_pitch_deg=-45)
    assert prop.camera_zone(t) == "main_gate"
    t.mode = FlightMode.DOCKED
    assert prop.camera_zone(t) is None


def test_latlon_roundtrip(prop):
    lat, lon = prop.to_latlon(40.0, -25.0)
    x, y = prop.to_local(lat, lon)
    assert x == pytest.approx(40.0, abs=1e-3) and y == pytest.approx(-25.0, abs=1e-3)


def test_quiet_hours_wrap_midnight(prop):
    assert prop.is_quiet(datetime(2026, 11, 30, 23, 0))
    assert prop.is_quiet(datetime(2026, 12, 1, 3, 0))
    assert not prop.is_quiet(datetime(2026, 11, 30, 12, 0))


def test_geofence(prop):
    assert prop.inside_geofence(0, 0)
    assert not prop.inside_geofence(101, 3)

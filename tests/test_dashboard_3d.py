"""3D scene builder for the dashboard: valid deck.gl JSON and the two rendering pitfalls found while building it."""

import json

import pandas as pd

from nightwing.dashboard import scene3d


def _tel(rows):
    df = pd.DataFrame(rows, columns=["ts", "mission_id", "mode", "x_m", "y_m", "alt_m", "heading_deg",
                                     "gimbal_pitch_deg", "battery_pct"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def test_scene_has_no_basemap_and_no_bad_expressions(prop):
    deck = json.loads(scene3d.deck(scene3d.site_layers(prop), prop).to_json())
    assert deck["mapStyle"] == "__MAP_STYLE__"      # Streamlit's "draw no basemap" marker
    text = json.dumps(deck)
    assert "@@=pixels" not in text and "@@=meters" not in text   # string props must not become JS expressions


def test_hover_points_are_deduplicated_in_flight_paths(prop):
    rows = [(f"2026-12-01 00:00:{s:02d}", "m1", "hold", 0.0, -18.0, 35.0, 180.0, -45.0, 90.0) for s in range(30)]
    rows += [("2026-12-01 00:00:40", "m1", "transit", 8.0, -18.0, 35.0, 90.0, -40.0, 90.0)]
    layers = scene3d.flight_layers(prop, _tel(rows))
    path = json.loads(scene3d.deck(layers, prop).to_json())["layers"][0]["data"][0]["path"]
    assert len(path) == 2          # 30 identical hover points collapse to one


def test_metric_paths_draw_riskiest_last(prop):
    rows = [(f"2026-12-01 04:00:{s:02d}", "m1", "transit", float(s), 0.0, 35.0, 90.0, -40.0, b)
            for s, b in enumerate([90, 22, 90, 90])]
    segs = json.loads(scene3d.deck(scene3d.metric_path_layers(prop, _tel(rows), "battery_pct", 25, 100, True),
                                   prop).to_json())["layers"][0]["data"]
    assert segs[-1]["risk"] == max(s["risk"] for s in segs)

"""3D scenes for the dashboard (deck.gl via pydeck, rendered in the browser with WebGL).

The property is drawn as a small 3D model: zones extruded by kind (buildings tall,
fences as thin walls, lawns flat), the drone's flight path at its real altitude,
the camera's line of sight from the drone to the ground point it was looking at
(the geo-projection the pipeline uses), detections as markers in their zone and
alerts as beacons. No basemap is loaded: the site is fictional and the scene
works offline.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pandas as pd
import pydeck as pdk
from pydeck.types import String

from ..site import PropertyMap, camera_ground_point

# Dark-surface categorical steps (validated palette) for object classes; fixed status red for alerts.
CLASS_RGB = {"vehicle": [57, 135, 229], "person": [217, 89, 38], "other": [25, 158, 112]}
ALERT_RGB = {"critical": [208, 59, 59], "high": [236, 131, 90], "medium": [250, 178, 25],
             "low": [109, 167, 236], "info": [154, 152, 147]}

# zone kind -> (height m, fill rgba)
ZONE_STYLE = {
    "building": (9.0, [148, 163, 184, 215]),
    "perimeter": (2.6, [100, 116, 139, 235]),
    "entry": (3.2, [203, 213, 225, 225]),
    "access": (0.25, [71, 85, 105, 200]),
    "open": (0.12, [52, 78, 62, 200]),
}
ZONE_HEIGHT_OVERRIDE = {"garage": 5.0, "warehouse": 11.0}


def _ll(prop: PropertyMap, x: float, y: float) -> list[float]:
    lat, lon = prop.to_latlon(x, y)
    return [lon, lat]


def view_state(prop: PropertyMap, zoom: float = 19.0, pitch: float = 52, bearing: float = -24) -> pdk.ViewState:
    lat, lon = prop.to_latlon(6, -4)
    return pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=pitch, bearing=bearing, max_pitch=80)


def _label_xy(z) -> tuple[float, float]:
    """Where a zone's label goes: the front (south-west) corner for areas, so it never covers the
    markers at the centre; partway along the wall for fences, so neighbouring labels don't pile up."""
    xs = [x for x, _ in z.polygon]
    ys = [y for _, y in z.polygon]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if z.kind == "perimeter":
        if (x1 - x0) > (y1 - y0):                 # runs east-west
            return x0 + 0.62 * (x1 - x0), (y0 + y1) / 2
        return (x0 + x1) / 2, y0 + 0.28 * (y1 - y0)
    return x0 + 1.5, y0 + 1.5


def site_layers(prop: PropertyMap, label: bool = True, zone_alpha: float = 1.0) -> list[pdk.Layer]:
    """Ground, geofence, extruded zones, dock and zone labels."""
    ground = [{"poly": [_ll(prop, x, y) for x, y in prop.geofence]}]
    zones = []
    for z in prop.zones.values():
        h, rgba = ZONE_STYLE.get(z.kind, (0.2, [90, 90, 90, 200]))
        h = ZONE_HEIGHT_OVERRIDE.get(z.key, h)
        zones.append({"poly": [_ll(prop, x, y) for x, y in z.polygon], "name": z.name, "kind": z.kind, "h": h,
                      "info": f"{z.name} ({z.kind})",
                      "color": rgba[:3] + [int(rgba[3] * zone_alpha)],
                      "label_pos": _ll(prop, *_label_xy(z)) + [h + 0.5]})
    layers = [
        pdk.Layer("PolygonLayer", ground, get_polygon="poly", get_fill_color=[22, 26, 32, 255],
                  get_line_color=[208, 59, 59, 160], line_width_min_pixels=1.5, stroked=True, filled=True),
        pdk.Layer("PolygonLayer", zones, id="zones", get_polygon="poly", get_fill_color="color",
                  get_line_color=[226, 232, 240, 90], line_width_min_pixels=1, extruded=True,
                  get_elevation="h", wireframe=True, pickable=True, auto_highlight=True,
                  highlight_color=[255, 255, 255, 40]),
        pdk.Layer("ColumnLayer", [{"pos": _ll(prop, *prop.dock), "info": "drone dock"}], get_position="pos",
                  get_elevation=1.4, radius=1.6, disk_resolution=4, get_fill_color=[240, 240, 240, 255],
                  extruded=True, pickable=True),
    ]
    if label:
        # id "labels" + no depth test: deck() draws labels last, so columns and paths never hide them
        layers.append(pdk.Layer("TextLayer", zones, id="labels", parameters={"depthTest": False},
                                get_position="label_pos", get_text="name", get_size=12,
                                get_color=[235, 238, 242, 255], billboard=True,
                                get_text_anchor=String("start"), get_alignment_baseline=String("bottom"),
                                background=True, get_background_color=[14, 17, 22, 200],
                                background_padding=[4, 2, 4, 2],
                                font_family=String("Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"),
                                font_weight=600))
    return layers


def flight_layers(prop: PropertyMap, tel: pd.DataFrame, playhead: pd.Timestamp | None = None,
                  ray_every: int = 6) -> list[pdk.Layer]:
    """3D flight path(s), camera sight-lines and the drone at the playhead."""
    if tel.empty:
        return []
    layers: list[pdk.Layer] = []
    paths = []
    for mission, g in tel.groupby("mission_id", sort=False):
        g = g.sort_values("ts")
        # Hovering repeats the same point for many seconds; zero-length path segments make deck.gl's
        # joint geometry degenerate (huge spikes), so keep only points that moved at least 0.3 m.
        pts: list[list[float]] = []
        last = None
        for r in g.itertuples():
            if last is None or math.hypot(r.x_m - last[0], r.y_m - last[1]) >= 0.3 or abs(r.alt_m - last[2]) >= 0.3:
                pts.append(_ll(prop, r.x_m, r.y_m) + [float(r.alt_m)])
                last = (r.x_m, r.y_m, r.alt_m)
        if len(pts) > 1:
            paths.append({"path": pts, "info": f"sortie {mission}: {str(g['ts'].iloc[0])[11:16]}-"
                                               f"{str(g['ts'].iloc[-1])[11:16]}, up to {g['alt_m'].max():.0f} m"})
    layers.append(pdk.Layer("PathLayer", paths, get_path="path", get_color=[255, 255, 255, 210], width_units=String("meters"),
                            get_width=0.6, width_min_pixels=2, joint_rounded=True, cap_rounded=True, pickable=True))

    holds = tel[tel["mode"] == "hold"].iloc[::ray_every]
    rays = []
    for r in holds.itertuples():
        gx, gy = camera_ground_point(r.x_m, r.y_m, r.alt_m, r.heading_deg, r.gimbal_pitch_deg)
        rays.append({"src": _ll(prop, r.x_m, r.y_m) + [float(r.alt_m)], "dst": _ll(prop, gx, gy) + [0.4]})
    if rays:
        layers.append(pdk.Layer("LineLayer", rays, get_source_position="src", get_target_position="dst",
                                get_color=[125, 211, 252, 70], get_width=1.2))
        layers.append(pdk.Layer("ScatterplotLayer", [{"p": r["dst"]} for r in rays], get_position="p",
                                get_radius=0.7, get_fill_color=[125, 211, 252, 160]))

    if playhead is not None:
        now = tel[tel["ts"] <= playhead].tail(1)
        if not now.empty:
            r = now.iloc[0]
            pos = _ll(prop, r.x_m, r.y_m) + [float(r.alt_m)]
            gx, gy = camera_ground_point(r.x_m, r.y_m, r.alt_m, r.heading_deg, r.gimbal_pitch_deg)
            layers += [
                pdk.Layer("LineLayer", [{"s": pos, "t": _ll(prop, gx, gy) + [0.4]}], get_source_position="s",
                          get_target_position="t", get_color=[125, 211, 252, 255], get_width=3),
                pdk.Layer("ScatterplotLayer", [{"p": pos, "info": f"drone {str(r.ts)[11:19]} · {r.alt_m:.0f} m · "
                                                           f"battery {r.battery_pct:.0f}%"}],
                          get_position="p", get_radius=1.8, radius_min_pixels=6, get_fill_color=[255, 255, 255, 255],
                          get_line_color=[57, 135, 229, 255], line_width_min_pixels=3, stroked=True, pickable=True),
            ]
    return layers


def detection_layers(prop: PropertyMap, dets: pd.DataFrame, alerts: list[dict[str, Any]]) -> list[pdk.Layer]:
    """Detections as small coloured columns inside their zone, alerts as tall beacons."""
    layers: list[pdk.Layer] = []
    cent = {z.key: z.centroid for z in prop.zones.values()}
    if not dets.empty:
        rng = random.Random(7)
        rows = []
        for r in dets.itertuples():
            if r.zone not in cent:
                continue
            cls = r.object_class if r.object_class in CLASS_RGB else "other"
            x, y = cent[r.zone]
            rows.append({"pos": _ll(prop, x + rng.uniform(-6, 6), y + rng.uniform(-5, 5)), "color": CLASS_RGB[cls],
                         "h": 1.8 if cls == "person" else 1.5, "info": f"{str(r.ts)[11:19]} · {r.label} · "
                                                                       f"{r.action or '-'} · frame #{r.frame_id}"})
        layers.append(pdk.Layer("ColumnLayer", rows, get_position="pos", get_elevation="h", radius=0.9,
                                disk_resolution=10, get_fill_color="color", extruded=True, pickable=True,
                                auto_highlight=True))
    beacons = []
    for a in alerts:
        if a.get("zone") in cent:
            x, y = cent[a["zone"]]
            beacons.append({"pos": _ll(prop, x, y), "color": ALERT_RGB.get(a["severity"], [208, 59, 59]) + [120],
                            "info": f"{a['ts'][11:16]} [{a['severity']}] {a['message']}"})
    if beacons:
        layers.append(pdk.Layer("ColumnLayer", beacons, get_position="pos", get_elevation=30, radius=3.0,
                                disk_resolution=24, get_fill_color="color", extruded=True, pickable=True))
    return layers


def activity_layers(prop: PropertyMap, by_zone: dict[str, int], alerts_by_zone: dict[str, str]) -> list[pdk.Layer]:
    """Day overview: one column per zone, height = distinct entities seen there, colour = worst alert."""
    peak = max(by_zone.values(), default=1) or 1
    rows = []
    for key, z in prop.zones.items():
        n = by_zone.get(key, 0)
        sev = alerts_by_zone.get(key)
        rows.append({"pos": _ll(prop, *z.centroid), "h": 3 + 26 * n / peak,
                     "color": (ALERT_RGB[sev] if sev else [57, 135, 229]) + [230],
                     "info": f"{z.name}: {n} distinct entities" + (f" · worst alert: {sev}" if sev else "")})
    return [pdk.Layer("ColumnLayer", rows, get_position="pos", get_elevation="h", radius=4.2, disk_resolution=6,
                      get_fill_color="color", extruded=True, pickable=True, auto_highlight=True)]


def metric_path_layers(prop: PropertyMap, tel: pd.DataFrame, field: str, lo: float, hi: float,
                       bad_low: bool) -> list[pdk.Layer]:
    """Every flight of the day as 3D segments coloured by a telemetry metric (blue good -> red bad)."""
    if tel.empty:
        return []
    segs = []
    for _, g in tel.groupby("mission_id", sort=False):
        g = g.sort_values("ts")
        prev = None
        for r in g.itertuples():
            cur = _ll(prop, r.x_m, r.y_m) + [float(r.alt_m)]
            if prev is not None and cur == prev:
                continue
            if prev is not None:
                v = float(getattr(r, field))
                t = (v - lo) / (hi - lo) if hi > lo else 0.0
                t = min(1.0, max(0.0, 1 - t if bad_low else t))
                lift = 0.6 * t   # risky segments sit fractionally above routine ones on the same route
                segs.append({"s": prev[:2] + [prev[2] + lift], "t": cur[:2] + [cur[2] + lift], "risk": t,
                             "color": _ramp(t), "w": 2 + 4 * t, "info": f"{str(r.ts)[11:19]} · {field} {v:.2f}"})
            prev = cur
    segs.sort(key=lambda d: d["risk"])          # draw the riskiest last so they are never hidden
    return [pdk.Layer("LineLayer", segs, get_source_position="s", get_target_position="t", get_color="color",
                      get_width="w", pickable=True)]


def _ramp(t: float) -> list[int]:
    """Diverging blue -> grey -> red for 'how close to the limit' (0 = safe, 1 = at/over limit)."""
    blue, grey, red = (57, 135, 229), (160, 160, 160), (208, 59, 59)
    a, b, u = (blue, grey, t / 0.5) if t < 0.5 else (grey, red, (t - 0.5) / 0.5)
    return [int(a[i] + (b[i] - a[i]) * u) for i in range(3)] + [235]


def deck(layers: list[pdk.Layer], prop: PropertyMap, tooltip: bool = True, **view) -> pdk.Deck:
    tip = {"html": "{info}", "style": {"backgroundColor": "#11151c", "color": "#e5e7eb",
                                                     "fontSize": "12px", "border": "1px solid #2a3240"}}
    # map_provider=None with pydeck's default style marker tells Streamlit to draw no basemap. Passing
    # map_style=None instead would make it fall back to a city basemap under the fictional property.
    layers = [lyr for lyr in layers if lyr.id != "labels"] + [lyr for lyr in layers if lyr.id == "labels"]
    return pdk.Deck(layers=layers, initial_view_state=view_state(prop, **view), map_provider=None,
                    tooltip=tip if tooltip else False, parameters={"depthTest": True})


def downsample(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    step = max(1, math.ceil(len(df) / max_rows))
    return df.iloc[::step]

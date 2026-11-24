"""Keep the two photographed farm subjects clear of the T02b utility poles."""
from copy import deepcopy
import math
import struct

import numpy as np
from shapely.geometry import Point

from . import kn5, kn5_patch
from .kominoge_stage import REFERENCE
from .kominoge_t02b_stage import SURVEY, roadside
from .kominoge_t04_intersections import intersects, nearby_objects
from .kominoge_t04_placement import AROUND, origin, read


def project_x(points, view):
    frame = view["t01_frame"]
    point = np.r_[origin(), read(AROUND)["origin"]["ground_altitude_reference_m"]] + frame["position_enu_m"]
    delta = points - point
    half = math.tan(math.radians(view["vertical_fov_deg"]/2)) * view["width"]/view["height"]
    return .5 + .5 * (delta @ frame["right"]) / (delta @ frame["forward"]) / half


def adjust(stage, surface, obstructions):
    report0 = read(stage / "verification_t02b.json")["supports"]
    spec = read(SURVEY)["supports"]
    supports = deepcopy(spec)
    bases = {n: row["xyz_m"][2] for n, row in report0.items()}
    sheets = {v["id"]: v for v in read(REFERENCE / "around/work/t03_shots.json")}
    corners = np.array([[-.182, 0., 0.], [.182, 0., 0.], [0., -.182, 0.], [0., .182, 0.]])
    directions = np.radians(np.arange(0., 360., 5.))
    directions = np.c_[np.cos(directions), np.sin(directions)]
    moves = {}
    for name, view, cutoff in (
        ("utility_east_north", sheets["farm_ne"],
         float(project_x(obstructions["farm_tunnel"][1].reshape(-1, 3), sheets["farm_ne"]).min()) - .012),
        ("utility_east_south", sheets["farm_beds"], -.005),
    ):
        start = np.array(report0[name]["xyz_m"])
        for distance in np.arange(0., 3.01, .025):
            xy = start[:2] + directions * distance
            heights = surface.z(xy)
            points = np.c_[xy, heights]
            ends = points[:, None, :] + corners
            visible = project_x(ends, view).max(1)
            eligible = np.flatnonzero(np.isfinite(heights) & (visible <= cutoff))
            choices = [i for i in eligible if Point(xy[i]).buffer(.18).distance(surface.road) >= .30]
            if not choices:
                continue
            # Within one radius, retain the photographed northern placement
            # and maximize the pole's clearance from the roadway.
            i = max(choices, key=lambda j: Point(xy[j]).distance(surface.road))
            supports[name]["xy"] = xy[i].tolist()
            bases[name] = heights[i]
            moves[name] = {"before": start.tolist(), "after": points[i].tolist(),
                           "delta_m": (points[i] - start).tolist(),
                           "road_clearance_m": Point(xy[i]).buffer(.18).distance(surface.road),
                           "photo_view": view["id"], "right_edge_fraction_before": float(project_x(start + corners, view).max()),
                           "right_edge_fraction_after": float(visible[i]), "subject_left_limit": cutoff}
            break
        else:
            raise ValueError(f"{name}: 写真で見える位置に電柱を合わせられません")
    return spec, supports, bases, moves


def audit(stage, state, obstructions):
    original, supports, bases, moves = state
    original_report = read(stage / "verification_t02b.json")["supports"]
    old_bases = {n: row["xyz_m"][2] for n, row in original_report.items()}
    utility = list(roadside.utility(original, old_bases))
    report = {}
    for name, row in original_report.items():
        if name.startswith("utility_"):
            parts = [item for item in utility if name in item[0]]
        else:
            parts = roadside.place_signs(supports, bases, only=name)
        delta = np.array(moves[name]["delta_m"]) if name in moves else np.zeros(3)
        tris = np.concatenate([v[kn5._triangles(f)] for _, v, f, *_ in parts]) + delta
        nearby = nearby_objects(tris, obstructions)
        overlaps = [other for distance, other, mesh in nearby if distance < .002 and intersects(tris, mesh)]
        if overlaps:
            raise ValueError(f"{name}: 周囲の物と干渉しました: {overlaps}")
        report[name] = {"position": moves[name]["after"] if name in moves else row["xyz_m"],
                        "nearest": nearby[0][:2], "overlaps": overlaps}
    return report


def edits(flat, state):
    _, supports, bases, moves = state
    result = {}
    for name, row in moves.items():
        change = np.array(row["delta_m"]) @ kn5.C.T
        for key in (f"t02b_{name}", f"1WALL_t02b_{name}_contact"):
            node = flat.nodes[key]
            v, f = node.mesh(flat.data)
            translated = v.copy()
            translated[:, :3] += change
            raw = kn5_patch.indices_payload(flat, node, f, translated)
            xyz = np.array(node.sphere[:3]) + change
            result[key] = raw[:-17] + struct.pack("<4f", *xyz, node.sphere[3]) + raw[-1:]
    for name, v, f, uv, _, drawable in roadside.utility(supports, bases):
        if not name.startswith("t02b_wires_"):
            continue
        v = v @ kn5.C.T
        uv = uv * [1, -1] + [0, 1]
        triangles = kn5._triangles(f)
        n = kn5._normals(v, triangles)
        t = kn5._tangents(v, uv, n, triangles)
        for reverse in (False, True):
            key = name + ("_back" if reverse else "")
            node = flat.nodes[key]
            out = kn5._Out()
            kn5._write_mesh(out, key, v, -n if reverse else n, uv, t,
                            triangles[:, ::-1] if reverse else triangles, node.material, drawable)
            result[key] = out.b.getvalue()
    return result

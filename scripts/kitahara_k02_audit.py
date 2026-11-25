"""試験版から走行面、橋の舗装、スタート・ピット・計測線を読み戻して検査する。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.kitahara_k02_build import TRIAL
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, WORK, Layout, Surfaces
from yabitsu.kominoge_stage import checksums, write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m05_driving import positions
from yabitsu.s1_roadside import read_json


def local_dummies(track, layout):
    result = {}
    for ini in sorted(track.glob("models_*.ini")):
        name = ini.stem.removeprefix("models_")
        path = f"{name}_objects.kn5"
        assert (track / path).read_bytes() == (FORMAL / path).read_bytes()
        with kn5_patch.open_flat(track / path) as flat:
            placed = positions(flat)
        keys = [k for k, point in placed.items() if point[2] < -9700.]
        xy = np.array([[placed[k][0], -placed[k][2]] for k in keys]).reshape(-1, 2)
        stations, offsets = layout.coordinates(xy)
        result[name] = {"start": sum(k.startswith("AC_START_") for k in placed),
                        "pit": sum(k.startswith("AC_PIT_") for k in placed),
                        "timing": sum(k.startswith(("AC_TIME", "AC_OPEN")) for k in placed),
                        "kitahara": {k: {"station_m": round(float(s), 4), "offset_m": round(float(o), 4),
                                         "absolute_xyz": [float(x), -float(neg_y), float(z)]}
                                     for k, s, o, (x, z, neg_y) in zip(keys, stations, offsets,
                                                                         (placed[k] for k in keys), strict=True)}}
    assert len(result) == 12
    return result


def overlay(trial):
    surfaces = {}
    with kn5_patch.open_flat(trial / MODEL) as flat:
        for name, node in flat.nodes.items():
            kind = next((k for prefix, k in (("LINES_k02_green_", "green"),
                                                ("k02_bridge_wearing_", "bridge_wearing"))
                         if name.startswith(prefix)), None)
            if kind is None or name.endswith("_back"):
                continue
            v, f = node.mesh(flat.data)
            surfaces.setdefault(kind, []).append(kn5_patch.world_vertices(v)[f])
    return {kind: np.concatenate(tris) for kind, tris in surfaces.items()}


def compare_surfaces(trial, layout):
    source, tested = [Surfaces(track, layout) for track in (FORMAL, trial)]
    meshes = overlay(trial)
    st, lat = np.meshgrid(np.arange(29503., 29903., .25), np.arange(-3.4, 3.41, .15))
    xy = layout.at(st.ravel(), lat.ravel())
    old_z, new_z = source.road(xy), tested.road(xy)
    assert np.array_equal(old_z, new_z, equal_nan=True)
    old_land, new_land = source.land(xy), tested.land(xy)
    prior = np.isfinite(old_z) & (old_land > old_z + .012)
    after = np.isfinite(new_z) & (new_land > new_z + .012)
    added = after & ~prior

    deck = Height(meshes["bridge_wearing"])
    bridge_check = []
    for row in layout.spec["bridge_decks"]:
        a, b = row.get("main_span", row["span"])
        grid, across = np.meshgrid(np.arange(a + .1, b - .1, .1), np.arange(-3.40, 3.41, .075))
        points = layout.at(grid.ravel(), across.ravel())
        z = deck(points) - tested.road(points)
        z = z[np.isfinite(z)]
        assert len(z) and z.min() >= .0032 and z.max() <= .0039
        bridge_check.append({"name": row["name"], "points": len(z), "min_offset_m": float(z.min()),
                             "max_offset_m": float(z.max())})

    green_s, green_offset = layout.coordinates(meshes["green"].reshape(-1, 3)[:, :2])
    assert float(green_offset.min()) > -2.925 and float(green_offset.max()) < 0.
    return {"road_comparison_points": int(np.isfinite(old_z).sum()),
            "road_overlap_before": int(prior.sum()), "road_overlap_after": int(after.sum()),
            "new_overlap_after": int(added.sum()),
            "new_overlap_station_ranges": [(float(st.ravel()[added].min()), float(st.ravel()[added].max()))] if added.any() else [],
            "bridge": bridge_check, "green_offset_m": [float(green_offset.min()), float(green_offset.max())],
            "green_span_m": [float(green_s.min()), float(green_s.max())]}


def contacts_and_limits(trial, layout, build):
    sample = Surfaces(trial, layout)
    bank_top, before_limit = [], []
    with kn5_patch.open_flat(trial / MODEL) as flat:
        for name, node in flat.nodes.items():
            vertices, faces = node.mesh(flat.data)
            points = kn5_patch.world_vertices(vertices)
            if name.startswith(("1ROAD_k02_right_walk_0", "1ROAD_k02_left_drain",
                                "1ROAD_k02_bridge_left_edge", "1GRASS_k02_left_verge",
                                "1GRASS_k02_wall_bank")):
                bank_top.append(points[faces])
            if not name.startswith("k02_plants_"):
                used = points[np.unique(faces), :2]
                # A one-millimetre allowance accounts for the float32 KN5 position records.
                p, n = layout.road.frame(np.array([29503.]))
                forward = np.array([n[0, 1], -n[0, 0]])
                excess = float(((used - p[0]) @ forward).min())
                if excess < -.001:
                    before_limit.append({"node": name, "before_entry_m": -excess})
    height = Height(np.concatenate(bank_top))
    contacts = np.concatenate([p["xyz"] for p in build["plants"]["contacts"]])
    floor = height(contacts[:, :2])
    fallback = ~np.isfinite(floor)
    floor[fallback] = sample.ground_z(*contacts[fallback, :2].T)
    delta = contacts[:, 2] - floor
    failed = ~np.isfinite(delta) | (delta < -.10) | (delta > .05)
    return {"vegetation": {"tested": len(delta), "minimum_m": float(np.nanmin(delta)),
                           "maximum_m": float(np.nanmax(delta)), "failed": int(failed.sum())},
            "non_vegetation_vertices_before_entry": before_limit}


def untouched_approach(trial, layout, transfer):
    """Compare complete original triangle records below the two entry limits."""
    verified = {}
    for change in transfer["files"]:
        name = change["path"]
        if change["before"] is None or not name.endswith(".kn5"):
            continue
        matches = 0
        using_plants = name == "yabitsu_trees_light.kn5"
        with kn5_patch.open_flat(FORMAL / name) as a, kn5_patch.open_flat(trial / name) as b:
            for key, original in a.nodes.items():
                update = b.nodes.get(key)
                if original.sphere == () or (update is not None and a.raw(original) == b.raw(update)):
                    continue
                transition = using_plants or key.startswith("TREES_s1_")
                cutoff = 29443. if transition else 29503.
                p, n = layout.road.frame(np.array([cutoff]))
                forward = np.array([n[0, 1], -n[0, 0]])

                def records(file, node):
                    if node is None:
                        return Counter()
                    v, f = node.mesh(file.data)
                    xyz = kn5_patch.world_vertices(v)
                    side = ((xyz[:, :2] - p[0]) @ forward) < -.001
                    outside = f[side[f].all(1)]
                    return Counter(row.tobytes() for row in v[outside])

                before = records(a, original)
                after = records(b, update)
                if before != after:
                    raise ValueError(f"{name}/{key}: {cutoff:g} mより手前の三角形が相違")
                matches += sum(before.values())
        verified[name] = matches
    return verified


def main(trial):
    layout = Layout()
    contents = read_json(trial.parent / "k02_build_audit.json")
    transfer = read_json(trial.parent / "transfer_k02.json")
    result = {"12_layouts": local_dummies(trial, layout),
              "course": compare_surfaces(trial, layout),
              "contacts_and_scope": contacts_and_limits(trial, layout, contents),
              "approach_triangles_byte_equal": untouched_approach(trial, layout, transfer),
              "formal_bytes_equal": checksums(FORMAL) == read_json(WORK / "k02_source_checksums.json")}
    write_json(WORK / "k02_geometry_audit.json", result)
    print(result["course"])
    print(result["contacts_and_scope"])
    print(result["approach_triangles_byte_equal"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=TRIAL / "yabitsu")
    main(parser.parse_args().track)

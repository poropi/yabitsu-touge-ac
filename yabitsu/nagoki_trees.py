"""Edit only trees whose original roots can be resolved inside the I01 area."""
from collections import Counter
import re

import numpy as np
import shapely
from shapely.geometry import Point

from . import csptree, forest_light, kn5_patch, nagoki_start
from .treemodels import BROADLEAVES

TREE = re.compile(rb"tree: ([^;]+)\.zip;")


def zones(shapes, spec):
    covered = shapely.union_all([shapes[c] for c in ("walks", "lots", "built")])
    scope = covered.union(shapes["road"]).buffer(spec["tree_buffer_m"])
    point = nagoki_start.to_xy([spec["foreground_sugi_lat_lon"]])[0]
    foreground = Point(point).buffer(spec["foreground_sugi_radius_m"]).intersection(scope)
    return scope, covered, foreground


def removal(xy, species, geometries):
    scope, covered, foreground = geometries
    p = Point(xy)
    return scope.covers(p) and (covered.covers(p) or
                                species in {"sugi", "conifer_mix"} and foreground.covers(p))


def list_changes(base, ground, spec, geometries, *, height_delta=None):
    tree_dir = base / "extension/trees"
    replacement, removed = {}, []
    for path in sorted(tree_dir.glob("forest_*.txt")):
        rows = path.read_bytes().splitlines(keepends=True)
        keep = []
        for row in rows:
            m = TREE.match(row)
            if m:
                parsed = forest_light.TREE.fullmatch(row[m.end():])
                if not parsed:
                    raise ValueError(f"木の行を解釈できません: {path}")
                x, y, z = map(float, parsed[1].split(b","))
                species = m[1].decode().split("_", 1)[0]
                if removal((x, -z), species, geometries):
                    removed.append({"file": path.name, "species": species, "xy": [x, -z]})
                    continue
                if height_delta is not None:
                    delta = float(height_delta(x, -z))
                    if abs(delta) > .0005:
                        a, b = parsed.span(1)
                        position = parsed[1].split(b",")
                        position[1] = f"{y + delta:.3f}".encode()
                        row = row[:m.end() + a] + b",".join(position) + row[m.end() + b:]
            keep.append(row)
        if keep != rows:
            replacement[path.name] = b"".join(keep)
    planted = []
    rows = nagoki_start.read(nagoki_start.asset_source("se") / "ground.json")["trees"]
    for i, row in enumerate(rows):
        xy = nagoki_start.to_xy([row["lat_lon"]])[0]
        z = ground.base(xy[None])[0]
        model = ("broadleaf_b", "broadleaf_d")[i % 2]
        if not (tree_dir / f"{model}.zip").is_file():
            raise FileNotFoundError(tree_dir / f"{model}.zip")
        height = BROADLEAVES[model][1]
        tx, ty = np.floor(xy / 1000).astype(int)
        tile = f"forest_{tx}_{ty}.txt"
        if tile not in replacement:
            replacement[tile] = (tree_dir / tile).read_bytes()
        line = csptree.tree_line(f"{model}.zip", xy[0], z, -xy[1], 17 + i * 59, row["height_m"] / height)
        newline = b"\r\n" if b"\r\n" in replacement[tile] else b"\n"
        if not replacement[tile].endswith(newline):
            raise ValueError(f"{tile}: missing terminal newline")
        replacement[tile] += line.encode() + newline
        planted.append({"id": row["id"], "model": model, "xy": xy.tolist(), "z": z, "height": row["height_m"]})
    return replacement, {"removed": removed, "planted": planted, "removed_by_species": dict(Counter(
        r["species"] for r in removed))}


def recover_instances(v, f, models):
    """Use the original atlas UV and index ordering to delimit each batched tree."""
    nv = nf = 0
    while nf < len(f):
        matched = []
        for name, model in models.items():
            n, k = len(model.verts), len(model.faces)
            if (nf + k <= len(f) and nv + n <= len(v)
                    and np.array_equal(f[nf:nf+k], model.faces + nv)
                    and np.allclose(v[nv:nv+n, 6:8], model.uvs, atol=1e-6, rtol=0)):
                world = kn5_patch.world_vertices(v[nv:nv+n])
                # The matching topology can be shared by two variants. Resolve by geometry.
                design = np.column_stack([model.verts, np.ones(n)])
                fit = np.linalg.lstsq(design, world, rcond=None)[0]
                error = np.abs(design @ fit - world).max()
                if error <= .002:
                    matched.append((error, name, fit[-1], n, k))
        if not matched:
            raise ValueError(f"木のモデル復元: vertex {nv}, face {nf}")
        _, name, position, n, k = min(matched, key=lambda m: m[0])
        yield name, position, slice(nf, nf+k)
        nv, nf = nv+n, nf+k
    if nv != len(v):
        raise ValueError("木の頂点列に余りがあります")


def kn5_changes(flat, geometries):
    from .nagoki_legacy import nearby

    catalog, _ = forest_light.load_assets(forest_light.CATALOG)
    edits, removed = {}, []
    for name, node in flat.nodes.items():
        if not nearby(node, geometries[0].bounds):
            continue
        v, f = node.mesh(flat.data)
        kind = name.split("_")[1]
        models = {n: m for n, m in catalog.items() if n.startswith(kind + "_")}
        keep = np.ones(len(f), dtype=bool)
        for model, pos, indices in recover_instances(v, f, models):
            species = re.sub(r"_[ab]$", "", model.partition("_")[2])
            if removal(pos[:2], species, geometries):
                # A far card represents a grid cell, not one tree. Keep boundary cells.
                if kind == "far":
                    xy = kn5_patch.world_vertices(v[np.unique(f[indices])])[:, :2]
                    if not geometries[0].covers(shapely.convex_hull(shapely.multipoints(xy))):
                        continue
                keep[indices] = False
                removed.append({"node": name, "kind": kind, "model": model, "xy": pos[:2].tolist()})
        if not keep.all():
            edits[name] = kn5_patch.indices_payload(flat, node, f[keep])
    return edits, removed

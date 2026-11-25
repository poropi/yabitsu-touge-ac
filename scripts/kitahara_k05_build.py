"""K04を入力に宮ヶ瀬北原K05の独立した試験版を組み立てる。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from shapely.geometry import Point

from scripts.kitahara_k02_audit import local_dummies
from scripts.kitahara_k02_build import PROTECTED, face_counts, protect_driving
from scripts.kitahara_k04_audit import traffic_boxes
from scripts.kitahara_k04_build import digest_sources
from yabitsu import kn5, kn5_patch
from yabitsu.kitahara_k02_infra import _mesh_payload
from yabitsu.kitahara_k02_scene import FORMAL, MODEL, WORK
from yabitsu.kitahara_k04_layout import NEW_MODEL, TARGET as K04, Place
from yabitsu.kitahara_k05_finish import (
    add_plants, invisible_faces, lighten_textures, new_wall_materials, pavement, replace_front_row, write_model,
)
from yabitsu.kitahara_k05_placement import Placement
from yabitsu.kominoge_stage import checksums, clone_tree, write_json
from yabitsu.s1_roadside import model_files, read_json

TARGET = WORK / "build_k05.final"
SOURCE = K04 / "yabitsu"
OLD_MESHES = {
    "r70_lm131_00_arm": ("sign_lamp_curve", "k16_f"),
    "r70_lm222_00_arm": ("sign_lamp_bridge", "k11_R"),
    "r70_lm132_00_water_barrier": ("drum_south", "k21_f"),
}
# Distance along the course and distance outward onto the photographed verge.
MOVES = {
    "rail_junction_left": (1, 3.4, .77, "k26_f"),
    "sign_utility_w": (1, 3.7, 1.02, "k26_f"),
    "sign_uturn_w": (1, 3.7, 1.02, "k26_f"),
    "rail_after_second_right": (-1, 0., .53, "k16_f"),
    "sign_guide": (1, 0., .25, "k23_f"),
    "electric_l_3": (1, 0., .065, "k11_L"),
    "electric_l_4": (1, -.55, .15, "k15_f"),
    "rail_after_first_left": (1, .0, .26, "k05_f"),
}
BRANCH_MOVES = {
    "sign_signal_e": (1.68, "k27_R"),
    "sign_signal_w": (1.22, "k27_L"),
}


def points(flat, names):
    pieces = []
    for name in names:
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        pieces.append(kn5_patch.world_vertices(v)[np.unique(f)])
    return np.concatenate(pieces)


def anchor(xyz):
    return xyz[xyz[:, 2] < xyz[:, 2].min() + .015].mean(0)


def positions(flat, objects, placement):
    edits, report, contacts = {}, {}, {}
    pole_deltas = {}
    for ident, settings in {**MOVES, **BRANCH_MOVES}.items():
        names = objects[ident]
        xyz = points(flat, names)
        before = anchor(xyz)
        if ident in BRANCH_MOVES:
            distance, photo = settings
            at = np.array(placement.branch.interpolate(placement.branch.project(Point(before[:2]))).coords[0])
            outward = before[:2] - at
            delta = outward * distance / np.linalg.norm(outward)
        else:
            side, along, outward, photo = settings
            delta = placement.translation(flat, names, side, (along, outward))
        coupled = objects["sign_width_w"] if ident == "sign_utility_w" else ()
        patch, contact = placement.move(flat, [*names, *coupled], delta)
        edits.update(patch)
        z = placement.floor(*(before[:2]+delta))[0] - .025
        report[ident] = {"修正前": placement.at(before[:2]) | {"標高m": float(before[2])},
                         "修正後": placement.at(before[:2]+delta) | {"標高m": float(z)}, "現地写真": photo}
        contacts[ident] = contact
        if ident.startswith("electric") or ident == "sign_utility_w":
            pole_deltas[ident] = before, np.r_[delta, z-before[2]]
        if coupled:
            point = anchor(points(flat, coupled))
            report["sign_width_w"] = {"修正前": placement.at(point[:2]),
                                      "修正後": placement.at(point[:2]+delta), "現地写真": photo}
    # Taper each photographed wire's displacement at its adjoining span.
    names = [*objects["sign_wires"], *(n for n in flat.nodes if n.startswith("k04_electric_cable_"))]
    for n in names:
        node = flat.nodes[n]
        v, f = node.mesh(flat.data)
        xyz = kn5_patch.world_vertices(v)
        disp = np.zeros(xyz.shape)
        for key, (pole, delta) in pole_deltas.items():
            if (key == "sign_utility_w") != (n in objects["sign_wires"]):
                continue
            distance = np.linalg.norm(xyz[:, :2] - pole[:2], axis=1)
            power = np.clip((12. - distance) / 11., 0., 1.)
            disp += power[:, None] * delta
        if np.any(disp):
            v = v.copy()
            v[:, :3] += disp @ kn5.C.T
            edits[n] = _mesh_payload(flat, node, f, v)
    return edits, report, contacts


def mount_fence(flat, placement, names):
    """支柱に当たる横桟と枠を、歩道の縁の曲線に沿って取り付ける。"""
    layout = placement.layout
    post = flat.nodes[names[0]]
    v, f = post.mesh(flat.data)
    # The ten original posts are the first 320 triangles. The rail is the
    # last eight and has its own vertices.
    assert len(f) == 328 and not np.intersect1d(f[:320],f[320:]).size
    foot_stations = []
    feet = []
    xyz = kn5_patch.world_vertices(v)
    for i in range(10):
        part = xyz[np.unique(f[i*32:(i+1)*32])]
        base = part[part[:,2] < part[:,2].min()+.01]
        feet.extend(base)
        foot_stations.append(layout.coordinates(base[:,:2].mean(0))[0][0])
    feet = np.asarray(feet)
    endpoints = np.asarray([foot_stations[0]-.065, foot_stations[-1]+.065])

    def align(node, v, triangles, selected):
        xyz = kn5_patch.world_vertices(v)
        idx = np.unique(selected)
        xy = xyz[idx,:2]
        mid = xy.mean(0)
        direction = np.linalg.svd(xy-mid,full_matrices=False)[2][0]
        first,last = layout.coordinates(xy[[np.argmin(xy@direction),np.argmax(xy@direction)]])[0]
        direction *= 1. if last > first else -1.
        along = (xy - mid) @ direction
        sideways = np.array([-direction[1],direction[0]])
        lateral = (xy-mid) @ sideways
        station = np.interp(along,[along.min(),along.max()],endpoints)
        new_xy = layout.at(station,-4.61+lateral)
        # The lower rail is carried by the ten posts, including the two
        # reaching over the tapered footway at the start of the scope.
        z = xyz[idx, 2] + placement.surface.edge_z(station,-1) - placement.surface.edge_z(np.array([29509.]),-1)[0]
        adjusted = v.copy()
        adjusted[idx,:3] = np.c_[new_xy,z] @ kn5.C.T
        _, normals = layout.road.frame(station)
        tangent = np.stack((normals[:,1],-normals[:,0]),axis=1)
        turn = np.arctan2(tangent[:,1],tangent[:,0])-np.arctan2(direction[1],direction[0])
        for first in (3,8):
            vec = kn5_patch.world_vertices(v[idx,first:first+3])
            a,b = vec[:,0].copy(),vec[:,1].copy()
            vec[:,0] = a*np.cos(turn)-b*np.sin(turn)
            vec[:,1] = a*np.sin(turn)+b*np.cos(turn)
            adjusted[idx,first:first+3] = vec @ kn5.C.T
        return _mesh_payload(flat,node,triangles,adjusted), new_xy

    rail, xy = align(post,v,f,f[-8:])
    frame = flat.nodes[names[4]]
    v,f = frame.mesh(flat.data)
    ribs, _ = align(frame,v,f,f)
    from yabitsu.kitahara_k02_infra import contact_result
    contact = contact_result(placement.floor(*feet[:,:2].T)[:,None],feet[:,2],feet[:,:2])
    prior = kn5_patch.world_vertices(v)[np.unique(f)]
    before = prior[np.argmax(layout.coordinates(prior[:,:2])[0]),:2]
    after = xy[np.argmax(layout.coordinates(xy)[0])]
    return {post.name:rail,frame.name:ribs}, {"修正前":placement.at(before),
                                               "修正後":placement.at(after),"現地写真":"k00_R"}, contact


def move_road64_boards(flat, placement):
    """旧案内板は、同じ案内を載せた柱と一緒に県道の歩道へ寄せる。"""
    poles = flat.nodes["1WALL_kitahara_polesign_poles"]
    pole_vertices, faces = poles.mesh(flat.data)
    pole_xyz = kn5_patch.world_vertices(pole_vertices)
    new_poles = pole_vertices.copy()
    moves, edits = {}, {}
    for name, photo, distance in (("kitahara_polesign_0", "k27_L", 1.58),
                                  ("kitahara_polesign_1", "k27_R", .90)):
        node = flat.nodes[name]
        v, f = node.mesh(flat.data)
        base = anchor(points(flat, (name,)))[:2]
        near = np.array(placement.branch.interpolate(placement.branch.project(Point(base))).coords[0])
        direction = base - near
        offset = distance * direction / np.linalg.norm(direction)
        dst = base + offset
        dz = float(placement.floor(*dst)[0] - placement.floor(*base)[0])
        delta = np.r_[offset,dz] @ kn5.C.T
        moved = v.copy()
        moved[:,:3] += delta
        edits[name] = _mesh_payload(flat,node,f,moved)
        mask = np.linalg.norm(pole_xyz[:,:2] - base, axis=1) < 4.
        assert mask.any() and not mask.all()
        assert np.array_equal(mask[faces].any(1), mask[faces].all(1))
        new_poles[mask,:3] += delta
        moves[name] = {"修正前": placement.at(base), "修正後": placement.at(dst), "現地写真":photo}
    edits[poles.name] = _mesh_payload(flat,poles,faces,new_poles)
    return edits,moves


def patch_models(track, temporary, placement, previous, protected):
    changes, contacts, removed = {}, {}, {}
    objects = previous["objects"]

    def save(file, flat, edits, **kwargs):
        temporary_path = temporary / file
        write_model(temporary_path, flat, edits, **kwargs)
        temporary_path.replace(track / file)
        changes[file] = sorted(edits.keys() | kwargs.get("additions", {}).keys())

    with kn5_patch.open_flat(SOURCE / "yabitsu_s5.kn5") as old_road:
        for name, (replacement, photo) in OLD_MESHES.items():
            node = old_road.nodes[name]
            before = anchor(points(old_road, [name]))
            removed[name] = {"修正前": placement.at(before[:2]), "修正後": replacement,
                             "現地写真": photo, "面数": node.index_count//3}
        save("yabitsu_s5.kn5", old_road, dict.fromkeys(OLD_MESHES, b""))
        with kn5_patch.open_flat(SOURCE / MODEL) as flat:
            edits, stripes, textures, starts = pavement(flat, old_road, placement, temporary)
            tree_edits, tree_faces = replace_front_row(flat, placement.layout)
            edits.update(tree_edits)
            save(MODEL, flat, edits, additions=stripes, textures=textures)

    with kn5_patch.open_flat(SOURCE / "yabitsu_kitahara.kn5") as flat:
        route_edits, route_moves = move_road64_boards(flat, placement)
        save("yabitsu_kitahara.kn5", flat, route_edits)
    with kn5_patch.open_flat(SOURCE / NEW_MODEL) as flat:
        edits, offsets, contacts = positions(flat, objects, placement)
        rail, position, contact = mount_fence(flat, placement, objects["mount_mesh_south"])
        edits.update(rail)
        offsets["mount_mesh_south"] = position
        contacts["mount_mesh_south"] = contact
        omit = invisible_faces(flat, placement, objects, edits)
        variants, materials = new_wall_materials(flat, objects, edits)
        textures = lighten_textures(flat) | variants
        plants, roots, plant_count = add_plants(flat, placement, previous["wall_profiles"], protected)
        save(NEW_MODEL, flat, edits, additions=plants, textures=textures, materials=materials)
    return {"changed_nodes": changes, "moved": offsets | route_moves, "contacts": contacts, "removed_duplicates": removed,
            "old_front_faces": tree_faces, "culled_faces": omit, "paint_stations": starts,
            "plants": plant_count, "plant_contact_points": len(roots),
            "plant_nodes": list(plants), "gap_fill_footings": 0}


def build(target):
    target = Path(target).resolve()
    if target.exists() or target.parent != WORK.resolve() or not target.name.startswith("build_k05."):
        raise ValueError(f"K05の未使用の試験版出力先が必要です: {target}")
    formal = checksums(FORMAL)
    if formal != read_json(PROTECTED):
        raise ValueError("Macの完成品がK04の基準と一致しません")
    base = checksums(SOURCE)
    assets = digest_sources()
    layout = Place()
    previous = read_json(K04 / "k04_build_audit.json")
    placement = Placement(SOURCE, layout)
    dummies = local_dummies(SOURCE, layout)
    protected = shapely.union_all([shape.buffer(2., join_style="mitre")
                                  for shape, _, _ in traffic_boxes(layout, dummies).values()] + [placement.protected])
    with TemporaryDirectory(dir=WORK, prefix="k05_build_") as folder:
        temporary = Path(folder)
        track = temporary / "yabitsu"
        clone_tree(SOURCE, track)
        report = patch_models(track, temporary, placement, previous, protected)
        current = checksums(track)
        changed = sorted(n for n in base if base[n] != current[n])
        assert base.keys() == current.keys() and changed == sorted(report["changed_nodes"])
        assert checksums(SOURCE) == base and checksums(FORMAL) == formal and digest_sources() == assets
        report["protected_driving"] = protect_driving(track, FORMAL, formal, layout)
        listings = {ini.name: model_files(ini.read_bytes()) for ini in sorted(track.glob("models_*.ini"))}
        assert len(listings) == 12 and all(NEW_MODEL in names and all((track / n).is_file() for n in names)
                                           for names in listings.values())
        report["layouts"] = listings
        report["triangle_counts"] = previous["triangle_counts"] | {"k05": face_counts(track, layout)}
        print({k:sum(v.values()) for k,v in report["triangle_counts"].items()}, flush=True)
        report["texture_bytes"] = {}
        for path in (SOURCE, track):
            with kn5_patch.open_flat(path / NEW_MODEL) as flat:
                report["texture_bytes"]["K04" if path == SOURCE else "K05"] = sum(b-a for a,b in flat.texture_ranges.values())
        report["source_unchanged"] = True
        write_json(temporary / "k05_build_audit.json", report)
        write_json(temporary / "transfer_k05.json",
                   {"files": [{"path": n, "before": base[n], "after": current[n]} for n in changed]})
        target.mkdir()
        for name in ("yabitsu", "k05_build_audit.json", "transfer_k05.json"):
            (temporary / name).replace(target / name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    print(build(parser.parse_args().output))

"""M06最終KN5の複製に蓑毛M07の局所変更を適用する。"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from . import kn5, kn5_patch
from .kominoge_stage import checksums, clone_tree, write_json
from .kominoge_t02b_stage import relocated_material
from .kominoge_t04_placement import Height
from .kominoge_t04b_stage import combine
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, Layout, WORK
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import ASSETS, NIGHT
from .minoge_m06_audit import read_surfaces, source_placements

BASE = WORK/"build_m06.finish"


def trim_woodland(path, scope):
    """境界付近の低木は、葉の先端まで作り込み範囲に収まる面だけを保存する。"""
    import shapely

    edits = {}
    temp = path.with_suffix(".trimmed.kn5")
    with kn5_patch.open_flat(path) as flat:
        for name, node in flat.nodes.items():
            if not name.startswith("m07_woodland_shrubs_"):
                continue
            vertices, faces = node.mesh(flat.data)
            xyz = kn5_patch.world_vertices(vertices)
            inside = shapely.intersects_xy(scope, xyz[:, 0], xyz[:, 1])
            keep = inside[faces].all(axis=1)
            if not keep.all():
                edits[name] = kn5_patch.indices_payload(flat, node, faces[keep])
        if edits:
            flat.patch(temp, edits)
            kn5_patch.verify_patch(flat, temp, edits)
    if edits:
        temp.replace(path)


def windows(obj):
    """M04の夜間点灯面の全候補。乱数で採用されなかった三角形も含めて照合する。"""
    points = []
    for meta, vertices, faces in obj.parts:
        if not meta["material"].endswith("_glass"):
            continue
        for tri in obj.vertices(vertices)[faces]:
            normal = np.cross(tri[1]-tri[0],tri[2]-tri[0])
            length = np.linalg.norm(normal)
            if length>.015 and abs(normal[2]/length)<=.19 and np.ptp(tri[:,2])>=.36:
                center = tri.mean(0)
                points.extend(center+(tri-center)*.91+normal/length*.013)
    return np.asarray(points)


def transform_parts(track, placements, transforms, night=False):
    clouds = {k: (windows(placements[k]) if night else placements[k].xyz) for k in transforms}
    trees = {k:cKDTree(v) for k,v in clouds.items() if len(v)}
    matched = {k:0 for k in transforms}
    path = track/(NIGHT if night else MODEL)
    temp = path.with_suffix(".rigid.tmp")
    with kn5_patch.open_flat(path) as flat:
        edits = {}
        for node in flat.nodes.values():
            eligible = node.name == "env_window_m04" if night else "m04_approved_" in node.name
            if not eligible:
                continue
            v, f = node.mesh(flat.data)
            world = kn5_patch.world_vertices(v)
            vertices = v.copy()
            selected = np.zeros(len(v),bool)
            for key,tree in trees.items():
                bounds = clouds[key]
                nearby = ((world>=bounds.min(0)-.001)&(world<=bounds.max(0)+.001)).all(1)
                if not nearby.any():
                    continue
                use = nearby.copy()
                use[nearby] = tree.query(world[nearby])[0]<.00017
                if not use.any():
                    continue
                if (selected&use).any() or np.any(use[f].any(1)!=use[f].all(1)):
                    raise ValueError(f"{node.name}: {key} と他の物の頂点を分離できません")
                rot, shift = transforms[key]
                selected |= use
                matched[key] += int(use[f].all(1).sum())
                vertices[use,:3] = (world[use]@rot.T+shift)@kn5.C.T
                for columns in (slice(3,6),slice(8,11)):
                    vertices[use,columns] = kn5_patch.world_vertices(v[use,columns])@rot.T@kn5.C.T
            if selected.any():
                payload = kn5_patch.indices_payload(flat,node,f,vertices)
                center = vertices[:,:3].mean(0)
                radius = np.linalg.norm(vertices[:,:3]-center,axis=1).max()+.001
                edits[node.name] = payload[:-17]+struct.pack("<4f",*center,radius)+payload[-1:]
        if not night and not all(matched.values()):
            raise ValueError(f"移動対象を見つけられません {matched}")
        if edits:
            flat.patch(temp,edits)
            kn5_patch.verify_patch(flat,temp,edits)
    if edits:
        temp.replace(path)
    return matched


def prepare(stage):
    from .minoge_m07_lots import lot_moves, patch_lots
    from .minoge_m07_lot_edges import courtyard_moves
    from .minoge_m07_plaza import h14_transform
    stage = stage.resolve()
    if stage.parent!=WORK.resolve() or not stage.name.startswith("build_m07."):
        raise ValueError("M07用の作業フォルダを指定してください")
    stage.mkdir(exist_ok=True)
    track = stage/"yabitsu"
    if track.exists():
        raise FileExistsError(track)
    source = BASE/"yabitsu"
    base_hashes, formal_hashes = checksums(source), checksums(FORMAL)
    reviewed = {asset:checksums(ASSETS/asset) for asset in ("minoge_around","minoge_bus")}
    clone_tree(source,track)
    before = json.loads((BASE/"verification_m06.json").read_text())
    objects = source_placements(before)
    courtyard = courtyard_moves()
    transforms = {k:(np.eye(3),np.array(delta)) for k,delta in (lot_moves() | courtyard).items()}
    transforms["m03_H14"] = h14_transform()
    day = transform_parts(track,objects,transforms)
    night = transform_parts(track,objects,transforms,night=True)
    with np.load(BASE/"m06_support_points.npz") as saved:
        supports = dict(saved)
    placements = before["placement"]
    changed = {}
    for key,(rot,delta) in transforms.items():
        obj = objects[key]
        new = replace(obj, rotation=rot@obj.rotation, delta=obj.delta@rot.T+delta)
        supports[key] = supports[key]@rot.T+delta
        placements[key].update(rotation_matrix=new.rotation.tolist(), final_bounds_m=[new.xyz.min(0).tolist(),new.xyz.max(0).tolist()],
                               move_m=(new.anchor-obj.origin).tolist())
        changed[key] = new
    write_json(stage/"m07_placement.json",dict(placement=placements))
    np.savez(stage/"m07_support_points.npz",**supports)
    lots = patch_lots(track,BASE,extra_bases={k:changed[k].bases() for k in ("m03_H14", *courtyard)})
    lots["courtyard_moves_enu_m"] = courtyard
    write_json(stage/"m07_prepared.json",dict(base_hashes=base_hashes,formal_hashes=formal_hashes,reviewed=reviewed,
                                            lots=lots,day=day,night=night))
    print("敷地と承認部品を配置",stage,flush=True)


def finish(stage):
    from .minoge_m07_banks import banks_edits, patch_nio_road
    from .minoge_m07_lot_edges import add_edges, clear_court_grass
    from .minoge_m07_plaza import add_plaza

    stage = stage.resolve()
    if stage.parent!=WORK.resolve() or not stage.name.startswith("build_m07."):
        raise ValueError("M07用の作業フォルダを指定してください")
    state = json.loads((stage/"m07_prepared.json").read_text())
    base_hashes,formal_hashes,reviewed = (state[k] for k in ("base_hashes","formal_hashes","reviewed"))
    lots,day,night = (state[k] for k in ("lots","day","night"))
    track,source = stage/"yabitsu",BASE/"yabitsu"
    visibility_before = stage/"visibility_before.json"
    if not visibility_before.exists():
        from .minoge_m07_visibility import visibility
        visibility(BASE, visibility_before)
    layout = Layout()
    surfaces,_ = read_surfaces(track,layout)
    height = Height(np.concatenate(list(surfaces.values())))
    with TemporaryDirectory(dir=stage) as directory:
        scratch = Path(directory)
        manifest = Manifest(scratch)
        group = "minoge_m07"
        plaza = add_plaza(manifest,group,height)
        edge_edits,edge_stats = add_edges(manifest,group,track,layout)
        overlay_source = track/MODEL
        if edge_edits:
            with kn5_patch.open_flat(overlay_source) as original:
                original.patch(scratch/"edged.kn5",edge_edits)
                kn5_patch.verify_patch(original,scratch/"edged.kn5",edge_edits)
            overlay_source = scratch/"edged.kn5"
        lots["retaining_wall_ends"] = edge_stats
        with kn5_patch.open_flat(overlay_source) as old:
            edits,banks = banks_edits(old,layout,manifest,group,visibility_file=visibility_before,track=track)
            if any(k not in old.nodes for k in edits):
                raise ValueError("沢・仁王門の変更対象ノードが見つかりません")
            # A material can refer directly to an existing KN5 material. Give
            # its temporary record a unique name and relocate node indices.
            aliases = {}
            for mesh in manifest.meshes.values():
                mat = mesh["material"]
                if mat not in manifest.materials and mat in old.materials:
                    alias = "m07_ref_"+mat
                    aliases[alias]=old.materials.index(mat)
                    manifest.add_material(alias,color=(.5,.5,.5))
                    mesh["material"]=alias
            extra = kn5.write_from_manifest(manifest.save(),group,scratch/"extra.kn5")
            with kn5_patch.open_flat(extra) as new:
                if set(old.nodes)&set(new.nodes) or set(old.textures)&set(new.textures) or set(old.materials)&set(new.materials):
                    raise ValueError("既存KN5と追加データに同名の項目があります")
                additions = {}
                for name,n in new.nodes.items():
                    target = aliases.get(new.materials[n.material],len(old.materials)+n.material)
                    additions[name] = relocated_material(new,n,target-n.material)
                combine(old,new,scratch/MODEL,edits,additions)
        trim_woodland(scratch/MODEL, layout.scope)
        (scratch/MODEL).replace(track/MODEL)
    banks["nio_old_road"] = patch_nio_road(track, layout)
    lots["cleared_court_grass"] = clear_court_grass(track, layout)
    after = checksums(track)
    modified = sorted(p for p,h in after.items() if base_hashes.get(p)!=h)
    if after.keys()!=base_hashes.keys() or set(modified)-{MODEL,"yabitsu_main.kn5",NIGHT}:
        raise ValueError(f"M06から想定外のファイル変更 {modified}")
    if checksums(FORMAL)!=formal_hashes or checksums(source)!=base_hashes or any(checksums(ASSETS/a)!=d for a,d in reviewed.items()):
        raise ValueError("保護対象の内容が生成中に変化しました")
    transfer = [{"path":p,"before_sha256":formal_hashes.get(p),"after_sha256":h,
                 "bytes":(track/p).stat().st_size} for p,h in after.items() if formal_hashes.get(p)!=h]
    write_json(stage/"transfer_m07.json",{"relative_to":"yabitsu/","files":transfer})
    write_json(stage/"m07_build.json",dict(lots=lots,banks=banks,plaza=plaza,transformed_faces=day,
        night_faces=night,source_file_count=len(base_hashes),formal_file_count=len(formal_hashes),
        approved_file_count=sum(map(len,reviewed.values())),changed_vs_m06=modified))
    print("M07組み立て済み",stage,modified,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("action", choices=["prepare","finish","all"], default="all",nargs="?")
    args = p.parse_args()
    if args.action in ("prepare","all"):
        prepare(args.stage)
    if args.action in ("finish","all"):
        finish(args.stage)

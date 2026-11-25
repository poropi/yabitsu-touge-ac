"""M07最終版を複製し、蓑毛の道路沿いのM08試験版を作成する。"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kn5, kn5_patch
from .kominoge_stage import checksums, clone_tree, write_json
from .kominoge_t02b_stage import relocated_material
from .kominoge_t04b_stage import combine
from .manifest import Manifest
from .minoge_m02_ground import FORMAL, MAIN, WORK, Layout
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import ASSETS, NIGHT
from .minoge_m06_audit import source_placements

BASE = WORK/"build_m07.final"


def sources():
    return dict(formal=checksums(FORMAL),m07=checksums(BASE/"yabitsu"),
                approved={a:checksums(ASSETS/a) for a in ("minoge_around","minoge_bus")})


def insert(track,manifest,group, *, alias_prefix="m08_ref_"):
    directory=manifest.root
    with kn5_patch.open_flat(track/MODEL) as old:
        aliases={}
        double_sided = {old.materials[node.material] for name,node in old.nodes.items()
                        if name.endswith("_back") and name[:-5] in old.nodes}
        # M02's original foliage cards were replaced in M04. The surviving
        # material is still used for the two-sided foliage on the new trees.
        double_sided.add("m02_tree")
        for mesh in manifest.meshes.values():
            mat=mesh["material"]
            if mat not in manifest.materials:
                alias=alias_prefix+mat
                if alias not in aliases:
                    aliases[alias]=old.materials.index(mat)
                    manifest.add_material(alias,color=(.5,.5,.5),two_sided=mat in double_sided)
                mesh["material"]=alias
        extra=kn5.write_from_manifest(manifest.save(),group,directory/"extra.kn5")
        with kn5_patch.open_flat(extra) as new:
            if set(old.nodes)&set(new.nodes) or set(old.textures)&set(new.textures) or set(old.materials)&set(new.materials):
                raise ValueError("追加データの名前が重複しています")
            additions={}
            for name,node in new.nodes.items():
                target=aliases.get(new.materials[node.material],len(old.materials)+node.material)
                additions[name]=relocated_material(new,node,target-node.material)
            combine(old,new,directory/MODEL,{},additions)
    (directory/MODEL).replace(track/MODEL)


def placements(stage,result):
    record=json.loads((BASE/"m07_placement.json").read_text())
    objects=source_placements(record)
    with np.load(BASE/"m07_support_points.npz") as data:
        supports=dict(data)
    transforms={}
    for section in result.values():
        for field in ("placement_shifts","placement_moves_enu_m"):
            transforms.update({k:(np.eye(3),np.asarray(d)) for k,d in section.get(field,{}).items()})
    h=result["bridge"]["house"]
    transforms["m03_H08"]=np.asarray(h["matrix"]),np.asarray(h["translation"])
    for key,(rotation,delta) in transforms.items():
        obj=objects[key]
        moved=replace(obj,rotation=rotation@obj.rotation,delta=obj.delta@rotation.T+delta)
        record["placement"][key].update(rotation_matrix=moved.rotation.tolist(),
            final_bounds_m=[moved.xyz.min(0).tolist(),moved.xyz.max(0).tolist()],
            move_m=(moved.anchor-obj.origin).tolist())
        supports[key]=supports[key]@rotation.T+delta
    write_json(stage/"m08_placement.json",record)
    np.savez(stage/"m08_support_points.npz",**supports)


def build(stage):
    from . import minoge_m08_south, minoge_m08_central, minoge_m08_bridge, minoge_m08_north
    initial=json.loads((stage/"protected_before.json").read_text())
    final=stage/"yabitsu"
    if final.exists():
        raise FileExistsError(final)
    layout=Layout()
    with TemporaryDirectory(dir=stage,prefix="assembly_") as directory:
        temp=Path(directory)
        track=temp/"yabitsu"
        clone_tree(BASE/"yabitsu",track)
        root=temp/"assembly"
        root.mkdir()
        manifest=Manifest(root)
        result={}
        for name,part in (("south",minoge_m08_south),("central",minoge_m08_central),
                          ("bridge",minoge_m08_bridge),("north",minoge_m08_north)):
            print("区間の組み込み",name,flush=True)
            result[name]=part.apply(track,layout,manifest,"minoge_m08")
        insert(track,manifest,"minoge_m08")
        result["central"]["fork_gutter_connections"]=minoge_m08_central.settle_fork_gutter(track,layout)
        placements(stage,result)
        write_json(stage/"m08_build.json",result)
        actual=checksums(track)
        changed=sorted(p for p,h in actual.items() if initial["m07"].get(p)!=h)
        if actual.keys()!=initial["m07"].keys() or set(changed)-{MAIN,MODEL,NIGHT,"yabitsu_mountain_dress.kn5"}:
            raise ValueError(f"想定外の変更 {changed}")
        if initial!=sources():
            raise ValueError("M07、正式版または承認モデルが変更されました")
        transfers=[dict(path=p,before_sha256=initial["formal"].get(p),after_sha256=h,
                        bytes=(track/p).stat().st_size) for p,h in actual.items() if initial["formal"].get(p)!=h]
        write_json(stage/"transfer_m08.json",dict(relative_to="yabitsu/",files=transfers))
        write_json(stage/"protected_after.json",dict(changed_vs_m07=changed,file_count=len(actual),
            formal_files=len(initial["formal"]),approved_files=sum(len(h) for h in initial["approved"].values())))
        track.rename(final)
    (WORK/"transfer_m08.json").write_bytes((stage/"transfer_m08.json").read_bytes())
    print("生成済み",final,changed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("action",choices=["snapshot","build"])
    a=p.parse_args()
    stage=a.stage.resolve()
    if stage.parent!=WORK.resolve() or not stage.name.startswith("build_m08."):
        raise ValueError("M08試験版の出力先を指定してください")
    if a.action=="snapshot":
        stage.mkdir(exist_ok=True)
        write_json(stage/"protected_before.json",sources())
    else:
        build(stage)

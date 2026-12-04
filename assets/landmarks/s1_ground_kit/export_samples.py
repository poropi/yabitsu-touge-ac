"""隔離した G02 の Blender 見本を KN5 へ変換し、書いたバイトを読み直して検算する。

リポジトリの .venv/bin/python で実行する。引数は省略で10区分すべて、
個別更新は 01 03 のように区分番号を渡す。Blender はバックグラウンドで動く。
"""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[2]
CHECK = ROOT / "export/s1_ground/work/g02/kn5_check.json"
SLOTS = {"txDiffuse": 0, "txNormal": 1, "txMaps": 2, "txDetail": 3, "txNormalDetail": 4}
LIMIT = 65_535


def arrays(collection, attribute, width, dtype):
    data = np.empty(len(collection)*width, dtype=dtype)
    collection.foreach_get(attribute, data)
    return data.reshape(-1,width)


def extract(blend, folder):
    """Blender 側。三角形の角ごとにワールド座標、法線、稼働UVを保存する。"""
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    game = bpy.data.collections["GAME"]
    graph = bpy.context.evaluated_depsgraph_get()
    meshes, specs, values = [], {}, {}
    for source in sorted(game.all_objects, key=lambda o:o.name):
        if source.type != "MESH":
            raise ValueError(f"GAME 内に未対応のオブジェクト {source.name}: {source.type}")
        obj = source.evaluated_get(graph)
        mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            mesh.calc_loop_triangles()
            xyz = arrays(mesh.vertices, "co", 3, "f")
            matrix = np.asarray(obj.matrix_world, dtype=float)
            xyz = xyz @ matrix[:3,:3].T + matrix[:3,3]
            normals = arrays(mesh.corner_normals, "vector", 3, "f") @ np.linalg.inv(matrix[:3,:3])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            uvs = arrays(mesh.uv_layers.active.data, "uv", 2, "f")
            loops = arrays(mesh.loop_triangles, "loops", 3, "i")
            if np.linalg.det(matrix[:3,:3]) < 0:
                loops = loops[:,::-1]
            vertices = arrays(mesh.loops, "vertex_index", 1, "i").ravel()
            material_ids = arrays(mesh.loop_triangles, "material_index", 1, "i").ravel()
            corners = np.column_stack((xyz[vertices],normals,uvs)).astype("f")
            for slot in np.unique(material_ids):
                material = obj.material_slots[slot].material
                specs[material.name] = json.loads(material["ac_spec"])
                material_loops = loops[material_ids==slot]
                unique, inverse = np.unique(corners[material_loops].reshape(-1,8), axis=0, return_inverse=True)
                i = len(meshes)
                values[f"v{i}"] = unique
                values[f"f{i}"] = inverse.reshape(-1,3)
                meshes.append({"object":source.name,"material":material.name,"slot":int(slot)})
        finally:
            obj.to_mesh_clear()
    if not meshes:
        raise ValueError(f"{blend.name}: GAME にメッシュがありません")
    np.savez(folder / f"{blend.stem}.npz", **values)
    (folder / f"{blend.stem}.json").write_text(json.dumps({"meshes":meshes,"materials":specs}))


def pieces(faces):
    """三角形を横断せず、頂点を共有しながら16 bit上限で分割する。"""
    for start in range(0,len(faces),LIMIT//3):
        block = faces[start:start+LIMIT//3]
        used, idx = np.unique(block.ravel(),return_inverse=True)
        yield used,idx.reshape(-1,3)


def collect_nodes(meta, data, material_ids, kn5):
    nodes = []
    for i,mesh in enumerate(meta["meshes"]):
        verts, faces = data[f"v{i}"], data[f"f{i}"]
        mid = material_ids.index(mesh["material"])
        spec = meta["materials"][mesh["material"]]
        chunks = [(np.arange(len(verts)),faces)] if len(verts)<=LIMIT else pieces(faces)
        for k,(used,tris) in enumerate(chunks):
            raw = verts[used]
            pos = raw[:,:3] @ kn5.C.T
            normal = raw[:,3:6] @ kn5.C.T
            uv = raw[:,6:8].copy()
            uv[:,1] = 1-uv[:,1]
            tangent = kn5._tangents(pos, uv, normal, tris)
            name = f'{mesh["object"]}__m{mesh["slot"]:02d}_p{k:02d}'
            for back in ([False,True] if spec.get("two_sided",False) else [False]):
                shade = -normal if back else normal
                order = tris[:,::-1] if back else tris
                nodes.append((name+("_back" if back else ""), pos, shade, uv, tangent, order, mid, raw, back))
    return nodes


def write(path, meta, nodes, ids, textures, kn5):
    with path.open("wb") as file:
        out = kn5._Out(file)
        out.raw(b"sc6969")
        out.pack("i",kn5.VERSION)
        out.pack("i",len(textures))
        for name, payload in textures.items():
            out.pack("i",1)
            out.string(name)
            out.pack("i",len(payload))
            out.raw(payload)
        out.pack("i",len(ids))
        for name in ids:
            spec = meta["materials"][name]
            out.string(name)
            out.string(spec["shader"])
            out.pack("B?i",0,spec["alpha_test"],0)
            out.pack("i",len(spec["properties"]))
            for prop,value in spec["properties"].items():
                out.string(prop)
                out.pack("10f",value,*([0.]*9))
            out.pack("i",len(spec["textures"]))
            for slot,tex_path in sorted(spec["textures"].items(), key=lambda it:SLOTS[it[0]]):
                out.string(slot)
                out.pack("i",SLOTS[slot])
                out.string(Path(tex_path).name)
        out.pack("i",kn5.NODE_BASE)
        out.string(path.stem.split(".")[0])
        out.pack("i?",len(nodes),True)
        out.pack("16f",*np.eye(4).ravel())
        for name,pos,nrm,uv,tan,tris,mid,_,_ in nodes:
            kn5._write_mesh(out,name,pos,nrm,uv,tan,tris,mid,True)


def verify(path, meta, nodes, ids, textures, kn5):
    file = kn5.read_kn5(path)
    assert file["version"]==5 and file["textures"]==textures
    assert len(file["materials"])==len(ids)
    materials = []
    for name,mat in zip(ids,file["materials"],strict=True):
        spec = meta["materials"][name]
        assert (mat["name"],mat["shader"],mat["alpha_tested"],mat["blend"])==(name,spec["shader"],spec["alpha_test"],0)
        assert set(mat["props"])==set(spec["properties"])
        for key,value in mat["props"].items():
            assert value==np.float32(spec["properties"][key])
        slots = {key:(slot,tex) for key,slot,tex in mat["textures"]}
        assert slots=={key:(SLOTS[key],Path(tex).name) for key,tex in spec["textures"].items()}
        materials.append(dict(name=name,shader=mat["shader"],two_sided=spec.get("two_sided",False),
                              alpha_tested=mat["alpha_tested"],properties=mat["props"],textures=slots))
    root=file["root"]
    assert root["active"] and np.array_equal(root["matrix"],np.eye(4))
    info=[]
    front=back_count=0
    for node,expected in zip(root["children"],nodes,strict=True):
        name,_,_,_,tan,tris,mid,source,back=expected
        assert node["name"]==name and node["material"]==mid and node["visible"] and node["renderable"]
        v=node["vertices"]
        f=node["indices"].reshape(-1,3)
        assert np.isfinite(v).all() and len(v)<=LIMIT and 0<=f.min()<=f.max()<len(v)
        np.testing.assert_array_equal(tris,f)
        # 書出関数の行列表現とは独立に KN5 から Blender の座標・UVへ戻して照合する。
        xyz=v[:,[0,2,1]]*[1,-1,1]
        normal=v[:,[3,5,4]]*[1,-1,1]*(-1 if back else 1)
        np.testing.assert_allclose(xyz,source[:,:3],atol=1e-5)
        np.testing.assert_allclose(normal,source[:,3:6],atol=1e-5)
        np.testing.assert_allclose(np.c_[v[:,6],1-v[:,7]],source[:,6:8],atol=2e-6)
        for arr in (v[:,3:6],v[:,8:11]):
            np.testing.assert_allclose(np.linalg.norm(arr,axis=1),1,atol=.0002)
        np.testing.assert_allclose((v[:,3:6]*v[:,8:11]).sum(1),0,atol=.0002)
        np.testing.assert_allclose(v[:,8:11],tan,atol=1e-6)
        c,r=np.array(node["bsphere_center"]),node["bsphere_radius"]
        assert np.linalg.norm(v[:,:3]-c,axis=1).max()<=r+.0001
        if back:
            back_count+=len(f)
        else:
            front+=len(f)
        info.append(dict(node=name,material=ids[mid],vertices=len(v),triangles=len(f),back=back))
    count = sum(e["triangles"] for e in info)
    return dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                blender_triangles=front,reverse_triangles=back_count,kn5_triangles=count,
                max_node_vertices=max(e["vertices"] for e in info),nodes=info,materials=materials,
                textures={k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest(),
                                 mip_levels=struct.unpack_from("<I",v,28)[0]) for k,v in textures.items()})


def pack(stem, folder, out_dir, texture_root=KIT):
    sys.path.insert(0,str(ROOT))
    from yabitsu import kn5
    meta=json.loads((folder/f"{stem}.json").read_text())
    ids=list(meta["materials"])
    textures={}
    for spec in meta["materials"].values():
        for p in spec["textures"].values():
            path=texture_root/p
            payload=path.read_bytes()
            if payload[:4]!=b"DDS " or struct.unpack_from("<I",payload,28)[0]<2:
                raise ValueError(f"{p}: 縮小版を持つ DDS が必要です")
            if path.name in textures and textures[path.name]!=payload:
                raise ValueError(f"{p}: 同名画像の内容が一致しません")
            textures[path.name]=payload
    with np.load(folder/f"{stem}.npz") as data:
        nodes=collect_nodes(meta,data,ids,kn5)
    out_dir.mkdir(exist_ok=True)
    path=out_dir/f"{stem}.staging.kn5"
    try:
        write(path,meta,nodes,ids,textures,kn5)
        stats=verify(path,meta,nodes,ids,textures,kn5)
        path.replace(out_dir/f"{stem}.kn5")
        return stats
    finally:
        path.unlink(missing_ok=True)


def main():
    ids=[int(n) for n in sys.argv[1:]] or range(1,11)
    if any(n not in range(1,11) for n in ids):
        raise ValueError("区分番号は01〜10で指定してください")
    samples=[KIT/f"sample_{i:02d}.blend" for i in ids]
    if any(not p.is_file() for p in samples):
        raise FileNotFoundError([p.name for p in samples if not p.is_file()])
    with tempfile.TemporaryDirectory(prefix="g02_kn5_") as tmp:
        folder=Path(tmp)
        subprocess.run([shutil.which("blender"),"-b","--factory-startup","--python-exit-code","1",
                        "--python",str(Path(__file__).resolve()),"--","extract",str(folder),*map(str,samples)],check=True)
        report=json.loads(CHECK.read_text()) if CHECK.exists() else {}
        for p in samples:
            report[p.stem]=pack(p.stem,folder,KIT/"samples_kn5")
            print(p.stem,report[p.stem]["kn5_triangles"],flush=True)
        CHECK.parent.mkdir(exist_ok=True,parents=True)
        temp=CHECK.with_suffix(".tmp")
        temp.write_text(json.dumps(report,indent=2,ensure_ascii=False,sort_keys=True)+"\n")
        temp.replace(CHECK)


if __name__=="__main__":
    if "--" in sys.argv:
        action,directory,*paths=sys.argv[sys.argv.index("--")+1:]
        if action!="extract":
            raise ValueError(action)
        for path in paths:
            extract(Path(path),Path(directory))
    else:
        main()

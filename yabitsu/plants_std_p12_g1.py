"""Recover each baked near-tree transform from the original KN5 vertex stream."""
from collections import defaultdict
from dataclasses import dataclass
import struct

import numpy as np

from . import kn5, kn5_patch


@dataclass(frozen=True)
class Tree:
    name: str
    root: np.ndarray
    transform: np.ndarray
    faces: int
    residual: float
    start: int


class NearTrees:
    def __init__(self, old_models, approved):
        self.old = {k: v for k, v in old_models.items() if k.startswith("near_")}
        self.new = {}
        self.prefix = defaultdict(list)
        self.fit_data = {}
        for key, m in self.old.items():
            with np.load(approved / f"{key}.npz") as data:
                self.new[key] = {name: data[name] for name in data.files}
            self.prefix[np.ascontiguousarray(m.uvs[:4], dtype="<f4").tobytes()].append(key)
            xy = m.verts[:, 0].astype(float) + 1j*m.verts[:, 1]
            mean = xy.mean()
            center = xy-mean
            self.fit_data[key] = (mean, center, np.vdot(center, center).real)

    def fit(self, name, world):
        model = self.old[name]
        mean, center, energy = self.fit_data[name]
        xy = world[:, 0].astype(float) + 1j*world[:, 1]
        rot = np.vdot(center, xy) / energy
        origin = xy.mean() - mean*rot
        scale = abs(rot)
        root = np.array([origin.real, origin.imag, (world[:, 2] - scale*model.verts[:, 2]).mean()])
        c, s = rot.real, rot.imag
        transform = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., scale]])
        residual = float(np.max(abs(model.verts @ transform + root - world)))
        return transform, root, residual

    def decode(self, world, uv, faces):
        if not len(world):
            return
        if np.any(faces >= len(world)):
            raise ValueError("旧近景木の頂点番号が範囲外")
        start = 0
        first = faces[:, 0]
        counts = np.bincount(first, minlength=len(world)).cumsum()
        while start < len(world):
            prefix = np.ascontiguousarray(uv[start:start+4], dtype="<f4").tobytes()
            possible = self.prefix.get(prefix, ())
            fits = []
            for name in possible:
                model = self.old[name]
                stop = start + len(model.verts)
                if stop <= len(uv) and np.array_equal(uv[start:stop], model.uvs):
                    transform, root, residual = self.fit(name, world[start:stop])
                    fits.append((residual, name, transform, root, stop))
            if not fits:
                raise ValueError(f"旧近景木をUVで識別できません。頂点 {start}")
            residual, name, transform, root, stop = min(fits, key=lambda x: x[0])
            if residual > .002:
                raise ValueError(f"焼き込み変換を復元できません。頂点 {start} {name} 最大誤差 {residual:.6f} m")
            if len(fits) > 1 and sum(x[0] <= .002 for x in fits) != 1:
                raise ValueError(f"旧近景木A/Bを一意に識別できません。頂点 {start}")
            count = int(counts[stop-1] - (counts[start-1] if start else 0))
            yield Tree(name, root, transform, count, residual, start)
            start = stop

    def pack(self, flat, node, trees, material, *, nonuniform=False):
        xyz, normals, uv, tris = [], [], [], []
        offset = 0
        for t in trees:
            if not t.faces:
                continue
            data = self.new[t.name]
            local = data["verts"]
            xyz.append(local @ t.transform + t.root)
            if nonuniform:
                world_normals = data["normals_blender"] @ np.linalg.inv(t.transform).T
                normals.append(world_normals / np.linalg.norm(world_normals, axis=1, keepdims=True))
            else:
                normals.append(data["normals_blender"] @ (t.transform / np.linalg.norm(t.transform[2])))
            uv.append(data["uvs"] * [1., -1.] + [0., 1.])
            tris.append(data["faces"] + offset)
            offset += len(local)
        if not tris:
            return b""
        if offset > 65535:
            raise ValueError(f"{node.name}: 頂点数がKN5の上限を超過")
        x = np.concatenate(xyz) @ kn5.C.T
        n = np.concatenate(normals) @ kn5.C.T
        u = np.concatenate(uv)
        f = np.concatenate(tris)
        t = kn5._tangents(x, u, n, f)
        out = kn5._Out()
        lod_in, lod_out = struct.unpack("<ff", flat.data[node.end-25:node.end-17])
        if lod_in != 0.:
            raise ValueError(f"{node.name}: 未対応のLOD開始距離です: {lod_in}")
        kn5._write_mesh(out, node.name, x, n, u, t, f, material, bool(flat.data[node.end-1]),
                        cast_shadows=bool(flat.data[node.vertices_at-7]), lod_out=lod_out)
        return out.b.getvalue()

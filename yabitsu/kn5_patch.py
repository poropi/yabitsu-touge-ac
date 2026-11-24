"""Inspect flat project KN5s and copy unedited nodes and material tables verbatim."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import mmap
import struct

import numpy as np

from . import kn5


@dataclass(frozen=True)
class Node:
    name: str
    start: int
    end: int
    vertices_at: int = 0
    vertex_count: int = 0
    indices_at: int = 0
    index_count: int = 0
    material: int = 0
    sphere: tuple = ()

    def mesh(self, data):
        v = np.frombuffer(data[self.vertices_at:self.vertices_at + self.vertex_count * 44], "<f4").reshape(-1, 11)
        f = np.frombuffer(data[self.indices_at:self.indices_at + self.index_count * 2], "<u2").reshape(-1, 3)
        return v, f


class Flat:
    def __init__(self, data):
        self.data = data
        r = kn5._In(data)
        if r.take(6) != b"sc6969" or r.one("i") != 5:
            raise ValueError("project KN5 v5 required")
        self.textures = []
        self.texture_ranges = {}
        for _ in range(r.one("i")):
            r.one("i")
            self.textures.append(r.string())
            size = r.one("i")
            self.texture_ranges[self.textures[-1]] = (r.p, r.p + size)
            r.p += size
        self.materials = []
        self.material_ranges = []
        self.diffuse_textures = []
        self.normal_textures = []
        self.alpha_tested = []
        self.alpha_ref = []
        self.blend = []
        for _ in range(r.one("i")):
            start = r.p
            self.materials.append(r.string())
            r.string()
            blend, alpha, _ = r.unpack("B?i")
            self.alpha_tested.append(alpha)
            self.blend.append(blend)
            cutoff = .3
            for _ in range(r.one("i")):
                prop = r.string()
                if prop == "ksAlphaRef":
                    cutoff = r.one("f") or .3
                    r.p += 36
                else:
                    r.p += 40
            self.alpha_ref.append(cutoff)
            diffuse = normal = None
            for _ in range(r.one("i")):
                slot, _, texture = r.string(), r.one("i"), r.string()
                if slot == "txDiffuse":
                    diffuse = texture
                elif slot == "txNormal":
                    normal = texture
            self.diffuse_textures.append(diffuse)
            self.normal_textures.append(normal)
            self.material_ranges.append((start, r.p))
        if r.one("i") != kn5.NODE_BASE:
            raise ValueError("KN5 root must be a base")
        self.root = r.string()
        self.count_at = r.p
        count = r.one("i")
        r.p += 65
        self.children_at = r.p
        self.nodes = {}
        for _ in range(count):
            start = r.p
            typ, name = r.one("i"), r.string()
            children, _ = r.unpack("i?")
            if children or name in self.nodes:
                raise ValueError(f"non-flat KN5 or duplicate node: {name}")
            if typ == kn5.NODE_BASE:
                r.p += 64
                node = Node(name, start, r.p)
            elif typ == kn5.NODE_MESH:
                r.p += 3
                nv = r.one("i")
                vertex_at = r.p
                r.p += nv * 44
                ni = r.one("i")
                index_at = r.p
                r.p += ni * 2
                material = r.one("i")
                r.p += 12
                sphere = r.unpack("4f")
                r.p += 1
                node = Node(name, start, r.p, vertex_at, nv, index_at, ni, material, sphere)
            else:
                raise ValueError(f"unsupported KN5 node: {name}")
            self.nodes[name] = node
        if r.p != len(data):
            raise ValueError("trailing data in KN5")

    def raw(self, node):
        return self.data[node.start:node.end]

    def inventory(self):
        return {n.name: sha256(self.raw(n)).hexdigest() for n in self.nodes.values()}

    def patch(self, path, edits, *, additions=None):
        """Edits map exact node names to replacement payloads or an empty byte string."""
        if edits.keys() - self.nodes.keys():
            raise ValueError("edit refers to missing KN5 nodes")
        with path.open("wb") as out:
            self.write_patch(out, edits, additions=additions)

    def write_patch(self, out, edits, *, additions=None):
        if edits.keys() - self.nodes.keys():
            raise ValueError("edit refers to missing KN5 nodes")
        additions = additions or {}
        if additions.keys() & self.nodes.keys() or any(not payload for payload in additions.values()):
            raise ValueError("invalid KN5 additions")
        out.write(self.data[:self.count_at])
        count = len(self.nodes) + len(additions) - sum(not payload for payload in edits.values())
        out.write(struct.pack("<i", count))
        out.write(self.data[self.count_at + 4:self.children_at])
        for node in self.nodes.values():
            out.write(edits[node.name] if node.name in edits else self.raw(node))
        for payload in additions.values():
            out.write(payload)


@contextmanager
def open_flat(path):
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        yield Flat(data)


def world_vertices(v):
    return v[:, [0, 2, 1]] * [1, -1, 1]


def indices_payload(flat, node, faces, vertices=None):
    """Reuse the vertex and mesh metadata bytes when only whole triangles are removed."""
    if not len(faces):
        return b""
    raw = flat.data
    if vertices is None:
        prefix = raw[node.start:node.indices_at - 4]
    else:
        prefix = (raw[node.start:node.vertices_at - 4] + struct.pack("<i", len(vertices))
                  + vertices.astype("<f4").tobytes())
    return (prefix + struct.pack("<i", faces.size) + faces.astype("<u2").tobytes()
            + raw[node.indices_at + node.index_count * 2:node.end])


def invisible_mesh(flat, node, faces, name):
    """Keep original contact geometry, with a new name and no draw or shadow."""
    payload = indices_payload(flat, node, faces)
    flags_at = node.vertices_at - node.start - 7
    encoded = name.encode("utf-8")
    return (payload[:4] + struct.pack("<i", len(encoded)) + encoded
            + payload[flags_at - 5:flags_at] + bytes((0, 0, 1))
            + payload[flags_at + 3:-1] + bytes((0,)))


def verify_patch(before, after, edits, *, additions=None):
    additions = additions or {}
    with open_flat(after) as actual:
        if (before.data[:before.count_at] != actual.data[:actual.count_at]
                or before.data[before.count_at + 4:before.children_at] != actual.data[actual.count_at + 4:actual.children_at]):
            raise ValueError(f"{after}: KN5 header changed")
        names = [name for name in before.nodes if name not in edits or edits[name]]
        if list(actual.nodes) != [*names, *additions]:
            raise ValueError(f"{after}: unexpected KN5 node changes")
        for name in names:
            expected = edits[name] if name in edits else before.raw(before.nodes[name])
            if actual.raw(actual.nodes[name]) != expected:
                raise ValueError(f"{after}: node changed outside allowed edit: {name}")
        for name, expected in additions.items():
            if actual.raw(actual.nodes[name]) != expected:
                raise ValueError(f"{after}: unexpected added node payload: {name}")

"""Carry the local white and orange paint through the first native marking segment."""
from io import BytesIO
import struct

import numpy as np
from PIL import Image

from . import kn5, kn5_patch
from .kominoge_entry_asphalt import _rgb, _sample
from .kominoge_exit import ORANGE, WHITE, mesh
from .kominoge_split import taper
from .kominoge_stage import DRESS, MODEL


def texture(flat, node):
    slot = flat.nodes[node].material
    start, end = flat.texture_ranges[flat.diffuse_textures[slot]]
    return _rgb(BytesIO(flat.data[start:end]))


def paint_atlas(rows, local, native):
    # Preserve native texel density and leave a margin for mip filtering.
    res = native.shape[0]
    native_v = rows[:, 0, 7]
    v0 = np.floor(native_v.min() * res) / res - .125
    u = (np.arange(res) + .5) / res - .125
    v = (np.arange(2*res) + .5) / res + v0
    coords = []
    for field in (0, 2):
        # The native strip's U coordinates run from zero to its width in metres.
        sides = [np.interp(v, native_v[::-1], line[::-1]) for line in rows[:, :, field].T]
        span = np.interp(v, native_v[::-1], rows[::-1,1,6])
        coords.append(sides[0][:,None] + (sides[1]-sides[0])[:,None] * u / span[:,None])
    local_color = _sample(local, coords[0]/4., 1.+coords[1]/4.).astype(float)
    native_color = _sample(native, u, v[:,None]).astype(float)
    weight = taper((v-native_v[-1])/(native_v[0]-native_v[-1]))[:,None,None]
    image = np.rint(local_color + weight * (native_color-local_color)).astype('u1')
    return kn5.dds_bytes(Image.fromarray(image)), v0


def update_paint_textures(out):
    path = out / DRESS
    temp = path.with_suffix('.paint.tmp')
    names = ("dress_edgeL_036_0", "dress_edgeR_036_0", "dress_centre_021")
    with kn5_patch.open_flat(path) as flat, kn5_patch.open_flat(out / MODEL) as local:
        tex, mats = kn5._Out(), kn5._Out()
        edits = {}
        for i, name in enumerate(names):
            source = ORANGE if "centre" in name else WHITE
            v, f = mesh(flat, name)
            data, v0 = paint_atlas(v.reshape(-1,2,11), texture(local,source), texture(flat,name))
            bitmap = f"w06_{name}.dds"
            tex.pack("i",1)
            tex.string(bitmap)
            tex.pack("i",len(data))
            tex.raw(data)
            node = flat.nodes[name]
            old_mat = flat.materials[node.material]
            old_tex = flat.diffuse_textures[node.material]
            raw = flat.data[slice(*flat.material_ranges[node.material])]
            # Reuse the shader and every coefficient, changing only its names.
            mats.string(f"{old_mat}_entry_{i}")
            mats.raw(raw[4+len(old_mat.encode()):-4-len(old_tex.encode())])
            mats.string(bitmap)
            records = v.copy()
            records[:,6] += .125
            records[:,7] = (v[:,7].astype(float)-v0) / 2.
            node_bytes = kn5_patch.indices_payload(flat,node,f,records)
            edits[name] = node_bytes[:-33]+struct.pack("<i",len(flat.materials)+i)+node_bytes[-29:]
        first = flat.material_ranges[0][0]
        last = flat.material_ranges[-1][1]
        with temp.open("wb") as dest:
            writer = kn5._Out(dest)
            writer.raw(flat.data[:10])
            writer.pack("i",len(flat.textures)+len(names))
            writer.raw(flat.data[14:first-4])
            writer.raw(tex.b.getvalue())
            writer.pack("i",len(flat.materials)+len(names))
            writer.raw(flat.data[first:last])
            writer.raw(mats.b.getvalue())
            writer.raw(flat.data[last:flat.children_at])
            for name,node in flat.nodes.items():
                writer.raw(edits[name] if name in edits else flat.raw(node))
    temp.replace(path)

    # The composed W05 config contains installed changes not present in its
    # source parts. Preserve both copies and their original line endings.
    ext = out / "extension"
    groups = {
        b"OCCLUDING_MATERIALS": (b"asphalt", [b"kominoge_entry_asphalt"]),
        b"SOAKING_MATERIALS": (b"asphalt", [b"kominoge_entry_asphalt"]),
        b"LINES_MATERIALS": (b"dress_line_white", [
            b"dress_line_white_entry_0", b"dress_line_white_entry_1", b"dress_line_orange_entry_2"]),
    }
    for config in (ext / "ext_config.ini", ext / "parts/grass_fx.ini", ext / "parts/rain.ini"):
        lines = config.read_bytes().splitlines(keepends=True)
        for i,line in enumerate(lines):
            key, _, value = line.partition(b"=")
            if key in groups:
                required, additional = groups[key]
                if required in value.rstrip().split(b","):
                    lines[i] = line.rstrip() + b"," + b",".join(additional) + line[len(line.rstrip()):]
        config.write_bytes(b"".join(lines))

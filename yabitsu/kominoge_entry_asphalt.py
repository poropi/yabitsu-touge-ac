"""Match both asphalt textures across the southern joint, with and without CSP."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from . import kn5, kn5_patch
from .kominoge_split import taper
from .kominoge_stage import MAIN, MODEL


ROAD = "1ROAD_s1_15"
ENTRY = "1ROAD_kominoge_entry_asphalt"
DIFFUSE = "w06_entry_asphalt.dds"
NORMAL = "w06_entry_asphalt_nm.dds"
BASE = "w06_entry_asphalt_base.dds"


def _sample(im, u, v):
    height, width, _ = im.shape
    coords = np.broadcast_arrays((v % 1) * height - .5, (u % 1) * width - .5)
    return np.stack([map_coordinates(channel, coords, order=1, mode="grid-wrap")
                     for channel in im.transpose(2, 0, 1)], axis=-1)


def _atlases(records, north, local, native, dressed, normals):
    # Map two full texture periods per axis; leave a mip-filter margin around all four sides.
    res = native.shape[0]
    assert all(im.shape == (res, res, 3) for im in (local, native, dressed, normals))
    low = np.array([-.125, np.floor((north - .125) * res) / res])
    side = res * 2
    atlases = [np.empty((side, side, 3), dtype=np.uint8) for _ in range(3)]
    rows = np.unique(records[:, 7])
    # Each row in the native ribbon is straight in x,z and its U is linear across its width.
    row_map = []
    for v in rows:
        row = records[records[:, 7] == v]
        a, b = row[row[:, 6].argmin()], row[row[:, 6].argmax()]
        slope = (b[[0, 2]] - a[[0, 2]]) / (b[6] - a[6])
        row_map.append([*(a[[0, 2]] - a[6] * slope), *slope])
    u = low[0] + (np.arange(side) + .5) / res
    bounds = np.asarray(row_map)
    for sy in range(0, side, 32):
        v = low[1] + (np.arange(sy, sy + 32) + .5) / res
        i = np.clip(np.searchsorted(rows, v) - 1, 0, len(rows) - 2)
        f = (v - rows[i]) / (rows[i + 1] - rows[i])
        x0, z0, dx, dz = (bounds[i] + f[:, None] * (bounds[i + 1] - bounds[i])).T
        x, z = x0[:, None] + dx[:, None] * u, z0[:, None] + dz[:, None] * u
        start = _sample(local, x / 4., z / 4. + 1.).astype(float)
        strength = taper((v - north) / (rows[-1] - north))[:, None, None]
        for dest, tile, beginning in zip(atlases, (native, dressed, normals),
                                         (start, start, np.array([128, 128, 255])), strict=True):
            end = _sample(tile, u, v[:, None])
            dest[sy:sy + 32] = np.rint((1. - strength) * beginning + strength * end)
    return low, [kn5.dds_bytes(Image.fromarray(im)) for im in atlases]


def _rgb(source):
    with Image.open(source) as im:
        return np.asarray(im.convert("RGB"))


def _new_material(flat, material):
    # Retain every shader coefficient of the source asphalt, replacing the two length-prefixed names.
    start, end = flat.material_ranges[material]
    raw = flat.data[start:end]
    old_name = flat.materials[material].encode()
    old_tex = flat.diffuse_textures[material].encode()
    out = kn5._Out()
    out.string("kominoge_entry_asphalt")
    out.raw(raw[4 + len(old_name):-4 - len(old_tex)])
    out.string(BASE)
    return out.b.getvalue()


def update_asphalt(out):
    """Move the first seven native road rows into a separately textured, gap-free physical mesh."""
    out = Path(out)
    main = out / MAIN
    ext = out / "extension"
    config = ext / "ext_config.ini"
    source_config = config.read_bytes()
    # Resolve the replacement on this specific section, rather than relying on the underlying KN5.
    section, = [b for b in source_config.decode().split("[") if b.startswith("SHADER_REPLACEMENT")
                and any(ROAD in line.removeprefix("MESHES=").split(",")
                        for line in b.splitlines() if line.startswith("MESHES="))]
    params = dict(line.split("=", 1) for line in section.splitlines() if "=" in line)
    dressed = _rgb(ext / params["RESOURCE_FILE_0"])
    normals = _rgb(ext / params["RESOURCE_FILE_1"])
    with kn5_patch.open_flat(out / MODEL) as flat:
        mat = flat.nodes["1ROAD_kominoge_00"].material
        local = _rgb(BytesIO(flat.data[slice(*flat.texture_ranges[flat.diffuse_textures[mat]])]))
    tmp = main.with_suffix(".w06.tmp")
    with kn5_patch.open_flat(main) as flat:
        node = flat.nodes[ROAD]
        vertices, faces = node.mesh(flat.data)
        native = _rgb(BytesIO(flat.data[slice(*flat.texture_ranges[flat.diffuse_textures[node.material]])]))
        longitudinal = vertices[:, 7]
        stations = np.unique(longitudinal[np.unique(faces)])
        north = float(stations[0])
        # The main road advances by one native V period every four metres.
        selection = longitudinal[faces].max(axis=1) <= stations[7]
        used, remap = np.unique(faces[selection], return_inverse=True)
        records = vertices[used].copy().astype(float)
        low, (base, diffuse, normal) = _atlases(records, north, local, native, dressed, normals)
        new_uv = (records[:, 6:8] - low) / 2.
        buf = kn5._Out()
        kn5._write_mesh(buf, ENTRY, records[:, :3], records[:, 3:6], new_uv, records[:, 8:],
                        remap.reshape(-1, 3), len(flat.materials), True)
        material_start = flat.material_ranges[0][0]
        root_start = flat.material_ranges[-1][1]
        with tmp.open("wb") as target, memoryview(flat.data) as data:
            dst = kn5._Out(target)
            dst.raw(data[:10])
            dst.pack("i", len(flat.textures) + 1)
            dst.raw(data[14:material_start - 4])
            dst.pack("i", 1)
            dst.string(BASE)
            dst.pack("i", len(base))
            dst.raw(base)
            dst.pack("i", len(flat.materials) + 1)
            dst.raw(data[material_start:root_start])
            dst.raw(_new_material(flat, node.material))
            dst.raw(data[root_start:flat.count_at])
            dst.pack("i", len(flat.nodes) + 1)
            dst.raw(data[flat.count_at + 4:node.start])
            dst.raw(kn5_patch.indices_payload(flat, node, faces[~selection]))
            dst.raw(data[node.end:])
            dst.raw(buf.b.getvalue())
    tmp.replace(main)
    (ext / DIFFUSE).write_bytes(diffuse)
    (ext / NORMAL).write_bytes(normal)
    block = (
        f"\n[SHADER_REPLACEMENT_...]\nACTIVE=1\nMESHES={ENTRY}\nSHADER={params['SHADER']}\nFILL_MISSING_TEXTURES=1\n"
        f"RESOURCE_0=txDiffuse\nRESOURCE_FILE_0={DIFFUSE}\n"
        f"RESOURCE_1=txNormal\nRESOURCE_FILE_1={NORMAL}\n").encode()
    config.write_bytes(source_config + block)
    source_part = ext / "parts/dress_s3.ini"
    source_part.write_bytes(source_part.read_bytes() + block)

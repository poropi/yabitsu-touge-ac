"""Append plant texture/material records without reserializing old KN5 records."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import kn5, kn5_patch


def texture_record(name, payload):
    record = kn5._Out()
    record.pack("i", 1)
    record.string(name)
    record.pack("i", len(payload))
    record.raw(payload)
    return record.b.getvalue()


def material_record(name, texture, properties):
    record = kn5._Out()
    record.string(name)
    record.string("ksPerPixelAT")
    record.pack("B?i", 0, True, 0)
    record.pack("i", len(properties))
    for prop, value in properties.items():
        record.string(prop)
        record.pack("10f", value, *([0.] * 9))
    record.pack("i", 1)
    record.string("txDiffuse")
    record.pack("i", 0)
    record.string(texture)
    return record.b.getvalue()


def plant_tables(source, textures):
    with kn5_patch.open_flat(source) as flat:
        mid = flat.materials.index("yabitsu_treelight_61")
        a, b = flat.material_ranges[mid]
        record = kn5._In(flat.data[a:b])
        record.string()
        record.string()
        record.unpack("B?i")
        properties = {record.string(): record.unpack("10f")[0] for _ in range(record.one("i"))}
    properties["ksAlphaRef"] = .3
    images, materials = [], []
    for texture in textures:
        name = "plants_" + texture.stem
        with Image.open(texture) as img:
            image = kn5.dds_bytes(img, alpha_ref=.3, pixel_format="DXT5")
        images.append(texture_record(name + ".dds", image))
        materials.append(material_record(name, name + ".dds", properties))
    return images, materials, properties


def table_ranges(flat):
    material_count_at = max((b for a, b in flat.texture_ranges.values()), default=14)
    materials_end = flat.material_ranges[-1][1] if flat.material_ranges else material_count_at + 4
    return material_count_at, materials_end


def patch_with_tables(flat, output, edits, additions, textures, materials):
    texture_end, material_end = table_ranges(flat)
    with TemporaryDirectory(dir=output.parent) as directory:
        expanded = Path(directory) / "source_with_plant_tables.kn5"
        with expanded.open("wb") as stream:
            stream.write(flat.data[:10])
            stream.write(struct.pack("<i", len(flat.textures) + len(textures)))
            stream.write(flat.data[14:texture_end])
            stream.writelines(textures)
            stream.write(struct.pack("<i", len(flat.materials) + len(materials)))
            stream.write(flat.data[texture_end + 4:material_end])
            stream.writelines(materials)
            stream.write(flat.data[material_end:])
        with kn5_patch.open_flat(expanded) as source:
            if (source.materials[:len(flat.materials)] != flat.materials
                    or source.textures[:len(flat.textures)] != flat.textures
                    or len(set(source.materials)) != len(source.materials)
                    or len(set(source.textures)) != len(source.textures)):
                raise ValueError("KN5 の材質・画像の追加先が一致しません")
            if source.inventory() != flat.inventory():
                raise ValueError("材質表の追加中に元のノードが変化しました")
            source.patch(output, edits, additions=additions)
            kn5_patch.verify_patch(source, output, edits, additions=additions)
    with kn5_patch.open_flat(output) as actual:
        new_tex_end, _ = table_ranges(actual)
        for old, new in ((flat.data[14:texture_end], actual.data[14:texture_end]),
                         (flat.data[texture_end + 4:material_end],
                          actual.data[new_tex_end + 4:new_tex_end + 4 + material_end - texture_end - 4])):
            if old != new:
                raise ValueError("既存のテクスチャまたは材質レコードが変化しました")


def mesh_record(name, xyz, normals, uv, faces, material, *, shadows=True):
    pos = xyz @ kn5.C.T
    nrm = normals @ kn5.C.T
    uv_ac = uv * [1., -1.] + [0., 1.]
    tangent = kn5._tangents(pos, uv_ac, nrm, faces)
    record = kn5._Out()
    kn5._write_mesh(record, name, pos, nrm, uv_ac, tangent, faces, material, True, cast_shadows=shadows)
    return record.b.getvalue()

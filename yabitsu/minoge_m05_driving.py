"""Update only the Y translation of local start, pit and timing nodes."""
import struct

import numpy as np
import shapely

from . import kn5_patch
from .acobjects import DUMMY_Z_OFFSET
from .kominoge_stage import patch


DUMMIES = ("AC_START", "AC_HOTLAP_START", "AC_PIT", "AC_OPEN", "AC_TIME")


def with_height(payload, elevation):
    # The last 64 bytes of a KN5 base node are a row-major 4×4 matrix.
    # Axis 1 of row 4 is vertical in AC coordinates.
    return payload[:-12] + struct.pack("<f", elevation) + payload[-8:]


def positions(flat):
    return {key: np.frombuffer(flat.raw(node)[-16:], "<f4")[:3].astype(float)
            for key, node in flat.nodes.items() if key.startswith(DUMMIES) and not node.sphere}


def update_driving(source, out, layouts, ground):
    reports = {}
    if len(layouts) != 12:
        raise ValueError(f"12レイアウトを期待しましたが {len(layouts)} 件です")
    for ini in layouts:
        name = ini.stem.removeprefix("models_")
        filename = f"{name}_objects.kn5"
        for path in (ini.name, f"{name}/ai/fast_lane.ai", f"{name}/data/cameras.ini"):
            if (source / path).read_bytes() != (out / path).read_bytes():
                raise ValueError(f"モデル一覧・走行ライン・カメラが変化しました: {path}")

        def edits_for(flat):
            edits, report = {}, {}
            for key, (x, z, neg_y) in positions(flat).items():
                xy = np.array([[x, -neg_y]])
                if not shapely.contains_xy(ground.layout.scope, x, -neg_y):
                    continue
                gate = key.startswith(("AC_OPEN", "AC_TIME"))
                if gate:
                    station, _ = ground.layout.coordinates(xy)
                    # Both ends of a timing line use the carriageway elevation
                    # at its center. The ends can intentionally overhang a wall.
                    floor = ground.road_z(ground.layout.at(station))[0]
                else:
                    floor = ground.z(xy)[0]
                if not np.isfinite(floor):
                    raise ValueError(f"{filename}/{key}: 接地面がありません")
                target = float(np.float32(floor + DUMMY_Z_OFFSET))
                if abs(target - z) > .003:
                    edits[key] = with_height(flat.raw(flat.nodes[key]), target)
                report[key] = {"east_m": x, "north_m": -neg_y,
                               "before_m": z, "after_m": target if key in edits else z,
                               "surface_m": float(floor),
                               "surface_reference": "車道中央" if gate else "接地地点"}
            return edits, {"in_scope": report, "unchanged_other_dummies": len(positions(flat)) - len(report)}

        report = patch(source / filename, out / filename, edits_for)
        with kn5_patch.open_flat(source / filename) as before, kn5_patch.open_flat(out / filename) as after:
            for key, row in report["in_scope"].items():
                old, new = (flat.raw(flat.nodes[key]) for flat in (before, after))
                if old[:-12] != new[:-12] or old[-8:] != new[-8:]:
                    raise ValueError(f"{filename}/{key}: 高さ以外が変わりました")
                observed = struct.unpack("<f", new[-12:-8])[0]
                row["clearance_after_offset_m"] = observed - DUMMY_Z_OFFSET - row["surface_m"]
                if abs(row["clearance_after_offset_m"]) > .0031:
                    raise ValueError(f"{filename}/{key}: 接地値が一致しません")
        reports[name] = {"file": filename, **report, "model_ai_camera_same_bytes": True}
    return reports

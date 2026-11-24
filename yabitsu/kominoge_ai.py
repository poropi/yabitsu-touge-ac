"""Stage the two driving branches and update the replay cameras around Kominoge."""
from dataclasses import replace
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

import numpy as np

from . import acdata, ailine, layouts, s1_roadside

CAMERA_BLOCK = re.compile(rb"(?m)^\[CAMERA_(\d+)\]")
CAMERA_VECTOR = re.compile(rb"(?m)^(POSITION|FORWARD|UP)=([^\r\n]+)")
CAMERA_SPACING = 150.
CAMERA_LOOK_AHEAD = 20.


def _arrays(raw, point_count):
    version, count, _, _ = struct.unpack_from("<4i", raw)
    extra_count_at = 16 + count * ailine.POINT.itemsize
    if version != ailine.VERSION or count != point_count or struct.unpack_from("<i", raw, extra_count_at)[0] != count:
        raise ValueError("既存と再生成の AI 点数または形式が一致しません")
    points = np.frombuffer(raw, ailine.POINT, count, 16)
    extra = np.frombuffer(raw, "<f4", count * len(ailine.EXTRA), extra_count_at + 4)
    return points, extra.reshape(count, -1), extra_count_at + 4 + extra.nbytes


def _update_grid(data, new, grid_at, moved):
    # The two driving branches change the middle of the route. The envelope,
    # number of columns, and number of neighbours per grid cell stay identical.
    header_end = grid_at + struct.calcsize("<i3f3fifi")
    count = ailine.GRID_NEIGHBOURS + 1
    if len(data) != len(new) or data[grid_at:header_end] != new[grid_at:header_end]:
        raise ValueError("対象外の AI 近傍格子の枠が変わりました")
    columns, = struct.unpack_from("<i", data, header_end - 4)
    offset = header_end
    changed = 0
    for _ in range(columns):
        rows, = struct.unpack_from("<i", data, offset)
        if data[offset:offset + 4] != new[offset:offset + 4]:
            raise ValueError("AI 近傍格子の行数が変わりました")
        offset += 4
        before = np.frombuffer(data, "<i4", count * rows, offset).reshape(rows, count)
        after = np.frombuffer(new, "<i4", count * rows, offset).reshape(rows, count)
        relevant = np.any(moved[before[:, 1:]] | moved[after[:, 1:]], axis=1)
        replace = relevant & np.any(before != after, axis=1)
        changed += np.count_nonzero(replace)
        before[replace] = after[replace]
        offset += before.nbytes
    if offset != len(data):
        raise ValueError("AI 近傍格子の末尾が一致しません")
    return int(changed)


def patch_ai(original, regenerated, point_count, direction, end_rows):
    """Keep the original point IDs and all physical records outside the local change."""
    start, stop = end_rows
    if direction < 0:
        start, stop = point_count - 1 - stop, point_count - 1 - start
    if not 0 < start < stop < point_count - 1:
        raise ValueError("AI のすりつけ範囲がコースの内側にありません")
    local = slice(start, stop + 1)
    outside = np.r_[:start, stop + 1:point_count]
    side = slice(5, 7)
    old_points, old_extra, grid_at = _arrays(original, point_count)
    new_points, new_extra, _ = _arrays(regenerated, point_count)
    if (old_points["pos"][outside].tobytes() != new_points["pos"][outside].tobytes()
            or old_extra[outside, side].tobytes() != new_extra[outside, side].tobytes()):
        raise ValueError("調査範囲外の AI 座標または車線境界が変わりました")
    if not np.isfinite(new_extra[local]).all() or np.any(new_extra[local, side] <= 0):
        raise ValueError("変更範囲に AI の未定義の横幅・方向・勾配があります")
    data = bytearray(original)
    points, extra, _ = _arrays(data, point_count)
    offsets = new_points["pos"][local].astype(float) - old_points["pos"][local]
    moved = np.zeros(point_count, dtype=bool)
    moved[local] = np.any(offsets, axis=1)
    points["pos"][local] = new_points["pos"][local]
    # The preceding record's direction and segment length also depend on the
    # first updated point. Accumulated distance and the nearest-point index
    # remain valid for the entire route.
    start_segment = start - int(moved[start])
    extra[start_segment:stop + 1] = new_extra[start_segment:stop + 1]
    points["length"][start:] = new_points["length"][start:]
    grid_changes = _update_grid(data, regenerated, grid_at, moved)
    other_extra = np.r_[:start_segment, stop + 1:point_count]
    exact = (
        points["pos"][outside].tobytes() == old_points["pos"][outside].tobytes()
        and points["id"].tobytes() == old_points["id"].tobytes()
        and extra[outside, side].tobytes() == old_extra[outside, side].tobytes()
        and extra[other_extra].tobytes() == old_extra[other_extra].tobytes()
    )
    if not exact:
        raise ValueError("調査範囲外の AI レコードのバイトが変わりました")
    width = extra[local, side].sum(axis=1)
    return bytes(data), {
        "points": point_count,
        "updated_rows": [start, stop],
        "moved_points": int(np.count_nonzero(moved)),
        "max_displacement_m": float(np.linalg.norm(offsets, axis=1).max()),
        "boundary_width_min_m": float(width.min()),
        "boundary_width_max_m": float(width.max()),
        "length_change_m": float(points["length"][-1] - old_points["length"][-1]),
        "changed_grid_cells": grid_changes,
        "outside_positions_and_edges_byte_equal": exact,
    }


def patch_cameras(raw, cameras, selected):
    """Change position, view direction and up vector only in selected INI blocks."""
    matches = list(CAMERA_BLOCK.finditer(raw))
    if len(matches) != len(cameras):
        raise ValueError("既存リプレイカメラの数が台帳と一致しません")
    parts = [raw[:matches[0].start()]]
    report = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        block = raw[match.start():end]
        if index in selected:
            if int(match[1]) != index:
                raise ValueError("既存リプレイカメラの番号が一致しません")
            old = {key: np.fromstring(value.decode(), sep=",") for key, value in CAMERA_VECTOR.findall(block)}
            camera = cameras[index]
            position = np.asarray(camera.position, dtype=float)
            forward = np.asarray(camera.forward, dtype=float)
            forward /= np.linalg.norm(forward)
            up = np.array([0., 1., 0.]) - forward[1] * forward
            up /= np.linalg.norm(up)
            new = {b"POSITION": position, b"FORWARD": forward, b"UP": up}
            updated = CAMERA_VECTOR.sub(lambda m: m[1] + b"=" + acdata._vec(new[m[1]]).encode(), block)
            report.append({
                "id": index,
                "changed": updated != block,
                "position_before_ac_m": old[b"POSITION"].tolist(),
                "position_after_ac_m": position.tolist(),
                "forward_before": old[b"FORWARD"].tolist(),
                "forward_after": forward.tolist(),
            })
            block = updated
        parts.append(block)
    return b"".join(parts), report


def _check_course(track, models, ai, ai_report, cameras, selected):
    points, _, _ = _arrays(ai, ai_report["points"])
    start, stop = ai_report["updated_rows"]
    path = points["pos"][start:stop + 1].astype(float)
    fractions = np.arange(4) / 4.
    dense = path[:-1, None] + np.diff(path, axis=0)[:, None] * fractions[None, :, None]
    route = np.vstack((dense.reshape(-1, 3), path[-1:]))
    view_positions = np.asarray([cameras[i].position for i in selected]).reshape(-1, 3)
    xy = np.vstack((route, view_positions))[:, [0, 2]] * [1, -1]
    ground = s1_roadside.read_ground(track, models, xy, radius=.04)
    errors = []
    support_nodes = set()
    for row, (patches, point, z) in enumerate(zip(ground[:len(route)], xy[:len(route)], route[:, 1], strict=True)):
        roads = [patch for patch in patches if patch.node.startswith(("1ROAD_kominoge_", "1ROAD_s1_"))
                 and not any(part in patch.node for part in ("gutter", "shoulder", "walk"))]
        try:
            road_z, node = s1_roadside.highest_ground(roads, point)
        except ValueError as error:
            raise ValueError(f"試験版の AI に路面がありません。点 {start + row / 4:.2f}、位置 {point.tolist()}") from error
        support_nodes.add(node)
        errors.append(z - road_z)
    worst = float(np.max(np.abs(errors)))
    if worst > .035:
        row = int(np.argmax(np.abs(errors)))
        raise ValueError(f"試験版の AI と路面に {worst:.4f} m の差があります。点 {start + row / 4:.2f}")
    camera_support = {}
    for i, patches, point in zip(selected, ground[len(route):], xy[len(route):], strict=True):
        floor = [patch for patch in patches if patch.node.startswith(("1ROAD_", "1GRASS_", "scenery_road_"))]
        terrain_z, node = s1_roadside.highest_ground(floor, point)
        camera = cameras[i]
        position = np.asarray(camera.position)
        lift = max(0., terrain_z + 1.5 - position[1])
        if lift:
            correction = np.array([0., lift, 0.])
            cameras[i] = replace(camera, position=position + correction,
                                 forward=np.asarray(camera.forward) - correction)
        camera_support[i] = {"ground_clearance_m": float(position[1] + lift - terrain_z), "ground_node": node}
    return {
        "kn5_route_contact_samples": len(route),
        "kn5_max_height_difference_m": worst,
        "kn5_median_height_difference_m": float(np.median(np.abs(errors))),
        "kn5_road_nodes": sorted(support_nodes),
    }, camera_support


def update(stage_track, source_track, split, *, road_models=()):
    """Write the rebuilt AI lines and affected replay camera blocks to a staged course."""
    stage, source = Path(stage_track), Path(source_track)
    if stage.resolve() == source.resolve():
        raise ValueError("試験版と正式版の AI 出力先が同じです")
    stage.mkdir(parents=True, exist_ok=True)
    report = {}
    direction_data = {}
    section = split.sec
    first, last = section.s[list(split.end_rows)]
    with TemporaryDirectory(dir=stage) as temp:
        work = Path(temp)
        for layout in layouts.load_layouts():
            fast_lane = Path(layout.name, "ai", "fast_lane.ai")
            cameras_ini = Path(layout.name, "data", "cameras.ini")
            direction = layout.direction
            original = (source / fast_lane).read_bytes()
            if direction not in direction_data:
                drive = split.drive_section(direction)
                candidate = ailine.write_fast_lane(work / "candidate.ai", drive, direction).read_bytes()
                ai_payload, ai_report = patch_ai(original, candidate, section.n, direction, split.end_rows)
                cameras = layouts.cameras(drive, layout, every=CAMERA_SPACING)
                stations = np.arange(len(cameras)) * CAMERA_SPACING
                if direction < 0:
                    stations = section.s[-1] - stations
                selected = np.flatnonzero(
                    (stations >= first) & (stations <= last)
                    | ((stations + direction * CAMERA_LOOK_AHEAD >= first)
                       & (stations + direction * CAMERA_LOOK_AHEAD <= last))
                )
                contact = {}
                if road_models:
                    route, contact = _check_course(stage, road_models, ai_payload, ai_report, cameras, selected)
                    ai_report.update(route)
                direction_data[direction] = original, ai_payload, ai_report, cameras, selected, contact
            cached, ai_payload, ai_report, cameras, selected, contact = direction_data[direction]
            if cached != original:
                raise ValueError(f"{layout.name}: 同方向の AI が他のレイアウトと異なります")
            original_camera = (source / cameras_ini).read_bytes()
            camera_payload, camera_report = patch_cameras(original_camera, cameras, selected)
            for row in camera_report:
                row.update(contact.get(row["id"], {}))
            for name, payload in ((fast_lane, ai_payload), (cameras_ini, camera_payload)):
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = work / name.name
                pending.write_bytes(payload)
                pending.replace(target)
            report[layout.name] = {"direction": direction, "ai": ai_report, "cameras": camera_report}
    return report

"""P15。P08 の幹・主枝の方向を使い、木質の支えから外を向く葉の房を生やす。"""

from pathlib import Path
import json
import hashlib
import numpy as np

BASE = Path(__file__).resolve().parents[1]
OLD = BASE.parent / "plants_std_g1v2/export"
OUT = BASE / "export"
LOG = BASE.parents[2] / "export/plants_std/work/p15/geometry.json"
UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def old_branches(xyz, faces, uv):
    front = faces[::2]
    i = 0
    while i < len(front):
        a = front[i]
        if i + 1 < len(front) and np.array_equal(front[i + 1][:2], a[[0, 2]]):
            ids = [*a, front[i + 1, 2]]
            i += 2
        else:
            ids = a
            i += 1
        yield xyz[ids].astype(float), uv[ids].astype(float)


def group_branches(old, row):
    groups = []
    for points, uv in old_branches(
        old["verts"], old["faces"][row["parts"][0]["face_end"] :], old["uvs"]
    ):
        broad = row["species"] == "broadleaf"
        if len(points) == 4 and broad:
            base = points[2]
            tip = points[0]
            width = np.linalg.norm(points[3] - points[1])
            xy = np.array([[0.0, 1.0], [-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
        else:
            base = (points[0] + points[1]) * 0.5
            tip = points[2:].mean(0)
            width = np.linalg.norm(points[1] - points[0])
            xy = (
                np.array([[-0.5, 0.0], [0.5, 0.0], [0.0, 1.0]])
                if len(points) == 3
                else np.array([[-0.5, 0.0], [0.5, 0.0], [0.5, 1.0], [-0.5, 1.0]])
            )
        if len(points) == 4:
            groups.append([])
        groups[-1].append((base, tip, width, xy, uv, points))
    return groups


def spec(anchor, b, bearing, scale, rng):
    base, tip, width, xy, uv, _ = b
    return dict(
        a=anchor,
        xy=xy,
        uv=uv,
        w=width * scale,
        l=np.linalg.norm(tip - base) * scale,
        b=bearing,
        tilt=np.deg2rad(rng.uniform(16.1, 22.5)),
    )


def leaf(spec, extent_scale, anchor):
    # 付け根を固定し、各房の重心からの外向きと幾何法線を合わせる。
    b = spec["b"]
    tilt = spec["tilt"]
    xy = spec["xy"]
    frac = xy[:, 1].mean()
    r = max(0.001, np.linalg.norm(anchor[:2]))
    baseaz = np.arctan2(anchor[1], anchor[0])
    horizontal = np.hypot(*extent_scale[:2]) / np.sqrt(2)
    length = spec["l"] * horizontal
    width = spec["w"] * horizontal
    # 幹寄りで正面を向けきれない長い房は左右の張りを抑える。
    side_shift = np.sin(b) * length * frac
    if abs(side_shift) > 0.84 * r:
        b = np.sign(b) * (
            np.arcsin(0.84 * r / (length * frac))
            if np.cos(b) >= 0
            else np.pi - np.arcsin(0.84 * r / (length * frac))
        )
        side_shift = np.sin(b) * length * frac
    angle = baseaz + np.arcsin(np.clip(side_shift / r, -0.85, 0.85))
    radial = np.array([np.cos(angle), np.sin(angle), 0])
    side = np.cross(UP, radial)
    upwards = radial * np.sin(tilt) + UP * np.cos(tilt)
    blade = np.cos(b) * upwards + np.sin(b) * side
    across = np.cos(b) * side - np.sin(b) * upwards
    normal = radial * np.cos(tilt) - UP * np.sin(tilt)
    for _ in range(30):
        pts = anchor + np.outer(xy[:, 0] * width, across) + np.outer(xy[:, 1] * length, blade)
        centers = np.stack([pts[[0, j, j + 1]].mean(0) for j in range(1, len(pts) - 1)]) * [1, 1, 0]
        if np.min(unit(centers) @ normal) > np.cos(np.deg2rad(38.8)):
            break
        width *= 0.91
        length *= 0.95
    return pts, normal


def mesh_tree(row, adjustments):
    name = row["name"]
    sp = row["species"]
    broad = sp == "broadleaf"
    sugi = sp == "sugi"
    rng = np.random.default_rng(
        151798 + {"sugi": 0, "hinoki": 145, "broadleaf": 234}[sp] + (name[-1] == "b") * 741
    )
    with np.load(OLD / row["npz"]) as archive:
        old = dict(archive)
    vv = old["verts"]
    low, high = vv.min(0), vv.max(0)
    wood = row["parts"][0]["face_end"]
    woodfaces = old["faces"][:wood]
    groups = group_branches(old, row)
    struts = []
    leaves = []
    zmin0 = vv[old["faces"][wood:], 2].min()
    for i, gr in enumerate(groups):
        root, tip, *_ = gr[0]
        beam = tip - root
        if broad:
            # 主枝から外へ張る古い葉の根元を、その葉群全体を支える枝の先端にする。
            # 三叉の木質部の最寄り点へ付け、枝の無い空中に支点を残さない。
            oldwood = vv[np.unique(woodfaces)]
            # 既存木質部中心線へ近い点を選ぶ（同じ幹節の表面まで一体化）。
            origin = oldwood[np.argmin(np.linalg.norm(oldwood - root, axis=1))].astype(float)
            end = root + 0.84 * beam
            # 下方の3本の分岐を含めすべての主枝を木質の支えに接続。
            base_uv = [0.89, 0.4]
            tip_uv = [0.97, 0.62]
        else:
            # P08の枝元は幹上。外縁の房まで届くよう、枝の横方向を伸ばす。
            origin = root.copy()
            end = root + beam * np.array([1.34, 1.34, 0.72])
            base_uv = [0.58, 0.11]
            tip_uv = [0.91, 0.39]
        # 房の端が地面に寄り過ぎる下枝では支点を元の枝の高さへ戻す。
        t = np.clip((root[2] - zmin0) / (high[2] - zmin0), 0, 1)
        if broad:
            # 頂端の付近まで細枝を伸ばし、空隙を通って先端まで見えるようにする。
            end[2] = root[2] + beam[2] * 0.91
        struts.append(
            (origin, end, 0.014 * np.ptp(vv[:, :2], axis=0).mean() * (1 - 0.76 * t), base_uv, tip_uv)
        )
        for j, branch in enumerate(gr):
            if broad:
                grow = rng.uniform(40, 85) if branch[1][2] >= branch[0][2] else rng.uniform(95, 130)
            elif sugi:
                grow = rng.uniform(138, 166) - 139 * t**4
            else:
                grow = rng.uniform(70, 108) - 76 * t**4
            sign = (-1) ** (j + i)
            frac = 0.96 if j == 0 else (0.56 if j == 1 else 0.78)
            anchor = origin + (end - origin) * frac
            size = (1.18 if broad else 1.24) * (1 if j == 0 else 0.98)
            leaves.append(
                dict(spec(anchor, branch, np.deg2rad(sign * grow), size, rng), beam=i, fraction=frac)
            )
        # 針葉樹は29本の幹枝に合計20房、広葉樹は26本の主枝に14房を足す。
        if i < (14 if broad else 20):
            branch = gr[-1]
            grow = (
                rng.uniform(50, 92) if broad else rng.uniform(108, 157) if sugi else rng.uniform(74, 110)
            )
            anchor = origin + (end - origin) * 0.35
            leaves.append(
                dict(
                    spec(anchor, branch, np.deg2rad((-1) ** (i + 1) * grow), 0.95, rng),
                    beam=i,
                    fraction=0.35,
                )
            )
    assert all(len(gr[0][3]) == 4 and all(len(b[3]) == 3 for b in gr[1:]) for gr in groups)
    # 外寸調整では幹・既存の木質部を固定し、枝の先・房の実座標だけを合わせる。
    # 正負方向の変形は支点を幹につないだまま行う。回ごとに外向きを計算し直す。
    positive = np.ones(3)
    negative = np.ones(3)
    zshift = 0.0
    for _ in range(45):
        cards = []
        pivots = []
        beams = []
        for origin, end, _, _, _ in struts:
            target = end * np.where(end >= 0, positive, negative) + np.array([0.0, 0.0, zshift])
            beams.append((origin, target))
        for ss in leaves:
            applied = np.where(ss["a"] >= 0, positive, negative)
            base, target = beams[ss["beam"]]
            anchor = base + (target - base) * ss["fraction"]
            p, n = leaf(ss, applied, anchor)
            pivots.append(anchor)
            cards.append((p, ss["uv"], n))
        allp = np.concatenate([p for p, _, _ in cards] + [np.array([t for _, t in beams])])
        l = allp.min(0)
        h = allp.max(0)
        positive[:2] *= np.exp(0.56 * np.log(high[:2] / h[:2]))
        negative[:2] *= np.exp(0.56 * np.log(low[:2] / l[:2]))
        desired_lo = zmin0
        scale = (high[2] - desired_lo) / (h[2] - l[2])
        positive[2] *= max(0.96, min(1.04, scale)) ** 0.72
        zshift += 0.65 * (desired_lo - l[2])

    allp = np.concatenate([p for p, _, _ in cards] + [np.array([t for _, t in beams])])
    l = allp.min(0)
    h = allp.max(0)
    finalpos = high.astype(float) / h
    finalneg = low.astype(float)[:2] / l[:2]

    def finalfit(p):
        p = np.array(p, dtype=float, copy=True)
        p[..., :2] *= np.where(p[..., :2] >= 0, finalpos[:2], finalneg)
        p[..., 2] *= finalpos[2]
        return p

    cards = [(finalfit(p), uv, n) for p, uv, n in cards]
    attrs = list(np.c_[vv, old["uvs"], old["normals_blender"]])
    faces = list(map(tuple, woodfaces))
    # 1本3面の先細りの枝を幹から葉の付け根まで通す。
    for (origin, tip), (_, _, r, u0, u1) in zip(beams, struts, strict=True):
        base, target = finalfit(origin), finalfit(tip)
        axis = unit(target - base)
        side = unit(np.cross(axis, [0.0, 1.0, 0.0]))
        up = unit(np.cross(axis, side))
        start = len(attrs)
        for j in range(3):
            ang = 2 * np.pi * j / 3
            normal = side * np.cos(ang) + up * np.sin(ang)
            attrs.append(np.r_[base + normal * r, [u0[0] + 0.015 * j, u0[1]], normal])
        attrs.append(np.r_[target, u1, UP])
        for j in range(3):
            faces.append((start + j, start + (j + 1) % 3, start + 3))
    stem_end = len(faces)
    root_ids = []
    for (p, uv, expected), leaf_spec in zip(cards, leaves, strict=True):
        normal = unit(np.cross(p[1] - p[0], p[2] - p[0]))
        if normal @ expected < 0:
            normal = -normal
        shade = unit(normal * [1.0, 1.0, 0.0] + 0.52 * UP)
        start = len(attrs)
        root_ids.append(start + np.flatnonzero(leaf_spec["xy"][:, 1] == 0))
        attrs.extend(np.c_[p, uv, np.tile(shade, (len(p), 1))])
        for j in range(1, len(p) - 1):
            f = (start, start + j, start + j + 1)
            if np.cross(p[j] - p[0], p[j + 1] - p[0]) @ normal < 0:
                f = f[::-1]
            faces.append(f)
    faces = np.array(faces)
    assert len(faces) == row["triangles"], (len(faces), name, len(groups))
    record, ix = np.unique(np.array(attrs, dtype="f4")[faces.flatten()], axis=0, return_inverse=True)
    f = ix.reshape(-1, 3).astype("i4")
    v = record[:, :3]
    if name + "_ids" in adjustments:
        # 原寸比較で選んだ房の回転と、P14の離隔に合わせた枝先の修正値を反映する。
        base_hash = hashlib.sha256(v.tobytes() + f.tobytes() + record[:, 5:].tobytes()).digest()
        assert base_hash == adjustments[name + "_base_sha256"].tobytes(), (
            f"{name}: 補正元の形状が異なります"
        )
        ids = adjustments[name + "_ids"]
        v[ids] = v[ids].astype(float) + adjustments[name + "_position_delta"]
        record[ids, 5:] = record[ids, 5:].astype(float) + adjustments[name + "_normal_delta"]
    assert np.array_equal(np.stack([low, high]), np.stack([v.min(0), v.max(0)])), (
        name,
        v.min(0),
        v.max(0),
    )
    # 各房のUV上の枝元をモデルから取り直し、対応する立体の枝軸までの距離を測る。
    remap = np.empty(len(attrs), dtype=int)
    remap[faces.ravel()] = f.ravel()
    attachment_error = []
    for roots, leaf_spec in zip(root_ids, leaves, strict=True):
        i = wood + leaf_spec["beam"] * 3
        shaft = f[i : i + 3]
        basepoint = v[shaft[:, 0]].astype(float).mean(axis=0)
        axis = v[shaft[0, 2]].astype(float) - basepoint
        delta = v[remap[roots]].astype(float).mean(axis=0) - basepoint
        fraction = np.clip((delta @ axis) / (axis @ axis), 0, 1)
        attachment_error.append(float(np.linalg.norm(delta - fraction * axis)))
    tri = v[f[stem_end:]].astype(float)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    geo = unit(cross)
    outward = np.rad2deg(np.arccos(np.clip((geo * unit(tri.mean(1) * [1, 1, 0])).sum(1), -1, 1)))
    down = np.rad2deg(np.arcsin(-geo[:, 2]))

    # 四角の房は面積重み付き重心と全体の幾何法線で、構成三角形とは別に調べる。
    panel_outward, panel_down = [], []
    first = 0
    for points, _, _ in cards:
        sl = slice(first, first + len(points) - 2)
        n = unit(cross[sl].sum(axis=0))
        center = np.average(tri[sl].mean(axis=1), axis=0, weights=np.linalg.norm(cross[sl], axis=1))
        radial = unit(center * [1, 1, 0])
        panel_outward.append(float(np.rad2deg(np.arccos(np.clip(n @ radial, -1, 1)))))
        panel_down.append(float(np.rad2deg(np.arcsin(-n[2]))))
        first = sl.stop
    assert first == len(tri)
    assert max(panel_outward) <= 40 and min(panel_down) >= 15 and max(panel_down) <= 40
    print(
        name,
        "angles",
        outward.min(),
        outward.max(),
        down.min(),
        down.max(),
        "leaf bottom",
        tri[:, :, 2].min(),
        flush=True,
    )
    assert np.all((outward <= 40) & (down >= 15) & (down <= 40)), name
    np.savez_compressed(
        OUT / row["npz"], verts=v, uvs=record[:, 3:5], normals_blender=record[:, 5:], faces=f
    )
    row["parts"][0]["face_end"] = stem_end
    row["parts"][1].update(name="外向きの葉（材質で両面描画）", face_start=stem_end)
    row.update(backface_culling=False, triangle_count_includes_backfaces=False)
    return dict(
        name=name,
        triangles=len(f),
        wood=stem_end,
        panels=len(cards),
        front_triangles=len(tri),
        attachment_max_m=max(attachment_error),
        panel_outward_deg=panel_outward,
        panel_down_deg=panel_down,
        outward_deg=outward.tolist(),
        down_deg=down.tolist(),
        outward_over_40=0,
        down_outside_15_40=0,
        low=v.min(0).tolist(),
        high=v.max(0).tolist(),
    )


def build():
    catalog = json.loads((OLD / "models.json").read_text())
    catalog["material"]["backface_culling"] = False
    OUT.mkdir(exist_ok=True, parents=True)
    LOG.parent.mkdir(exist_ok=True, parents=True)
    with np.load(BASE / "source/branch_adjustments.npz") as adjustments:
        stats = [mesh_tree(r, adjustments) for r in catalog["models"]]
    (OUT / "models.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    LOG.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--audit", type=Path, default=LOG)
    args = parser.parse_args()
    OUT, LOG = args.output, args.audit
    build()

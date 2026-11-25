"""橋・道路設備・製材所の部品を移動して、材質別にゲーム用へまとめる。"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import MultiPoint

from . import geo, kn5, dress_parts
from .kitahara_k02_infra import contact_result, _utility_base
from .kitahara_k02_scene import START
from .kitahara_k04_ground import base_points
from .kitahara_k04_layout import GROUP, rigid_transform, fit_height

FENCES = {
    "rail_entry_left": "approach_left_beam",
    "rail_after_first_left": "first_north_left_beam",
    "rail_after_first_right": "first_north_right_beam",
    "rail_after_first_fence": "first_north_right_bars",
    "rail_before_second_left": "second_south_left_beam",
    "rail_notch_left": "left_wall_access_beam",
    "rail_after_second_right": "second_north_right_beam_south",
    "rail_after_second_fence": "second_north_right_bars",
    "rail_before_yard_right": "second_north_right_beam_north",
    "rail_before_yard_fence": "second_north_right_bars",
    "rail_junction_left": "junction_left_beam",
    "rail_junction_right": "junction_right_beam",
    "mount_mesh_south": "approach_right_mesh",
    "mount_mesh_north": "first_north_right_white",
}
BRIDGES = {
    "mount_l_bridge": ("yamanokami", 1, 3.97),
    "mount_r_bridge": ("yamanokami", -1, 4.87),
    "bear_l_bridge": ("kumano", 1, 4.08),
    "bear_r_bridge": ("kumano", -1, 4.24),
    "bear_r_bridge_outer": ("kumano_sidewalk", -1, 6.44),
}
EXTRA = {
    "rail_mountain_right": ("rail_entry_left", 29503.8, 29515.45, -3.92),
    "rail_kumano_inlet": ("rail_after_first_fence", 29662.5, 29667.2, -5.02),
}
STRIPE = ("網", "herb", "葉", "light", "草", "gn_")
PLACE_NEAR_EDGE = {
    "cone_first_in": (None, 3.78), "cone_first_out": (None, 3.78),
    "cone_jct": (None, 3.98), "cone_yard": (29824.0, -4.18),
    "sign_left40": (None, 3.93), "sign_leftwinding": (None, 4.11),
    "sign_right40": (29613.7, -4.20), "sign_rightbend": (None, -4.77),
    "sign_laterwinding": (None, -4.92), "drum_sign_b": (29825.72, -4.98),
    "sign_lamp_curve": (None, 4.09),
    "sign_lamp_bridge": (29665.75, -4.71), "sign_uturn_w": (None, 4.10),
    "sign_width_w": (None, 4.10), "sign_utility_w": (None, 4.10),
}
BRIDGE_DECKS = ("歩道の段", "地覆", "側道橋の歩道舗装")


def move(parts, before, after, angle=0.):
    result = []
    for row, v, f in parts:
        copy = v.copy()
        copy[:, :3] = rigid_transform(v[:, :3], before, after, angle)
        copy[:, 5:8] = rigid_transform(v[:, 5:8], 0, 0, angle)
        result.append((row, copy, f))
    return result


def focus_xy(parts):
    foot = base_points(parts)
    return (foot[:, :2].min(0) + foot[:, :2].max(0)) * .5


def rail_segments(layout, ground, parts, ident, start=None, end=None, lateral=None):
    reference = layout.alignment["fences"][FENCES[ident]] if ident in FENCES else None
    if start is None:
        start, end = reference["s_m"]
        lateral = reference["offset_m"]
        if ident == "rail_after_second_fence":
            end = 29782.1
        if ident == "rail_before_yard_fence":
            start = 29782.1
        lateral = np.clip(lateral, -4.96, 5.0)
    all_points = np.concatenate([v[:, :3] for _, v, _ in parts])
    station, _ = layout.coordinates(all_points[:, :2])
    s_from, s_to = np.quantile(station, [.005, .995])
    mid = (start + end) / 2
    shift = mid - (s_from + s_to) / 2
    # Refit each manufactured length and each terminal as a rigid piece.
    # This preserves the section and prevents the curved road being cut by a chord.
    meshes = defaultdict(list)
    for row, v, f in parts:
        meshes[row["name"]].append((row, v, f))
    result, contacts = [], []
    steel = [(n, m) for n, m in meshes.items() if n.startswith("steel_vertical")]
    repeated = []
    if steel:
        stock = steel[len(steel)//2][1]
        points = np.concatenate([v[:, :2] for _,v,_ in stock])
        svd = np.linalg.svd(points-points.mean(0), full_matrices=False)[2]
        length = np.ptp(points @ svd[0])
        count = max(1, int(np.ceil((end-start)/length)))
        positions = np.linspace(start+length*.5, end-length*.5, count)
        repeated = [(f"steel_vertical_{i}", stock, pos) for i,pos in enumerate(positions)]
        meshes = {n:m for n,m in meshes.items() if not n.startswith("steel_vertical")}
    for name, mesh, fixed in [*((n,m,None) for n,m in meshes.items()), *repeated]:
        foot = base_points(mesh, .006)
        all_xyz = np.concatenate([v[:, :3] for _, v, _ in mesh])
        cxy = foot[:, :2].mean(0)
        st, off = [float(q[0]) for q in layout.coordinates(cxy)]
        center = np.clip(st+shift, start, end) if fixed is None else fixed
        if name.startswith("細い") and "mount_mesh" in ident:
            center = mid
        transverse = lateral
        if ident == "mount_mesh_south":
            transverse = -4.61
        elif ident == "mount_mesh_north":
            transverse = -4.45
        if ident in ("rail_mountain_right","rail_kumano_inlet"):
            transverse = lateral
        if ident == "rail_junction_right":
            transverse = -4.22
        target = layout.at(center, transverse)[0]
        start_dir = layout.at(st + .4)[0] - layout.at(st - .4)[0]
        end_dir = layout.at(center + .4)[0] - layout.at(center - .4)[0]
        angle = np.arctan2(end_dir[1], end_dir[0]) - np.arctan2(start_dir[1], start_dir[0])
        if fixed is not None:
            basis = svd[0] * (1 if svd[0] @ start_dir > 0 else -1)
            midpoint = (all_xyz[:,:2] @ basis).mean()
            cxy = all_xyz[:,:2].mean(0) + basis * ((points @ basis).min() + length*.5-midpoint)
            angle = np.arctan2(end_dir[1], end_dir[0])-np.arctan2(basis[1],basis[0])
        fit = move(mesh, [*cxy, 0.], [*target, 0.], angle)
        feet = base_points(fit, .006)
        sample = ground.sample(*feet[:, :2].T)
        lo = np.min(feet[:, 2])
        if any(w in name for w in ("網", "横桟", "骨組", "反射")):
            # Parts above the foot maintain their manufactured relative height.
            early = np.asarray([v[:,2].min() for _,v,_ in parts]).min()
            original_deck = float(layout.z(layout.at(st))[0]) + (early - float(layout.z(layout.at(mid-shift))[0]))
            rim = ground.original.edge_z(np.array([center]), -1 if transverse < 0 else 1)[0]
            deck = rim + (.11 if transverse < -4 else -.03)
            dz = deck - original_deck
        else:
            dz, error = fit_height(feet[:,2], sample)
            if np.ptp(error) > .143:
                shift_candidates = np.array([0., -.10, .10, -.2,.2,-.3,.3,-.45,.45])
                _, normals = layout.road.frame(np.array([center]))
                delta = shift_candidates[:,None]*normals[0]
                foot_xy = feet[None,:,:2]+delta[:,None,:]
                z = ground.sample(*foot_xy.reshape(-1,2).T).reshape(foot_xy.shape[:2])
                height_range = np.ptp(z-feet[:,2],axis=1)
                idx = np.flatnonzero(height_range <= .143)
                i = idx[0] if len(idx) else int(height_range.argmin())
                if i > 0:
                    dz,_ = fit_height(feet[:,2],z[i])
                    fit = move(fit,[0.,0.,0.],[*delta[i],0.])
                    feet[:,:2] += delta[i]
            contacts.extend(np.c_[feet[:, :2], feet[:, 2] + dz])
        result.extend(move(fit, [0., 0., 0.], [0., 0., dz]))
    return result, np.asarray(contacts).reshape(-1, 3)


def fit_bridge(layout, ground, parts, ident):
    bridge, side, lat = BRIDGES[ident]
    start, end = layout.alignment["bridges"][bridge]["s_m"]
    rail = np.concatenate([v[:, :3] for r, v, _ in parts if not any(w in r["name"] for w in BRIDGE_DECKS)])
    all_points = np.concatenate([v[:, :3] for _, v, _ in parts])
    ss, _ = layout.coordinates(rail[:, :2])
    a, b = [rail[abs(ss - s) < 1.1, :2].mean(0) for s in (ss.min(), ss.max())]
    target = layout.at(np.array([start, end]), side*lat)
    v, w = b - a, np.diff(target, axis=0)[0]
    angle = np.arctan2(w[1], w[0]) - np.arctan2(v[1], v[0])
    center = (a + b)/2
    center_z = float(np.quantile(all_points[:, 2], .015))
    middle = target.mean(0)
    fitted = move(parts, [*center, center_z], [*middle, center_z], angle)
    # On the curved bridge the fixed-length railing runs as a chord. Move the
    # whole chord outward just enough for its solid parts to clear the lane.
    used = np.concatenate([p[:, :3] for r, p, _ in fitted if not any(n in r["name"] for n in BRIDGE_DECKS)])
    _, offset = layout.coordinates(used[:, :2])
    clear = 3.59 if lat < 6 else 5.20
    _, n = layout.road.frame(np.array([(start+end)/2]))
    fitted = move(fitted, [0., 0., 0.], [*(n[0] * side * max(0., clear - (offset*side).min())), 0.])
    bottom = np.concatenate([v[:, :3] for r, v, _ in fitted if "歩道の段" in r["name"] or "地覆" in r["name"]])
    floor_station = layout.coordinates(bottom[:, :2])[0]
    road = ground.original.edge_z(floor_station, side)
    feet = bottom[bottom[:, 2] - road < np.min(bottom[:, 2] - road) + .10]
    delta = (.105 if side < 0 else -.018) - np.median(bottom[:, 2] - road - .06)
    fitted = move(fitted, [0., 0., 0.], [0., 0., delta])
    feet[:, 2] += delta
    return fitted, feet


def root_fit(layout, ground, parts, ident):
    feet = base_points(parts, .018)
    xy = focus_xy(parts)
    if ident in PLACE_NEAR_EDGE:
        s, offset = PLACE_NEAR_EDGE[ident]
        s = layout.coordinates(xy)[0][0] if s is None else s
        dest = layout.at(s, offset)[0]
        parts = move(parts, [*xy, 0.], [*dest, 0.])
        feet = base_points(parts, .018)
    samples = ground.sample(*feet[:, :2].T)
    height, err = fit_height(feet[:, 2], samples)
    if np.any((err < -.10) | (err > .05)) and ident != "sign_wires":
        center = feet[:, :2].mean(0)
        station, offset = (x[0] for x in layout.coordinates(center))
        theta = np.arange(0., 2*np.pi, np.pi/8)
        offsets = np.array([.15,.30,.45,.60,.80,1.,1.30])[:,None,None] * np.c_[np.cos(theta),np.sin(theta)]
        offsets = offsets.reshape(-1,2)
        found = feet[None,:,:2] + offsets[:,None,:]
        z = ground.sample(*found.reshape(-1,2).T).reshape(found.shape[:2])
        possible = np.ptp(z - feet[:,2],axis=1) <= .143
        st, off = layout.coordinates(center + offsets)
        if station < 29896:
            possible &= (st >= START + .12) & (np.sign(off) == np.sign(offset)) & (abs(off) > 3.58)
        possible &= np.all(layout.on_or_after_start(found.reshape(-1,2)).reshape(found.shape[:2]),axis=1)
        if possible.any():
            i = np.flatnonzero(possible)[0]
            height, _ = fit_height(feet[:,2], z[i])
            parts = move(parts, [0.,0.,0.], [*offsets[i],0.])
            feet[:, :2] += offsets[i]
    # The advance width plate is bolted high on the same utility pole.
    if ident in ("sign_width_w", "sign_wires"):
        height = 0.
        feet = feet[:0]
    out = move(parts, [0., 0., 0.], [0., 0., height])
    feet[:, 2] += height
    return out, feet


def place(layout, ground, grouped, profiles):
    assembled, contacts = {}, {}
    around = {row["id"] for row in layout.assets["around"]["objects"] if row["placed"]}
    for ident, parts in grouped.items():
        if ident in profiles:
            p = profiles[ident]
            feet = np.c_[p["xy"], p["base"]]
        elif ident in BRIDGES:
            parts, feet = fit_bridge(layout, ground, parts, ident)
        elif ident in FENCES:
            parts, feet = rail_segments(layout, ground, parts, ident)
        elif ident in ("rail_r64_west", "rail_r64_east"):
            route = np.asarray(layout.alignment["junction"]["road64_curve_latlon"])
            ref = shapely.LineString(np.column_stack(geo.to_local(*route.T)))
            mapped, feet_list = [], []
            meshes = defaultdict(list)
            for row,v,f in parts:
                meshes[row["name"]].append((row,v,f))
            for mesh in meshes.values():
                point = shapely.Point(focus_xy(mesh))
                along = min(ref.length-.05, max(.05,ref.project(point)))
                on = np.array(ref.interpolate(along).coords[0])
                raw = np.asarray(point.coords[0])
                outward = raw - on
                outward /= max(np.linalg.norm(outward),.001)
                dest = on + outward*4.32
                moved, locations = root_fit(layout, ground, move(mesh,[*raw,0.],[*dest,0.]), ident)
                mapped.extend(moved)
                feet_list.extend(locations)
            parts, feet = mapped, np.asarray(feet_list).reshape(-1,3)
        elif ident == "wall_sports_net":
            parts, _ = root_fit(layout, ground, parts, ident)
            feet_list = []
            moved = []
            for item in parts:
                if "支柱" in item[0]["name"]:
                    adjusted, points = root_fit(layout, ground, [item], ident)
                    moved.extend(adjusted)
                    feet_list.extend(points)
                else:
                    moved.append(item)
            parts, feet = moved, np.asarray(feet_list).reshape(-1,3)
        elif ident == "wall_front_fence":
            fitted = profiles["wall_junction_front"]
            # Set each upright onto the matching crest, preserving the K01 low
            # fence's pieces and using its original west/east orientation.
            shift = fitted["xy"].mean(0) - np.concatenate([v[:, :2] for _, v, _ in parts]).mean(0)
            parts = move(parts, [0., 0., 0.], [*shift, float(np.median(fitted["crest"])) - 303.52])
            feet = np.empty((0, 3))
        elif ident in around and ident not in {"yard_border", "yard_board", "yard_post"} and not ident.startswith("yard_tree"):
            # The ground of these fixed objects has already been graded.
            feet = base_points(parts, .018)
            residual = ground.sample(*feet[:, :2].T) - feet[:, 2]
            if np.ptp(residual) < .15:
                parts, feet = root_fit(layout, ground, parts, ident)
            elif ident == "kh_back_store":
                height, _ = fit_height(feet[:,2], ground.sample(*feet[:,:2].T))
                parts = move(parts,[0.,0.,0.],[0.,0.,height])
                feet[:,2] += height
        else:
            parts, feet = root_fit(layout, ground, parts, ident)
        # Source lengths may run a few centimetres beyond the beginning.
        # Move the integrated copy as a whole inside the cut.
        positions = np.concatenate([v[:, :3] for _, v, _ in parts])
        p, n = layout.road.frame(np.array([START]))
        forward = np.array([n[0,1], -n[0,0]])
        advance = max(0., .002 - float(((positions[:, :2] - p[0]) @ forward).min()))
        if advance:
            delta = np.r_[forward * advance, 0.]
            parts = move(parts, np.zeros(3), delta)
            feet = feet + delta
        assembled[ident] = parts
        if len(feet):
            if ident in BRIDGES:
                # Record the rim of the structural deck separately from walls
                # and structures on natural terrain.
                continue
            floor = ground.sample(*feet[:, :2].T)
            contacts[ident] = contact_result(floor.reshape(-1,1), feet[:, 2], feet[:, :2])

    for ident, (source, a, b, d) in EXTRA.items():
        if source == "rail_entry_left":
            stock = grouped["rail_after_first_left"]
        else:
            stock = [item for item in grouped[source] if item[0]["name"] in ("steel_vertical", "steel_vertical.001", "縦格子の端柱")]
            if not stock:
                stock = grouped[source][:2]
        assembled[ident], feet = rail_segments(layout, ground, stock, ident, a, b, d)
        contacts[ident] = contact_result(ground.sample(*feet[:, :2].T).reshape(-1,1), feet[:, 2], feet[:, :2])
    return assembled, contacts


def add_materials(manifest, source, specs):
    materials = {}
    for i, (key, spec) in enumerate(sorted(specs.items())):
        name = materials[key] = f"k04_asset_{i:03}"
        cutoff = spec["alpha_cutoff"]
        rgb = np.asarray(spec["color"])
        color = np.where(rgb < .0031308, 12.92 * rgb, 1.055 * rgb ** (1/2.4) - .055).tolist()
        texture = normal = None
        if spec["texture"]:
            with Image.open(source / spec["texture"]) as picture:
                if picture.convert("RGBA").getchannel("A").getextrema() == (255, 255):
                    cutoff = None
            texture = Path(spec["texture"]).with_suffix(".dds").name
            if not (manifest.root / texture).is_file():
                with Image.open(source / spec["texture"]) as image:
                    (manifest.root / texture).write_bytes(kn5.dds_bytes(image, alpha_ref=cutoff))
        detail = spec["detail"]
        if detail and detail["texture"]:
            normal = Path(detail["texture"]).stem + "_n.dds"
            if not (manifest.root / normal).exists():
                with Image.open(source / detail["texture"]) as pic:
                    if detail["kind"] == "BUMP":
                        h = np.array(pic.convert("L"), dtype=float) / 255.
                        delta = np.roll(h, 1, axis=1) - np.roll(h, -1, axis=1)
                        rise = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
                        n = np.stack([delta*1.1, rise*1.1, np.ones_like(h)], axis=2)
                        n /= np.linalg.norm(n, axis=2, keepdims=True)
                        pic = Image.fromarray(np.rint(127.5*(n+1)).astype("u1"))
                    (manifest.root / normal).write_bytes(kn5.dds_bytes(pic))
        manifest.add_material(name, texture=texture, color=color, alpha=cutoff is not None, alpha_ref=cutoff,
                              normal_texture=normal, two_sided=cutoff is not None)
    return materials


def pack(layout, manifest, parts, materials):
    stats = {}
    for ident, obj in parts.items():
        groups = defaultdict(list)
        for row, v, f in obj:
            if ident.startswith("wall_") and "裏と小口" in row["name"]:
                # The back wall and underside are against earth. Keep the
                # tapered visible ends and the entire front and cap.
                plane = v[f, :3]
                f = f[(np.ptp(plane[:, :, 2], axis=1) > .09) &
                      (np.linalg.norm(np.ptp(plane[:, :, :2], axis=1), axis=1) < 1.2)]
            if not len(f):
                continue
            m = materials[row["material"]]
            collides = layout.rows.get(ident, {"collision": True})["collision"]
            collides &= not any(marker in row["name"] for marker in STRIPE)
            collides &= not (ident.startswith(("yard_tree", "sign_")) and
                             ("灯色" in row["material"] or np.min(v[:, 2]) > 305.))
            if ident.startswith("wall_") and "斜め積み" not in row["name"]:
                collides = False
            groups[m, collides].append((v, f))
        stats[ident] = []
        for i, ((m, collides), chunk) in enumerate(groups.items()):
            verts = np.concatenate([v for v, _ in chunk])
            offsets = np.r_[0, np.cumsum([len(v) for v, _ in chunk[:-1]], dtype=int)]
            f = np.concatenate([faces + n for (_, faces), n in zip(chunk, offsets, strict=True)])
            label = f"{'1WALL_' if collides else ''}k04_{ident}_{i:02}"
            # A single named mesh per part and material keeps draw calls down.
            for k, start in enumerate(range(0, len(f), 19000)):
                pages = f[start:start+19000]
                used, ids = np.unique(pages.ravel(), return_inverse=True)
                v = verts[used]
                manifest.add_mesh(GROUP, label + f"_{k}", v[:, :3], ids.reshape(-1, 3), v[:, 3:5],
                                  m, normals=v[:, 5:8], cast_shadows=True,
                                  lod_out=180. if "yard_tree" in ident else 0.)
                stats[ident].append(label + f"_{k}")
    return stats


def supplemental_utilities(layout, ground, grouped, manifest):
    row = layout.alignment["utility_and_signs"]
    positions = {}
    manifest.add_material("k04_cable", color=(.11,.12,.11), two_sided=True)
    for key in layout.design["additional_left_utility"]:
        point, _, _ = _utility_base(layout, row[key], .13, ground.sample)
        source = grouped["sign_power_mill"]
        old = base_points(source, .015).mean(0)
        grouped[key] = move(source, old, point - [0., 0., .02])
        positions[key] = point.tolist()
    for i, route in enumerate(layout.alignment["wire_routes"]):
        chain = []
        for key in route:
            if key in positions:
                chain.append(positions[key])
            else:
                ident = {"electric_r_2": "sign_power_mill", "electric_r_3": "sign_utility_e"}[key]
                chain.append(base_points(grouped[ident], .015).mean(0).tolist())
        if i == 0:
            origin = layout.design["old_cable_join"]
            chain.insert(0, origin)
        # The K01 junction route starts at the mill pole; terminate this cable
        # there to avoid a coincident duplicate between its two last poles.
        if i == 1:
            chain = chain[:2]
        v, f, uv = dress_parts.wire_mesh(chain, n_wires=4, top=9.05, sag=.66, width=.018)
        manifest.add_mesh(GROUP, f"k04_electric_cable_{i}", v, f, uv, "k04_cable", cast_shadows=False)
    return positions

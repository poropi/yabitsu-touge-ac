"""Rebuild the surveyed north exit in the Kominoge assembly."""
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kn5_patch
from .forest_ground import TriSoup
from .kominoge_split import (EXIT_JOIN_Z, EXIT_SLOPE, EXIT_SOUTH_Z, load_features,
                             north_exit_center, north_exit_edges, taper)

ROAD = "1ROAD_kominoge_00"
ORANGE = "LINES_kominoge_orange_00"
WHITE = "LINES_kominoge_white_00"
SHOULDERS = ("1ROAD_kominoge_shoulder_00", "1ROAD_kominoge_green_00")
RAIL = "t02_guardrail_beam"
SIGN_Z = 2226.90


def mesh(flat, name):
    return flat.nodes[name].mesh(flat.data)


def trace(vertices, faces, z):
    """West and east x of an actual triangle mesh at each horizontal section."""
    triangles = vertices[faces][:, :, [0, 2]]
    starts = triangles.reshape(-1, 2)
    ends = np.roll(triangles, -1, axis=1).reshape(-1, 2)
    live = starts[:, 1] != ends[:, 1]
    starts, ends = starts[live], ends[live]
    lo, hi = np.minimum(starts[:, 1], ends[:, 1]), np.maximum(starts[:, 1], ends[:, 1])
    result = []
    for at in z:
        hits = (lo <= at) & (at <= hi)
        a, b = starts[hits], ends[hits]
        x = a[:, 0] + (at - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        if not len(x):
            raise ValueError(f"対象メッシュが断面にありません z={at}")
        result.append([x.min(), x.max()])
    return np.array(result)


def payload(flat, name, vertices, faces):
    node = flat.nodes[name]
    raw = kn5_patch.indices_payload(flat, node, faces, vertices)
    positions = vertices[faces.ravel(), :3]
    center = (positions.min(axis=0) + positions.max(axis=0)) / 2
    radius = np.linalg.norm(positions - center, axis=1).max()
    return raw[:-17] + struct.pack("<4f", *center, radius) + raw[-1:]


class ExitGeometry:
    def __init__(self, local, main, native):
        self.features = load_features()
        road = mesh(local, ROAD)
        self.old_top = self.top(*road)
        self.native_top = self.top(*mesh(main, "1ROAD_s1_16"))
        used = road[0][np.unique(road[1]), 2]
        grid = np.arange(EXIT_JOIN_Z, EXIT_SOUTH_Z + .05, .1)
        self.z = np.unique(np.r_[grid, used[(used >= EXIT_JOIN_Z) & (used <= EXIT_SOUTH_Z)]])
        self.old_edges = trace(*road, self.z)
        target = north_exit_edges(self.features, self.z, self.old_edges)
        # The actual oblique join is just north of 2204. Keep its end row intact.
        self.delta = (target - self.old_edges) * taper((self.z - EXIT_JOIN_Z) / .4)[:, None]
        self.native_road = mesh(native, ROAD)
        self.shoulder_outer = trace(*mesh(local, SHOULDERS[0]), self.z)[:, 0]

    @staticmethod
    def top(vertices, faces):
        return TriSoup(kn5_patch.world_vertices(vertices), faces, k=256)

    def edge(self, z, side):
        return np.interp(z, self.z, self.old_edges[:, side])

    def shift(self, z, side):
        return np.interp(z, self.z, self.delta[:, side], left=0., right=0.)

    def relift(self, vertices, before, changed):
        """Carry the old clearance over the physical surface to each moved vertex."""
        if not np.any(changed):
            return
        x, y, z = vertices[changed, :3].T
        def height(top, x, z):
            h = top(x, -z).filled(np.nan)
            missing = ~np.isfinite(h)
            if missing.any():
                h[missing] = self.native_top(x[missing], -z[missing]).filled(np.nan)
            return h
        old_x, old_z = before[changed].T
        dy = height(self.new_top, x, z) - height(self.old_top, old_x, old_z)
        if not np.isfinite(dy).all():
            raise ValueError("移動する塗装の下に走行面がありません")
        vertices[changed, 1] = y + dy

    def local_edits(self, flat):
        edits = {}

        def moved(name, dx, *, lift=False, dz=None, dy=None):
            v, f = mesh(flat, name)
            records = v.copy()
            used = np.unique(f)
            points = v[used].astype(float)
            before = points[:, 0].copy()
            points[:, 0] += dx(points)
            changed = points[:, 0].astype("<f4") != v[used, 0]
            if dy is not None:
                points[:, 1] += dy(v[used, :3].astype(float), points)
                changed |= points[:, 1].astype("<f4") != v[used, 1]
            if not changed.any():
                return v, f
            if dz is not None:
                points[:, 2] += dz(points, points[:, 0] - before)
            if lift:
                self.relift(points, v[used][:, [0, 2]], changed)
            records[used[changed], :3] = points[changed, :3]
            edits[name] = payload(flat, name, records, f)
            return records, f

        def pavement(v):
            x, _, z = v[:, :3].T
            # Only deform the outer metre. This preserves the road under the
            # fixed markings around the island while matching both shoulder seams.
            west = np.clip(1. - (x - self.edge(z, 0)), 0., 1.)
            east = np.clip(1. - (self.edge(z, 1) - x), 0., 1.)
            return west * self.shift(z, 0) + east * self.shift(z, 1)

        new_road = moved(ROAD, pavement)
        self.new_top = self.top(*new_road)
        # W02 had already widened the concrete at the northern end. Carry
        # the pre-W02 cross-section by the entire displacement of the asphalt.
        native_z = self.native_road[0][np.unique(self.native_road[1]), 2]
        west_z = np.unique(np.r_[2257., self.z[self.z <= 2257.],
                                 native_z[(native_z >= EXIT_JOIN_Z) & (native_z <= 2257.)]])
        native_edge = trace(*self.native_road, west_z)[:, 0]
        west_delta = trace(*new_road, west_z)[:, 0] - native_edge
        west_delta[[0, -1]] = 0.

        def west_shift(z):
            return np.interp(z, west_z, west_delta, left=0., right=0.)

        def seal(z):
            # A sub-millimetre underlap hides float32 rounding at T-junctions.
            # The two surfaces already have distinct elevations here.
            return taper(west_shift(z) / .02)

        def west_shoulder(v):
            x, _, z = v[:, :3].T
            outer = np.interp(z, self.z, self.shoulder_outer)
            inner_weight = np.clip((x - outer) / (self.edge(z, 0) - outer), 0., 1.)
            return ((1. - inner_weight) * west_shift(z)
                    + inner_weight * (self.shift(z, 0) + .0007 * seal(z)))

        shoulder = moved(SHOULDERS[0], west_shoulder)
        stone = "1WALL_kominoge_west"
        wall = moved(stone, lambda v: west_shift(v[:, 2]))
        moved(stone + "_back", lambda v: west_shift(v[:, 2]))

        # The verge and detail layers have more cuts along each border than
        # the wall does. Follow the actual straight triangle edges between its
        # stations so that those extra vertices cannot bow away from the wall.
        def seam(name, after, side, underlap):
            before = mesh(flat, name)
            used_z = np.unique(before[0][np.unique(before[1]), 2])
            zs = np.unique(np.r_[2204., 2257., used_z[(used_z >= 2204.) & (used_z <= 2257.)]])
            zs = zs[(zs >= used_z.min()) & (zs <= used_z.max())]
            return (zs, trace(*before, zs)[:, side], trace(*after, zs)[:, side], underlap,
                    cap_end if name == stone else EXIT_JOIN_Z)

        # Keep both corners of the short, oblique northern cap coincident.
        cap_end = max(wall[0][-2:, 2])
        borders = (seam(stone, wall, 0, .00018), seam(stone, wall, 1, -.00018),
                   seam(SHOULDERS[0], shoulder, 0, .00075))

        def field_shift(v):
            x, _, z = v[:, :3].T
            distance = np.interp(z, west_z, native_edge) - x
            # Move the ground through the coping and field edge. Blend back
            # into the field before reaching the utility pole footing.
            return np.where(distance > 0., west_shift(z) * taper((2.30 - distance) / .75), 0.)

        def verge_shift(v):
            x, _, z = v[:, :3].T
            dx = field_shift(v)
            for zs, old_x, new_x, margin, start in borders:
                on_edge = ((z >= zs[0]) & (z <= zs[-1]) & (west_shift(z) > 0.)
                           & (abs(x - np.interp(z, zs, old_x)) < .00025))
                dx[on_edge] = (np.interp(z[on_edge], zs, new_x - old_x)
                               + margin * seal(z[on_edge]) * taper((z[on_edge] - start) / .04))
            return dx

        moved(SHOULDERS[1], lambda v: self.shift(v[:, 2], 1))

        def woodland(v):
            x, _, z = v[:, :3].T
            edge = self.edge(z, 1)
            weight = np.clip((1057.5 - x) / (1057.5 - edge - 1.1), 0., 1.)
            return np.where(x > edge - 1., weight * self.shift(z, 1), 0.)

        verge = "1GRASS_kominoge_verge_00"
        old_ground = self.top(*mesh(flat, verge))
        # At the tapering northern end the backing soil falls below the coping.
        # Meet the top row of wall() there while retaining the roadside footing.
        coping = mesh(flat, stone)[0][1::2, :3].astype(float)[::-1]
        cap_z = np.unique(np.r_[coping[:, 2], np.arange(coping[0, 2], 2257., .05)])
        cap_z = cap_z[cap_z <= 2257.]
        cap_x = np.interp(cap_z, coping[:, 2], coping[:, 0])
        cap_y = np.interp(cap_z, coping[:, 2], coping[:, 1])
        cap_rise = cap_y - old_ground(cap_x - .002, -cap_z).filled(np.nan)
        if not np.isfinite(cap_rise).all():
            raise ValueError("石積み上端に接する畑側地面がありません")

        def grade(old, new):
            x, _, z = old.T
            d = np.interp(z, cap_z, cap_x) - x
            across = taper((1. - d) / .9) * taper((d + .50) / .48)
            ends = taper((z - cap_z[0] + .6) / .6) * taper(2257. - z)
            return np.interp(z, cap_z, cap_rise) * across * ends

        after_verge = moved(verge, lambda v: woodland(v) + verge_shift(v), dy=grade)
        new_ground = self.top(*after_verge)

        def ground_lift(old, new):
            dx = field_shift(old)
            active = (dx != 0.) | (grade(old, new) != 0.)
            dy = np.zeros(len(old))
            if active.any():
                a, b = old[active], new[active]
                before = old_ground(a[:, 0], -a[:, 2])
                after = new_ground(b[:, 0], -b[:, 2])
                # Some grass tips project over the sloping masonry face.
                dy[active] = np.ma.filled(after - before, grade(a, b))
            return dy

        for name in flat.nodes:
            if name.startswith((RAIL, "t02_guardrail_posts", "1WALL_t02_guardrail")):
                moved(name, lambda v: self.shift(v[:, 2], 1))
            elif name.startswith("G03_surf_kominoge_t02_"):
                moved(name, lambda v: woodland(v) + verge_shift(v), dy=ground_lift)
            elif name.startswith("G04_kominoge_t02_"):
                moved(name, verge_shift, dy=ground_lift)
            elif name.startswith(("t02_field_west_", "t02b_west_grass_",
                                  "t04_041", "t04_042", "t04_046", "t04_047",
                                  "t04_051", "t04_052", "t04_055", "t04_056")):
                moved(name, field_shift, dy=ground_lift)
            elif name.startswith(("t02b_wood_floor_", "hk_t02b_bamboo_", "t02b_bamboo_leaves_",
                                  "plants_t02_", "plants_t05_")):
                moved(name, woodland)
            elif name.startswith(("1WALL_t02b_curves_post", "hk_t02b_signs_t02b_sign_curves",
                                  "hk_t02b_signs_t02b_sign_metal")):
                moved(name, lambda v: self.shift(SIGN_Z, 1) * (
                    (abs(v[:, 2] - SIGN_Z) < .20) & (v[:, 0] > 1046.)))

        # Orange and white share neither mesh nor material. In WHITE the two
        # sidelines and the hatch tip are disconnected pieces of one mesh.
        white, white_faces = mesh(flat, WHITE)
        used_white = white[np.unique(white_faces)]
        hatch_tip = used_white[(abs(used_white[:, 0] - 1043.82) < .6)
                               & (abs(used_white[:, 2] - 2241.08) < .8)]
        tip_x, _, tip_z = hatch_tip[np.argmin(hatch_tip[:, 2]), :3]
        tip_dx = north_exit_center(self.features, float(tip_z)) - tip_x

        def white_shift(v):
            x, _, z = v[:, :3].T
            west = abs(x - self.edge(z, 0)) < .85
            east = abs(x - self.edge(z, 1)) < .85
            tip = (z >= tip_z) & (z < 2246.) & ~west & ~east
            return (west * self.shift(z, 0) + east * self.shift(z, 1)
                    + tip * tip_dx * taper((2246. - z) / (2246. - tip_z)))

        moved(WHITE, white_shift, lift=True)
        orange, faces = mesh(flat, ORANGE)
        # Both ends have an oblique cap. Sample inside the full-width strip
        # and extrapolate its centre through the final millimetres of each cap.
        north = orange[np.unique(faces), 2].min() + .004
        tip = -self.features["centerline_north"][:, 1].min()
        south = tip - .02
        grid = np.unique(np.r_[np.arange(north, south, .10), south])
        old_center = trace(orange, faces, grid).mean(axis=1)

        def orange_shift(v):
            z = v[:, 2]
            old = np.interp(z, grid, old_center)
            target = north_exit_center(self.features, z)
            return np.where(z < tip, (target - old) * taper((tip - z) / .10), 0.)

        moved(ORANGE, orange_shift, lift=True,
              dz=lambda v, dx: dx * EXIT_SLOPE * taper((2206. - v[:, 2]) / 2.))

        # Margin from the west side of the decal mesh to its first opaque pixel,
        # projected across the straight road (W02 diffuse texture and ksAlphaRef).
        # The bent arrow keeps its old lateral fraction of the lane. The thin
        # arrow needs a little more clearance there to keep 0.4 m of bare road.
        for name, transparent, clearance in (
            ("t02b_paint_forward_bent_0", .419895, .442),
            ("t02b_paint_forward_edge_0", .115578, .407),
            ("t02b_paint_letter_4_0", 0., .405),
        ):
            def clearance_shift(v):
                west_margin = (v[:, 0] - north_exit_center(self.features, v[:, 2])).min()
                return max(0., .075 + clearance - transparent - west_margin)
            moved(name, clearance_shift, lift=True)
        return edits, {}


def assemble_north_exit(track, output, original=None):
    """Build from the W02 installation and restore the native pre-W02 stripe records."""
    from .kominoge_stage import DRESS, FORMAL, MAIN, MODEL, checksums, clone_tree, patch, write_json

    if original is None:
        original = FORMAL.parent / "_backups/road_w02_before_20261201"
    track, output, original = track.resolve(), output.resolve(), original.resolve()
    if output.exists() or track == output or track in output.parents:
        raise ValueError(f"新規の試し版出力先を指定してください: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    before = checksums(track)
    with TemporaryDirectory(prefix="w04_pending_", dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        staged.mkdir()
        out = staged / "yabitsu"
        clone_tree(track, out)
        with (kn5_patch.open_flat(track / MODEL) as local, kn5_patch.open_flat(track / MAIN) as main,
              kn5_patch.open_flat(original / MODEL) as native):
            geometry = ExitGeometry(local, main, native)
        edits = {MODEL: patch(track / MODEL, out / MODEL, geometry.local_edits)}
        for file, names in ((MAIN, ("LINES_track_centre_007", "LINES_track_centre_007_flank")),
                            (DRESS, ("dress_centre_022",))):
            with kn5_patch.open_flat(original / file) as native:
                records = {name: native.raw(native.nodes[name]) for name in names}
            edits[file] = patch(track / file, out / file, lambda flat: (
                {n: data for n, data in records.items() if flat.raw(flat.nodes[n]) != data}, {}))
        after = checksums(out)
        delta = {name for name in after if before.get(name) != after[name]}
        if checksums(track) != before or before.keys() != after.keys() or not delta <= edits.keys():
            raise ValueError("完成品または対象外のファイルに差が出ました")
        staged.rename(output)
    write_json(output.parent / "transfer_w04.json", {
        "relative_to": "yabitsu/", "file_count": len(before),
        "files": [{"path": name, "before_sha256": before[name], "after_sha256": after[name],
                   "bytes": (output / "yabitsu" / name).stat().st_size, **edits[name]} for name in sorted(delta)],
    })
    return output

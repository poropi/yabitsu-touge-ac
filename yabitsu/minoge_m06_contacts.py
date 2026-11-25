"""Contact surfaces of the intact Minoge objects, in world ENU metres."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .minoge_m04_placement import Placement, lower


def connected_solids(vertices, faces):
    # Blender splits vertices at UV seams. Weld by position before finding
    # individual stems, footings, wall panels or posts within one material.
    xyz, inv = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    tri = inv[faces]
    edges = np.concatenate([tri[:, :2], tri[:, 1:], tri[:, ::2]])
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(xyz[order], np.cumsum(np.bincount(labels, minlength=count))[:-1])


class ParcelPlacement(Placement):
    def sites(self):
        # Only the bus and the bridge change orientation. Keep the immutable
        # local contacts for upright objects through vertical adjustments.
        if self.key == "kanachu_bus" or self.key.startswith("bridge_"):
            return super().sites()
        if not hasattr(self, "_toes"):
            self._toes = self._ground_contacts() - self.delta
        return self._toes + self.delta

    def _ground_contacts(self):
        category = self.row.get("category")
        if category == "生け垣" or self.key == "east_planting":
            stems = [
                (p, v, f)
                for p, v, f in self.parts
                if p["material"].endswith(("細い幹", " board"))
            ]
            return self.vertices(
                np.concatenate(
                    [
                        lower(c, 0.008)
                        for _, v, f in stems
                        for c in connected_solids(v[:, :3], f)
                    ]
                )
            )
        if category in {"柵", "塀", "草株"}:
            feet = []
            for p, v, f in self.parts:
                for c in connected_solids(v[:, :3], f):
                    span = np.ptp(c, axis=0)
                    if category == "柵":
                        if (
                            max(span[:2]) > 0.10
                            or span[2] < self.row["height_m"] - 0.015
                        ):
                            continue
                        feet.extend(lower(c, 0.006))
                    elif category == "草株":
                        feet.extend(lower(c, 0.008))
                    else:
                        # A solid block may run uphill. Record the base at
                        # both ends rather than just the lowest end.
                        xy, inv = np.unique(c[:, :2], axis=0, return_inverse=True)
                        z = np.full(len(xy), np.inf)
                        np.minimum.at(z, inv, c[:, 2])
                        if (
                            p["material"].endswith(
                                ("コンクリートブロック", "打ち放しコンクリート", "門柱")
                            )
                            and span[2] >= self.row["height_m"] * 0.45
                        ):
                            feet.extend(np.c_[xy, z])
                        elif "庭石" in p["material"]:
                            feet.extend(lower(c, 0.015))
            if feet:
                feet = np.unique(feet, axis=0)
                if self.key == "m03_g_parking_block":
                    # The openwork/solid upper course is carried by the lower block.
                    feet = feet[feet[:, 2] < feet[:, 2].min() + 0.40]
                return self.vertices(feet)
        if self.key == "east_terrace":
            joint = next(
                v for p, v, _ in self.parts if p["material"].endswith(" joint")
            )
            return self.vertices(lower(joint[:, :3], 0.01))
        if self.key == "dainichi_steps":
            all_points = self.xyz
            return lower(all_points, 0.015)
        return super().sites()

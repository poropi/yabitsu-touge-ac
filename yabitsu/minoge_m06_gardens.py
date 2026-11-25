"""Photographed west garden entrances and the superseded green rail."""

import struct

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import kn5_patch


def garden_finishes(layout, ground):
    """Ground finish only. Clip these regions to the parcel TIN before export."""
    # m05_03_f: the near concrete entrance sits between west_white_b and
    # west_hedge. Its back edge meets the garage, before the planting strip.
    # m080_left: the second apron ends at the little white hoops (d=15–17).
    # Keep the lawn visible behind the hoops and the soil under the hedges.
    outlines = {
        "west_garage_apron": [(-15.8, 3.5), (-10.2, 3.5), (-10.7, 8.2), (-15.6, 8.5)],
        "west_garden_apron": [(0.6, 3.5), (5.9, 3.5), (5.85, 16.6), (0.27, 15.0)],
    }
    # p110_right shows gravel up to the barrier against the woods. The aerial
    # gives the southern treeline. m05_17_f / m05_18_b show the entrance
    # beyond the end of parking_low, along the foot of parking_rear.
    outlines["north_parking_gravel"] = [
        (188.86, -4.96), (194.06, -4.78), (199.33, -4.12),
        (199.5, -3.5), (212.4, -3.5), (212.55, -5.11),
        (208.36, -7.93), (204.76, -10.66), (200.32, -12.85),
        (195.98, -15.21), (193.8, -15.4), (190.0, -13.2),
        (187.0, -10.5), (185.4, -7.1), (185.4, -5.5),
    ]
    finishes = {}
    for name, outline in outlines.items():
        s, lateral = np.asarray(outline).T
        area = Polygon(layout.at(s, lateral)).intersection(layout.scope)
        material = "m05_gravel" if name == "north_parking_gravel" else "m05_apron"
        finishes[name] = (material, area.difference(ground.pavement))
    return finishes


def green_fence_edits(flat, layout):
    """Remove surveyed duplicate triangles while retaining all original vertices."""
    edits, counts = {}, {}
    for name in ("1WALL_track_fence_093", "1WALL_track_fence_093_back"):
        node = flat.nodes[name]
        vertices, faces = node.mesh(flat.data)
        xy = kn5_patch.world_vertices(vertices)[:, :2]
        stations, lateral = layout.coordinates(xy)
        # dress_fence_031 and _010 flank the join at -31..-30;
        # the approved M03 west_white_b overlaps both sides of that join.
        # The green railing occupies only d=4.10, unlike the real white fence.
        center = stations[faces].mean(axis=1)
        overlap = ((center >= -70.03) & (center <= -30.95)
                   | (center >= -35.2) & (center <= -16.)
                   | (center >= -30.05) & (center <= -26.))
        on_rail = (abs(lateral - 4.10) < .20)[faces].all(axis=1)
        # Vertical triangles have a degenerate XY polygon. Test their complete
        # projected edges instead of relying on GEOS validity for those faces.
        in_scope = shapely.covers(layout.scope, shapely.linestrings(xy[faces][:, [0, 1, 2, 0]]))
        remove = overlap & on_rail & in_scope
        if not remove.any():
            continue
        retained = faces[~remove]
        raw = flat.data
        edits[name] = (raw[node.start:node.indices_at - 4]
                       + struct.pack("<i", retained.size) + retained.tobytes()
                       + raw[node.indices_at + node.index_count * 2:node.end])
        counts[name] = int(remove.sum())
    return edits, counts


def retained_north_verge(layout, occupied):
    """Keep the M02 gutter-to-wall shoulder seen in north views 15 and 16."""
    # The two old KN5 hits are at S2+168.15/d=-4.32 and +181.80/d=-4.83.
    # End the strip before the gravel parking and restrict it to the road side
    # of the old hillside wall; its foot is about 1.3 m beyond the gutter.
    strip = layout.ribbon(165.0, 184.8, -6.4, -3.25)
    return strip.difference(occupied.buffer(.10))

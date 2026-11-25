"""Constrain the edges of Minoge lots when triangulating the ground mesh."""

import sys

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

filename = sys.argv[-1]
with np.load(filename) as data:
    xy, edges = data["points"], data["edges"]
center = xy.mean(0)
v, _, faces, orig, _, _ = delaunay_2d_cdt(
    [Vector(q) for q in xy - center], edges.tolist(), [], 0, 0.000035, True
)
points = np.array([list(p) for p in v]) + center
indices = np.array([min(source) if source else -1 for source in orig])
np.savez(filename, points=points, faces=np.asarray(faces), source=indices)

"""保存したM07の境界外の面と、境界をまたぐ面の外側頂点をM06と両方向に比較する。"""
import json
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
import shapely
from shapely.geometry import shape

from . import kn5_patch
from .kominoge_stage import write_json
from .minoge_m02_ground import Layout, MAIN
from .minoge_m02_stage import MODEL
from .minoge_m04_stage import NIGHT
from .minoge_m06_audit import source_placements
from .minoge_m06_boundary import difference, outside_faces, missing_vertices
from .minoge_m07_stage import BASE


def audit(stage):
    data = json.loads((stage/"m07_build.json").read_text())
    scope = Layout().scope
    expanded = scope.union(shape(data["lots"]["area_enu"]))
    layout = SimpleNamespace(scope=expanded)
    # Roof overhangs of the one shifted boundary house are approved geometry.
    homes = [source_placements(json.loads(p.read_text()))["m03_g862_m1496"].shape
             for p in (BASE/"verification_m06.json",stage/"m07_placement.json")]
    house = shapely.union_all(homes).buffer(.002)
    summary = {}
    for file in (MAIN,MODEL,NIGHT):
        with kn5_patch.open_flat(BASE/"yabitsu"/file) as a,kn5_patch.open_flat(stage/"yabitsu"/file) as b:
            same = {k for k in a.nodes.keys() & b.nodes.keys() if a.raw(a.nodes[k]) == b.raw(b.nodes[k])}
            aa, ac = outside_faces(a, set(a.nodes)-same, layout,scope,house)
            bb, bc = outside_faces(b, set(b.nodes)-same, layout,scope,house)
            changes = {}
            for key in set(aa)|set(bb):
                removed,added = difference(aa[key],bb[key])
                if removed or added:
                    changes[str(key)] = dict(removed=removed,added=added)
            corners = {}
            for key in set(ac)|set(bc):
                l = np.unique(np.concatenate(ac[key])) if ac[key] else np.empty(0,"V44")
                r = np.unique(np.concatenate(bc[key])) if bc[key] else np.empty(0,"V44")
                old_missing=missing_vertices(b,np.setdiff1d(l,r),key)
                new_missing=missing_vertices(a,np.setdiff1d(r,l),key)
                if len(old_missing) or len(new_missing):
                    corners[str(key)] = [len(old_missing),len(new_missing)]
            summary[file] = dict(unchanged_nodes=len(same),outside_faces=changes,outside_mixed_vertices=corners)
    write_json(stage/"scope_readback.json",{"extended_lot_area_m2":expanded.difference(scope).area,
                                         "files":summary})
    print(summary)


if __name__=="__main__":
    audit(Path(sys.argv[1]).resolve())

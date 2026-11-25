"""軽量化の前後で、設備と植生の足元にある地表の高さを読み戻す。"""
import argparse
from pathlib import Path

import numpy as np

from scripts.kitahara_k06_build import TARGET
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import MODEL, WORK
from yabitsu.kitahara_k04_layout import NEW_MODEL, Place
from yabitsu.kitahara_k05_placement import Placement
from yabitsu.kominoge_stage import write_json


def audit(before, after):
    layout = Place()
    before_floor, after_floor = [Placement(track,layout) for track in (before, after)]
    rows = {}
    for file in (MODEL, NEW_MODEL):
        candidates = []
        with kn5_patch.open_flat(before/file) as flat:
            for name, node in flat.nodes.items():
                if (not node.sphere or name.endswith("_back")
                        or not name.startswith(("1WALL_", "k02_plants_", "k04_low_growth_", "k05_undergrowth_", "k04_yard_border"))):
                    continue
                v, f = node.mesh(flat.data)
                candidates.append(kn5_patch.world_vertices(v)[np.unique(f)])
        points = np.unique(np.vstack(candidates), axis=0)
        groups = np.array_split(points, max(1,len(points)//12000))
        near = moved = failed = 0
        largest = 0.
        failures = []
        for vertices in groups:
            xyz = vertices.T
            original = before_floor.floor(*xyz[:2])
            contact = xyz[2] - original
            mask = (contact >= -.10) & (contact <= .05)
            xy = xyz[:2, mask]
            final = after_floor.floor(*xy)
            delta = final-original[mask]
            clearance = xyz[2,mask] - final
            near += int(mask.sum())
            largest = max(largest,float(np.abs(delta).max(initial=0)))
            moved += int((np.abs(delta)>.001).sum())
            invalid = (clearance > .0501) | (clearance < -.1001)
            failed += int(invalid.sum())
            failures.extend(np.column_stack((xy[:,invalid].T, contact[mask][invalid],clearance[invalid])).round(6).tolist())
        rows[file] = {"検査した異なる頂点":len(points), "軽量化前の接地許容内":near, "地表変化1mm超":moved,
                      "地表の最大変化m":largest, "軽量化で許容外に変わった点":failed, "不合格の東・北・変更前後の地上高m":failures}
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, default=WORK/"build_k06.control/yabitsu")
    p.add_argument("--after", type=Path, default=TARGET/"yabitsu")
    args = p.parse_args()
    result = audit(args.before,args.after)
    write_json(WORK/"k06_contact_readback.json",result)
    print(result)

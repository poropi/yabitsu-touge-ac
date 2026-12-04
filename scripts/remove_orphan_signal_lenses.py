"""本体の無い古い信号の灯り（env_signal_*）を yabitsu_environment.kn5 から外す。

environment_night.py は元の信号機（材質 signal_head / signal_ped）の面ごとに
常時発光の板 env_signal_NNN を作る。名古木（I01）と宮ヶ瀬北原（K04）で信号機を
作り直したとき本体は差し替わったが、この板だけが残り、空中に赤と青緑の丸が浮いていた
（2026-11-26 ゲーム画面で確認）。全 14 枚とも、いちばん近い物まで 0.4 m 以上離れている。

使い方: python -m scripts.remove_orphan_signal_lenses export/ac_tracks/yabitsu
"""
import argparse
from pathlib import Path

import numpy as np

from yabitsu import kn5_patch

NAME = "yabitsu_environment.kn5"
# 名古木スタートの交差点 5 枚、宮ヶ瀬北原の交差点 9 枚。
EXPECTED = {
    "env_signal_020", "env_signal_027", "env_signal_028", "env_signal_029", "env_signal_030",
    *(f"env_signal_{i:03d}" for i in range(31, 40)),
}
SIGNAL_MATERIALS = {"env_signal_green", "env_signal_red"}


def lens_nodes(flat):
    return {name: node for name, node in flat.nodes.items()
            if node.sphere and name.startswith("env_signal_")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track", type=Path)
    track = parser.parse_args().track
    path = track / NAME
    with kn5_patch.open_flat(path) as flat:
        lenses = lens_nodes(flat)
        if not lenses:
            print("env_signal はもうありません（何もしない）")
            return
        if set(lenses) != EXPECTED:
            raise SystemExit(f"想定と違う env_signal: 余分 {sorted(set(lenses) - EXPECTED)} 不足 {sorted(EXPECTED - set(lenses))}")
        for name, node in lenses.items():
            if flat.materials[node.material] not in SIGNAL_MATERIALS:
                raise SystemExit(f"{name} の材質が信号の灯りではありません: {flat.materials[node.material]}")
        edits = {name: b"" for name in lenses}
        temporary = path.with_name(NAME + ".tmp")
        flat.patch(temporary, edits)
        kn5_patch.verify_patch(flat, temporary, edits)
    temporary.replace(path)
    with kn5_patch.open_flat(path) as flat:
        assert not lens_nodes(flat)
    print(f"外した: {len(edits)} 枚 {sorted(edits)}")


if __name__ == "__main__":
    main()

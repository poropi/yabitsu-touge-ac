"""完成したコースのフォルダを、見た目を変えずに小さくして別のフォルダに書く（yabitsu/kn5_slim.py）。
元のフォルダは変えない。kn5 ごとに、残した部品の面と使う画像が元と同じことを確かめてから書く。
使い方: uv run python -m scripts.slim_track <元のコースのフォルダ> <出力先のフォルダ（無いか空）>"""
import shutil
import sys
from pathlib import Path

from yabitsu import kn5_slim
from yabitsu.config import assert_writable

MB = 1024 * 1024


def main(src, dst):
    src, dst = Path(src), assert_writable(Path(dst))
    if not (src / "extension" / "ext_config.ini").is_file():
        raise SystemExit(f"{src} にコースの extension/ext_config.ini がありません")
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} は空ではありません")
    ini = (src / "extension" / "ext_config.ini").read_text("utf-8", errors="replace")
    hidden, replaced = kn5_slim.hidden_meshes(ini), kn5_slim.replaced_slots(ini)
    skip = set(kn5_slim.unreferenced_extension_images(src))
    total_before = total_after = 0
    print("ファイル\t前 MB\t後 MB\t消した部品\t平均色にした画像\tまとめた画像\t頂点 前→後")
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        size = p.stat().st_size
        total_before += size
        if p in skip:
            print(f"{p.relative_to(src)}\t{size / MB:.1f}\t0\t（どこからも呼ばれない画像なので入れない）")
            continue
        if p.suffix.lower() == ".kn5":
            data = p.read_bytes()
            before = kn5_slim.parse(data)
            if kn5_slim.write(before) != data:
                raise SystemExit(f"{p.name}: 読んで書き戻すと元と同じにならない")
            after = kn5_slim.parse(data)
            st = kn5_slim.slim(after, hidden, replaced)
            blob = kn5_slim.write(after)
            kn5_slim.check_same_look(before, kn5_slim.parse(blob), hidden, replaced)
            out.write_bytes(blob)
            total_after += len(blob)
            print(f"{p.relative_to(src)}\t{size / MB:.1f}\t{len(blob) / MB:.1f}\t{st['removed_meshes']}\t"
                  f"{st['placeholder_textures']}\t{st['merged_textures']}\t{st['vertices_before']}→{st['vertices_after']}")
        else:
            shutil.copy2(p, out)
            total_after += size
    print(f"合計\t{total_before / MB:.0f}\t{total_after / MB:.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])

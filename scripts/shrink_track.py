"""見た目がほとんど変わらない範囲でコースをさらに小さくして、別のフォルダに書く。元のフォルダは変えない。
1 段目の scripts/slim_track.py（見た目がまったく変わらない削り）の出力に続けて使う。

段（--passes にカンマ区切りで渡す）:
  color   色の画像（kn5・extension の dds・木の zip の中）を DXT1／DXT5 にする（yabitsu/kn5_compress.py）
  normal  凹凸用の画像を同じく圧縮する
  ai      AI の走行線（fast_lane.ai）の近傍の表を、各区画で近い順の 3 個だけにする（yabitsu/ailine.py thin_grid）
  merge   別々の kn5 に入っている同じ画像を extension に 1 枚だけ置き、設定から使わせる（yabitsu/kn5_merge.py）
          ※ 使わない。CSP の草（GRASS_FX）は kn5 の中の地面の画像から草を生やす所を決めるので、草が消える
            （2026-12-04 のゲームでの確認。docs/course_size_survey_20261204.md 8 節）

使い方: uv run python -m scripts.shrink_track <元のコースのフォルダ> <出力先（無いか空）> --passes color[,normal][,ai][,merge] [--report 表.tsv]
"""
import argparse
import io
import re
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from yabitsu import ailine, kn5_compress, kn5_merge, kn5_slim
from yabitsu.config import assert_writable

MB = 1024 * 1024
PASSES = ("color", "normal", "ai", "merge")
PER_FILE = {"color", "normal", "ai"}
AI_NEIGHBOURS = 3


def extension_bindings(ini_text):
    """extension の dds の名前 → "color" か "normal"（ext_config の RESOURCE_n の枠から決める）。"""
    out = {}
    for block in re.split(r"\n(?=\[)", ini_text):
        slots, files = {}, {}
        for line in block.splitlines():
            m = re.match(r"\s*RESOURCE_(\d+)\s*=\s*(\S+)", line)
            if m:
                slots[m.group(1)] = m.group(2)
            m = re.match(r"\s*RESOURCE_FILE_(\d+)\s*=\s*(\S+)", line)
            if m:
                files[m.group(1)] = m.group(2)
        for i, f in files.items():
            slot = slots.get(i)
            kind = "color" if slot in kn5_compress.COLOR_SLOTS else "normal" if slot in kn5_compress.NORMAL_SLOTS else "other"
            out.setdefault(f.lower(), set()).add(kind)
    return {f: k.pop() for f, k in out.items() if len(k) == 1 and "other" not in k}


def _job(args):
    name, b, kind = args
    nb, fmt, mean, block = kn5_compress.compress_dds(b, kind)
    return name, nb, fmt, mean, block


def compress_kn5(data, kinds, pool):
    before, after = kn5_slim.parse(data), kn5_slim.parse(data)
    which = {n: k for n, k in kn5_compress.textures_by_kind(after).items() if k in kinds}
    jobs = [(n, b, which[n]) for _, n, b in after.textures if n in which]
    done = {r[0]: r for r in pool.map(_job, jobs, chunksize=1)}
    rows, tex = [], []
    for kind, n, b in after.textures:
        if n in done:
            _, nb, fmt, mean, block = done[n]
            rows.append((n, fmt, len(b), len(nb or b), mean, block))
            tex.append((kind, n, nb or b))
        else:
            tex.append((kind, n, b))
    after.textures = tex
    out = kn5_slim.write(after)
    kn5_compress.check_same_except_images(before, kn5_slim.parse(out),
                                          {r[0] for r in rows if r[1] != kn5_compress.KEPT})
    return out, rows


def compress_tree_zip(data, kinds, pool):
    src = zipfile.ZipFile(io.BytesIO(data))
    infos = src.infolist()
    jobs = []
    for i in infos:
        if i.filename.lower().endswith(".dds"):
            kind = "normal" if i.filename.rsplit(".", 1)[0].lower().endswith(kn5_compress.NORMAL_SUFFIXES) else "color"
            if kind in kinds:
                jobs.append((i.filename, src.read(i.filename), kind))
    done = {r[0]: r for r in pool.map(_job, jobs, chunksize=1)}
    rows, buf = [], io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
        for i in infos:
            b = src.read(i.filename)
            if i.filename in done:
                _, nb, fmt, mean, block = done[i.filename]
                rows.append((i.filename, fmt, len(b), len(nb or b), mean, block))
                b = nb or b
            zi = zipfile.ZipInfo(i.filename, i.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            dst.writestr(zi, b)
    return buf.getvalue(), rows


def merge_folder(dst):
    """出力フォルダの kn5 をまたぐ同じ画像をまとめる。戻り値は (まとめた画像の数, 減ったバイト数)。"""
    ini_path = dst / "extension" / "ext_config.ini"
    ini = ini_path.read_text("utf-8", errors="replace")
    files = sorted(dst.glob("*.kn5"))
    sums = {p.name: kn5_merge.summarize(kn5_slim.parse(p.read_bytes())) for p in files}
    groups = kn5_merge.plan(sums, ini)
    del sums
    touched = {f for g in groups for f, _ in g["users"]}
    saved = 0
    for p in files:
        if p.name not in touched:
            continue
        data = p.read_bytes()
        before, after = kn5_slim.parse(data), kn5_slim.parse(data)
        saved += kn5_merge.apply_one(p.name, after, groups)
        out = kn5_slim.write(after)
        kn5_merge.check_one(before, kn5_slim.parse(out), groups)
        p.write_bytes(out)
        print(f"{p.name}\t{len(data) / MB:.1f}\t{len(out) / MB:.1f}\tまとめ", flush=True)
    for g in groups:
        target = dst / "extension" / g["file"]
        if target.exists():
            raise SystemExit(f"{target} はもうあります")
        target.write_bytes(g["data"])
        saved -= len(g["data"])
    text = kn5_merge.ini_text(groups)
    ini_path.write_text(ini.rstrip("\n") + "\n\n" + text, "utf-8")
    parts = dst / "extension" / "parts"
    if parts.is_dir():
        (parts / "merged_textures.ini").write_text(text, "utf-8")
    return len(groups), saved


def main(src, dst, passes, report=None):
    src, dst = Path(src), assert_writable(Path(dst))
    kinds = set(passes) & PER_FILE
    if not passes or set(passes) - set(PASSES):
        raise SystemExit(f"--passes は {','.join(PASSES)} から選ぶ")
    ini_path = src / "extension" / "ext_config.ini"
    if not ini_path.is_file():
        raise SystemExit(f"{src} にコースの extension/ext_config.ini がありません")
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} は空ではありません")
    bound = extension_bindings(ini_path.read_text("utf-8", errors="replace"))
    all_rows, total_b, total_a = [], 0, 0
    print("ファイル\t前 MB\t後 MB\t圧縮した画像\t元のまま")
    with ProcessPoolExecutor() as pool:
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            top_ext = rel.parts[0] == "extension"
            rows = None
            if not kinds:
                pass
            elif p.name == "fast_lane.ai":
                if "ai" in kinds:
                    data = ailine.thin_grid(p.read_bytes(), AI_NEIGHBOURS)
                    rows = [(p.name, f"近傍 {AI_NEIGHBOURS}", p.stat().st_size, len(data), 0.0, 0.0)]
            elif p.suffix.lower() == ".kn5" and kinds & {"color", "normal"}:
                data, rows = compress_kn5(p.read_bytes(), kinds, pool)
            elif top_ext and len(rel.parts) == 2 and p.suffix.lower() == ".dds" and bound.get(p.name.lower()) in kinds:
                _, nb, fmt, mean, block = _job((p.name, p.read_bytes(), bound[p.name.lower()]))
                rows = [(p.name, fmt, p.stat().st_size, len(nb or b"") or p.stat().st_size, mean, block)]
                data = nb if nb else p.read_bytes()
            elif (top_ext and len(rel.parts) == 3 and rel.parts[1] == "trees" and p.suffix.lower() == ".zip"
                  and kinds & {"color", "normal"}):
                data, rows = compress_tree_zip(p.read_bytes(), kinds, pool)
            if rows is None:
                shutil.copy2(p, out)
                continue
            out.write_bytes(data)
            size_b, size_a = p.stat().st_size, len(data)
            total_b += size_b
            total_a += size_a
            kept = sum(r[1] == kn5_compress.KEPT for r in rows)
            print(f"{rel}\t{size_b / MB:.1f}\t{size_a / MB:.1f}\t{len(rows) - kept}\t{kept}", flush=True)
            all_rows += [(str(rel), *r) for r in rows]
    if "merge" in passes:
        n, saved = merge_folder(dst)
        print(f"# kn5 をまたぐ同じ画像: {n} 枚を extension にまとめた（{saved / MB:.0f} MB 減った）")
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        with open(report, "w", encoding="utf-8") as f:
            f.write("ファイル\t画像\t形式\t前のバイト\t後のバイト\t平均の違い\t区画の違い\n")
            for r in all_rows:
                f.write("\t".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    print(f"# 変えたファイル: {total_b / MB:.0f} MB → {total_a / MB:.0f} MB")
    return all_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--passes", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()
    main(a.src, a.dst, [x for x in a.passes.split(",") if x], a.report)

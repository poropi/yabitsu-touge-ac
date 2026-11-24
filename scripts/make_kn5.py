import argparse
from pathlib import Path

from yabitsu import config, kn5

TARGETS = {
    "test": (config.DATA_PROCESSED / "test" / "manifest.json", config.TEST_TRACK_DIR,
             ["yabitsu_test", "test_objects"]),
}


def _track_target():
    from yabitsu import layouts
    return (config.TRACK_BUILD_DIR / "manifest.json", config.TRACK_DIR,
            layouts.kn5_groups([l.name for l in layouts.load_layouts()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=[*TARGETS, "track", "nagoki-start"])
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.target == "nagoki-start":
        from yabitsu.nagoki_start import GROUP
        if args.manifest is None or args.output is None:
            ap.error("nagoki-start requires --manifest and --output")
        manifest, track_dir, groups = args.manifest, args.output, [GROUP]
    else:
        if args.manifest is not None or args.output is not None:
            ap.error("--manifest and --output are for nagoki-start")
        manifest, track_dir, groups = _track_target() if args.target == "track" else TARGETS[args.target]
    for g in groups:
        out = kn5.write_from_manifest(manifest, g, track_dir / f"{g}.kn5")
        k = kn5.read_kn5(out)
        nodes = k["root"]["children"]
        meshes = [n for n in nodes if n["cls"] == kn5.NODE_MESH]
        tris = sum(len(n["indices"]) // 3 for n in meshes)
        print(f"{out}  {out.stat().st_size / 1e6:.1f} MB  meshes={len(meshes)} dummies={len(nodes) - len(meshes)} "
              f"tris={tris} materials={len(k['materials'])} textures={len(k['textures'])}")

    if args.target == "track":
        from scripts.s1_roadside_j03 import build_from_clean_models
        from yabitsu import layouts
        files = [name for name in layouts.kn5_files("s1_up", track_dir=track_dir)
                 if (track_dir / name).is_file() and not name.endswith(("roadside.kn5", "_objects.kn5"))]
        report = build_from_clean_models(track_dir, files)
        counts = " ".join(f"{key}={row['triangles']}" for key, row in report.items())
        print(f"{track_dir / 'yabitsu_s1_roadside.kn5'}  三角形 {counts}")


if __name__ == "__main__":
    main()

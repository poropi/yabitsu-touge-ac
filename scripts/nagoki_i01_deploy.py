"""List, apply or undo the verified Nagoki trial delta on the Mac."""
import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from scripts.nagoki_i01 import BASE, digest, dump, package_inventory
from yabitsu.nagoki_start import read


def ledger_bytes(path, delta, package):
    """Preserve the old ledger and its evidence for every unrelated file."""
    text = path.read_text(encoding="utf-8")
    rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    header = rows[0]
    indexed = {row[0]: row for row in rows[1:]}
    for rel in delta:
        file = package / rel
        with file.open("rb") as stream:
            md5 = hashlib.file_digest(stream, "md5").hexdigest()
        row = [rel, str(file), "I01/I02 合格済み試験版", "Mac で照合",
               str(file.stat().st_size), md5]
        indexed[rel] = row + [""] * (len(header) - len(row))
    return ("\n".join("\t".join(row) for row in [header, *(indexed[k] for k in sorted(indexed))])
            + "\n").encode("utf-8")


def copy_atomic(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        shutil.copy2(source, temp)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def safe_path(base, rel):
    dest = (base / rel).resolve()
    if not dest.is_relative_to(base.resolve()) or dest != base.resolve() / rel:
        raise ValueError(f"変更先の相対パスが不正です: {rel}")
    return dest


def verified_trial(run):
    package = run / "yabitsu"
    seal = read(run / "verified_i01.json")
    before = read(run / "backup_i01.json")
    delta = seal["delta"]
    if not delta or package_inventory(package) != before | delta:
        raise ValueError("試験版が本番検査を通ったときのハッシュと一致しません")
    if digest(run / "ledger_i01.tsv") != seal["trial_ledger_sha256"]:
        raise ValueError("試験版台帳のハッシュが一致しません")
    for rel in delta:
        safe_path(package, rel)
    return package, before, delta, seal


def restore(base, ledger, backup, before, delta, old_ledger_hash, new_dirs):
    for rel in delta:
        dst = safe_path(base, rel)
        if rel in before:
            original = backup / "files" / rel
            if digest(original) != before[rel]:
                raise ValueError(f"控えのハッシュが一致しません: {rel}")
        elif dst.is_symlink():
            raise ValueError(f"新設ファイルがシンボリックリンクに変わりました: {rel}")
    if digest(backup / "ledger.tsv") != old_ledger_hash:
        raise ValueError("元の台帳の控えのハッシュが一致しません")
    for rel in delta:
        dst = safe_path(base, rel)
        if rel in before:
            copy_atomic(backup / "files" / rel, dst)
        else:
            dst.unlink(missing_ok=True)
    for rel in sorted(new_dirs, key=lambda path: len(Path(path).parts), reverse=True):
        dst = safe_path(base, rel)
        if dst.is_dir():
            dst.rmdir()
    copy_atomic(backup / "ledger.tsv", ledger)
    if package_inventory(base) != before or digest(ledger) != old_ledger_hash:
        raise ValueError("戻した完成品または台帳のハッシュが一致しません")


def apply(run, base, ledger):
    package, before, delta, seal = verified_trial(run)
    if package_inventory(base) != before or digest(ledger) != seal["base_ledger_sha256"]:
        raise ValueError("完成品または台帳が試験版の元になった版から変わりました")
    backup = run / "apply_backup"
    backup.mkdir()
    new_dirs = set()
    for rel in delta:
        dest = safe_path(base, rel)
        if rel in before:
            target = backup / "files" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, target)
        new_dirs.update(p.relative_to(base.resolve()).as_posix() for p in dest.parents
                        if p.is_relative_to(base.resolve()) and not p.exists())
    shutil.copy2(ledger, backup / "ledger.tsv")
    old_ledger_hash = digest(backup / "ledger.tsv")
    if old_ledger_hash != seal["base_ledger_sha256"] or any(
            digest(backup / "files" / rel) != before[rel] for rel in delta.keys() & before.keys()):
        raise ValueError("反映前の控えのハッシュが一致しません")
    updated = backup / "applied_ledger.tsv"
    updated.write_bytes(ledger_bytes(ledger, delta, package))
    receipt = {"before": before, "delta": delta, "old_ledger": old_ledger_hash,
               "new_ledger": digest(updated), "new_dirs": sorted(new_dirs)}
    dump(backup / "receipt.json", receipt)
    try:
        for rel in delta:
            copy_atomic(package / rel, safe_path(base, rel))
        copy_atomic(updated, ledger)
        if package_inventory(base) != before | delta or digest(ledger) != receipt["new_ledger"]:
            raise ValueError("反映後の完成品または台帳のハッシュが一致しません")
    except BaseException:
        restore(base, ledger, backup, before, delta, old_ledger_hash, new_dirs)
        raise


def revert(run, base, ledger):
    backup = run / "apply_backup"
    receipt = read(backup / "receipt.json")
    before, delta = receipt["before"], receipt["delta"]
    current = package_inventory(base)
    if (current == before and digest(ledger) == receipt["old_ledger"]
            and all(not safe_path(base, rel).exists() for rel in receipt["new_dirs"])):
        return
    # A terminated process may leave a mix of the old and trial hashes.
    if ({k: v for k, v in current.items() if k not in delta} !=
            {k: v for k, v in before.items() if k not in delta} or
            any(current.get(rel) not in (before.get(rel), sha) for rel, sha in delta.items()) or
            digest(ledger) not in (receipt["old_ledger"], receipt["new_ledger"])):
        raise ValueError("反映前後のどちらとも一致しない変更があるため戻せません")
    restore(base, ledger, backup, before, delta, receipt["old_ledger"], receipt["new_dirs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("list", "apply", "revert"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.step == "list":
        _, _, delta, _ = verified_trial(run)
        print("relative_path\tsha256")
        for rel, sha in sorted(delta.items()):
            print(f"{rel}\t{sha}")
        return
    ledger = BASE.parent / "ledger.tsv"
    with (BASE.parent / ".nagoki_i01.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.step == "apply":
            apply(run, BASE, ledger)
        else:
            revert(run, BASE, ledger)
    print("Mac の完成品と台帳を SHA-256 で照合しました")


if __name__ == "__main__":
    main()

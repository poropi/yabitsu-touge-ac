"""Send the verified Nagoki trial delta and restore its backup on the game PC."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from scripts.nagoki_i01 import digest
from scripts.nagoki_i01_deploy import safe_path

DEFAULT_TRACK = "yabitsu_codex_validation"
SHA = re.compile(r"[a-f0-9]{64}")
WINDOWS_PART = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.IGNORECASE)
INCOMING = "C:/Users/Public/nagoki_i01_incoming"
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3")
OPERATION_TIMEOUT = 20 * 60
CLEANUP_TIMEOUT = 60
PROGRESS_INTERVAL = 30
COMPLETE = b"NAGOKI_COMPLETE"


def windows_part(name):
    return (WINDOWS_PART.fullmatch(name) and not name.endswith(".")
            and not WINDOWS_DEVICE.fullmatch(name.split(".")[0]))


def read_plan(run, *, check_files):
    before = json.loads((run / "backup_i01.json").read_bytes())
    verified = json.loads((run / "verified_i01.json").read_bytes())["delta"]
    header, *records = (run / "send_i01.tsv").read_text(encoding="utf-8").splitlines()
    if header != "relative_path\tsha256" or not records:
        raise ValueError("send_i01.tsv の見出しまたはファイル一覧が不正です")
    delta, seen = {}, set()
    for record in records:
        rel, sep, sha = record.partition("\t")
        if not sep or not all(map(windows_part, rel.split("/"))) or rel.casefold() in seen or not SHA.fullmatch(sha):
            raise ValueError(f"send_i01.tsv の相対パスまたは SHA-256 が不正です: {rel}")
        seen.add(rel.casefold())
        delta[rel] = sha
    if delta != verified:
        raise ValueError("send_i01.tsv と試験版の検査結果が一致しません")

    plan = []
    for rel, sha in sorted(delta.items()):
        previous = before.get(rel)
        if previous is not None and not SHA.fullmatch(previous):
            raise ValueError(f"控えの SHA-256 が不正です: {rel}")
        row = {"path": rel, "before": previous or "-", "after": sha}
        if check_files:
            file = safe_path(run / "yabitsu", rel)
            old = safe_path(run / "before", rel)
            if not file.is_file() or digest(file) != sha:
                raise ValueError(f"試験版と送付一覧の SHA-256 が一致しません: {rel}")
            if (old.exists() if previous is None else not old.is_file() or digest(old) != previous):
                raise ValueError(f"控えのファイルと記録の SHA-256 が一致しません: {rel}")
        plan.append(row)
    return plan


def request(run, track, action):
    if track.lower() != DEFAULT_TRACK:
        raise ValueError(f"PC のコース名に指定できるのは {DEFAULT_TRACK} だけです（指定値 {track!r}）")
    plan = read_plan(run, check_files=action == "send")
    # Undo only needs the manifests, even if the local trial files went away.
    identity = [[row[key] for key in ("path", "before", "after")] for row in plan]
    tag = hashlib.sha256(json.dumps(identity).encode("ascii")).hexdigest()[:20]
    return {"action": action, "track": DEFAULT_TRACK, "tag": tag, "files": plan}


def run_command(command, deadline, activity, *, input_data=None):
    """Bound the command and its SSH child, while keeping progress visible in logs."""
    printed = 0

    def show_lines(lines):
        nonlocal printed
        for line in lines[printed:]:
            if line.strip() != COMPLETE:
                print(line.rstrip(b"\r").decode("ascii", errors="replace"), flush=True)
        printed = len(lines)

    if time.monotonic() >= deadline:
        raise ValueError(f"上限時間に達しました（{activity}）")
    stdin = subprocess.DEVNULL if input_data is None else subprocess.PIPE
    with subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, start_new_session=True,
                          env={**os.environ, "LC_ALL": "C"}) as process:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f"上限時間に達しました（{activity}）")
                try:
                    output, _ = process.communicate(input_data, timeout=min(remaining, PROGRESS_INTERVAL))
                except subprocess.TimeoutExpired as exc:
                    input_data = None
                    output = exc.output or b""
                    show_lines(output.split(b"\n")[:-1])
                    if time.monotonic() < deadline:
                        print(f"{activity}（続行中）", flush=True)
                else:
                    lines = output.splitlines()
                    show_lines(lines)
                    return process.returncode, lines
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def remote(bootstrap, payload, package):
    """Check and back up the track, stage files with scp, then verify and apply them."""
    encoded = base64.b64encode(bootstrap.encode("utf-16-le")).decode("ascii")
    ssh = ["ssh", "-T", *SSH_OPTIONS, "gpuwin", "powershell.exe", "-NoLogo", "-NoProfile",
           "-NonInteractive", "-EncodedCommand", encoded]
    script = base64.b64encode(Path(__file__).with_suffix(".ps1").read_bytes())
    deadline = time.monotonic() + OPERATION_TIMEOUT

    def call(phase, limit, activity):
        header = script + b"\n" + json.dumps({**payload, "action": phase}).encode("ascii") + b"\n"
        status, lines = run_command(ssh, limit, activity, input_data=header)
        if status or COMPLETE not in lines:
            raise ValueError(f"PC 側の処理が完了しませんでした（{activity}、ssh 終了コード {status}）")

    if payload["action"] == "unsend":
        call("unsend", deadline, "復元中")
        return

    attempt = f"incoming-{payload['tag']}-{uuid.uuid4().hex}"
    payload = {**payload, "attempt": attempt}
    print("PC 側で事前確認・控え作成中", flush=True)
    try:
        call("prepare", deadline, "PC 側で事前確認・控え作成中")
        print("控え済み", flush=True)
        total = len(payload["files"])
        for index, row in enumerate(payload["files"], 1):
            path = row["path"]
            activity = f"{index}/{total} 個目を送付中 {path}"
            print(activity, flush=True)
            destination = f"gpuwin:{INCOMING}/{attempt}/files/{path}"
            status, _ = run_command(["scp", "-B", "-q", *SSH_OPTIONS, str(package / path), destination],
                                    deadline, activity)
            if status:
                raise ValueError(f"ファイル送付に失敗しました（{path}、scp 終了コード {status}）")
        print("PC 側で受け取ったファイルを照合中", flush=True)
        call("apply", deadline, "PC 側で照合・差し替え中")
    except (OSError, ValueError, KeyboardInterrupt):
        # Also clean up if SSH disconnected before the server could confirm preparation or apply.
        try:
            call("cleanup", time.monotonic() + CLEANUP_TIMEOUT, "PC 側で受け取りフォルダを削除中")
        except (OSError, ValueError) as exc:
            print(f"受け取りフォルダの削除を確認できませんでした（{attempt}） {exc}", file=sys.stderr, flush=True)
        raise
    print("差し替え済み", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("send", "unsend"))
    parser.add_argument("run", type=Path)
    parser.add_argument("track", nargs="?", default=DEFAULT_TRACK)
    parser.add_argument("--bootstrap", required=True, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        run = args.run.resolve()
        payload = request(run, args.track, args.action)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    try:
        remote(args.bootstrap, payload, run / "yabitsu")
    except (OSError, ValueError) as exc:
        message = f"{exc}\n"
        if args.action == "send":
            message += "PC 側に送付時の控えがあれば、同じ引数で unsend_i01.sh を流すと戻せます。\n"
        parser.exit(1, message)
    print(f"{payload['track']} の SHA-256 を照合しました")


if __name__ == "__main__":
    main()

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from scripts.nagoki_i01 import digest
from scripts import nagoki_i01_send as send


@pytest.fixture
def trial(tmp_path):
    run = tmp_path / "build_i01.test"
    before, package = run / "before", run / "yabitsu"
    for folder in (before, package / "extension" / "parts"):
        folder.mkdir(parents=True)
    (before / "old.kn5").write_bytes(b"before")
    (package / "old.kn5").write_bytes(b"trial\0\r\n")
    (package / "extension/parts/add.ini").write_bytes(bytes(range(256)))
    old = {"old.kn5": digest(before / "old.kn5")}
    delta = {rel: digest(package / rel) for rel in ("old.kn5", "extension/parts/add.ini")}
    (run / "backup_i01.json").write_text(json.dumps(old))
    (run / "verified_i01.json").write_text(json.dumps({"delta": delta}))
    (run / "send_i01.tsv").write_text("relative_path\tsha256\n" + "".join(f"{p}\t{h}\n" for p, h in delta.items()))
    return run


def test_send_plan_checks_tsv_and_actual_files(trial):
    rows = send.read_plan(trial, check_files=True)
    assert [row["path"] for row in rows] == ["extension/parts/add.ini", "old.kn5"]
    assert rows[0]["before"] == "-"
    assert rows[1]["before"] == digest(trial / "before/old.kn5")
    (trial / "yabitsu/old.kn5").write_bytes(b"changed")
    with pytest.raises(ValueError, match="old.kn5"):
        send.read_plan(trial, check_files=True)


def test_send_plan_rejects_case_duplicates_and_tsv_differences(trial):
    tsv = trial / "send_i01.tsv"
    original = tsv.read_text()
    tsv.write_text(original + original.splitlines()[1].upper() + "\n")
    with pytest.raises(ValueError, match="OLD.KN5"):
        send.read_plan(trial, check_files=True)
    tsv.write_text("\n".join(original.splitlines()[:2]) + "\n")
    with pytest.raises(ValueError, match="send_i01.tsv"):
        send.read_plan(trial, check_files=True)


@pytest.mark.parametrize("target", ["..", "./yabitsu", "yabitsu;exit", "yabitsu/a"])
def test_unsafe_track_name_is_rejected(trial, target):
    with pytest.raises(ValueError, match="コース名"):
        send.request(trial, target, "send")


@pytest.mark.parametrize("action", ["send", "unsend"])
@pytest.mark.parametrize("target", ["yabitsu", "YABITSU", "yabitsu_test", ""])
def test_other_track_names_are_rejected(trial, action, target):
    with pytest.raises(ValueError, match="コース名"):
        send.request(trial, target, action)


@pytest.mark.parametrize("action", ["send", "unsend"])
def test_validation_track_is_case_insensitive(trial, action):
    payload = send.request(trial, "YABITSU_CODEX_VALIDATION", action)
    assert payload["track"] == "yabitsu_codex_validation"


def test_remote_send_failure_shows_recovery(trial, monkeypatch, capsys):
    def fail_remote(*args):
        raise ValueError("送付失敗")

    monkeypatch.setattr(send, "remote", fail_remote)
    monkeypatch.setattr("sys.argv", ["nagoki_i01_send", "send", str(trial), "--bootstrap", "test"])
    with pytest.raises(SystemExit, match="1"):
        send.main()
    error = capsys.readouterr().err
    assert "送付失敗" in error
    assert "同じ引数で unsend_i01.sh" in error


def test_command_timeout_reports_progress(monkeypatch, capsys):
    monkeypatch.setattr(send, "PROGRESS_INTERVAL", 0.1)
    command = [sys.executable, "-u", "-c", "import time; print('started'); time.sleep(30)"]
    with pytest.raises(ValueError, match="上限時間.*テスト送付中"):
        send.run_command(command, time.monotonic() + 0.6, "テスト送付中")
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("started") == 1
    assert "テスト送付中（続行中）" in lines


def test_local_powershell_transfer_and_recovery(trial, tmp_path, monkeypatch, capfd):
    pwsh = os.environ.get("NAGOKI_TEST_POWERSHELL") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("pwsh is unavailable for local transaction testing")

    # The SSH stand-in executes the actual EncodedCommand in local PowerShell,
    # substituting the Windows paths and process status.
    work = Path("export/compare/nagoki/start/integrate/work")
    shell = (work / "send_i01.sh").read_text()
    bootstrap = shell.split("<<'POWERSHELL'\n", 1)[1].split("\nPOWERSHELL", 1)[0]
    ac_content = tmp_path / "Program Files (x86)/Assetto Corsa/content"
    incoming = tmp_path / "nagoki_i01_incoming"
    cm_launched = tmp_path / "cm-launched"
    backup_root = ac_content / ".nagoki_i01_backups"
    target = ac_content / "tracks/yabitsu_codex_validation"
    target.mkdir(parents=True)
    extra = target / "other.ini"
    extra.write_bytes(b"outside")
    (target / "old.kn5").write_bytes(b"different")
    (target / "extension/parts").mkdir(parents=True)
    new_file = target / "extension/parts/add.ini"
    new_file.write_bytes(b"not part of the test")
    process_override = """function Get-Process {
        param($Name)
        if ($env:NAGOKI_TEST_AC_RUNNING -eq '1' -and $Name -contains 'acs') { 'acs' }
        if ($Name -contains 'Content Manager' -and ($env:NAGOKI_TEST_CM_RUNNING -eq '1' -or
            [IO.File]::Exists('__CM_LAUNCHED__'))) { 'Content Manager' }
    }
    """.replace("__CM_LAUNCHED__", str(cm_launched))
    windows_content = r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content"
    windows_incoming = r"C:\Users\Public\nagoki_i01_incoming"
    fake_ssh = tmp_path / "ssh"
    fake_ssh.write_text(f"""#!{sys.executable}
import base64
import os
import sys

bootstrap = base64.b64decode(sys.argv[-1]).decode("utf-16-le")
bootstrap = {process_override!r} + bootstrap.replace({windows_content!r}, {str(ac_content)!r})
bootstrap = bootstrap.replace({windows_incoming!r}, {str(incoming)!r})
encoded = base64.b64encode(bootstrap.encode("utf-16-le")).decode("ascii")
os.execvp({pwsh!r}, [{pwsh!r}, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded])
""")
    fake_ssh.chmod(0o755)
    scp_log = tmp_path / "scp.log"
    fake_scp = tmp_path / "scp"
    fake_scp.write_text(f"""#!{sys.executable}
import os
from pathlib import Path
import shutil
import sys

source, destination = sys.argv[-2:]
relative = destination.removeprefix("gpuwin:C:/Users/Public/nagoki_i01_incoming/")
assert relative != destination, destination
path = Path({str(incoming)!r}) / relative
assert path.parent.is_dir(), path.parent
tag = relative.split("/", 1)[0].split("-")[1]
assert (Path({str(backup_root)!r}) / ("yabitsu_codex_validation-" + tag) / "receipt.json").is_file()
with Path({str(scp_log)!r}).open("a") as log:
    print(relative, file=log)
shutil.copyfile(source, path)
fault = os.environ.get("NAGOKI_TEST_TRANSFER_FAULT")
if fault == "corrupt":
    path.write_bytes(b"partial")
elif fault == "extra":
    path.with_name("unexpected.dat").write_bytes(b"extra")
elif fault == "link":
    path.with_name("unexpected").symlink_to({str(target)!r}, target_is_directory=True)
elif fault == "modified":
    (Path({str(target)!r}) / "old.kn5").write_bytes(b"changed after preflight")
elif fault == "running":
    Path({str(cm_launched)!r}).touch()
elif fault == "interrupted":
    sys.exit(1)
""")
    fake_scp.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    def execute(op):
        args = ["bash", str(work / f"{op}_i01.sh"), str(trial)]
        return subprocess.run(args, capture_output=True, text=True, timeout=30)

    for action in ("send", "unsend"):
        payload = send.request(trial, send.DEFAULT_TRACK, action)
        for invalid in ("yabitsu", "YABITSU", "yabitsu_test", ""):
            with pytest.raises(ValueError, match="完了しませんでした"):
                send.remote(bootstrap, {**payload, "track": invalid}, trial / "yabitsu")
            assert "Only yabitsu_codex_validation" in capfd.readouterr().err
    assert not backup_root.exists()

    monkeypatch.setenv("NAGOKI_TEST_CM_RUNNING", "1")
    for action in ("send", "unsend"):
        running = execute(action)
        assert running.returncode != 0 and "Content Manager is running" in running.stderr
    assert not backup_root.exists()
    monkeypatch.delenv("NAGOKI_TEST_CM_RUNNING")

    mismatch = execute("send")
    assert mismatch.returncode != 0
    assert "old.kn5" in mismatch.stdout and "extension/parts/add.ini" in mismatch.stdout, mismatch.stderr
    assert not any(backup_root.glob("*/"))
    assert (target / "old.kn5").read_bytes() == b"different"
    assert new_file.read_bytes() == b"not part of the test"

    new_file.unlink()
    new_file.parent.rmdir()
    new_file.parent.parent.rmdir()
    (target / "old.kn5").write_bytes(b"before")
    monkeypatch.setenv("NAGOKI_TEST_AC_RUNNING", "1")
    running = execute("send")
    assert running.returncode != 0 and "Assetto Corsa is running" in running.stderr
    assert not any(backup_root.glob("*/"))
    assert not scp_log.exists()
    monkeypatch.delenv("NAGOKI_TEST_AC_RUNNING")

    backup = backup_root / f"yabitsu_codex_validation-{send.request(trial, send.DEFAULT_TRACK, 'unsend')['tag']}"
    backup_mtime = None
    for fault, detail in (("interrupted", "scp"), ("corrupt", "SHA-256 mismatch (after)"),
                          ("extra", "Unexpected file"), ("link", "Reparse point"),
                          ("running", "Content Manager is running"),
                          ("modified", "SHA-256 mismatch (before)")):
        monkeypatch.setenv("NAGOKI_TEST_TRANSFER_FAULT", fault)
        failed = execute("send")
        assert failed.returncode != 0 and detail in failed.stdout + failed.stderr, failed
        assert incoming.is_dir() and not list(incoming.iterdir())
        assert not new_file.exists()
        expected = b"changed after preflight" if fault == "modified" else b"before"
        assert (target / "old.kn5").read_bytes() == expected
        (target / "old.kn5").write_bytes(b"before")
        cm_launched.unlink(missing_ok=True)
        receipt_mtime = (backup / "receipt.json").stat().st_mtime_ns
        if backup_mtime is None:
            backup_mtime = receipt_mtime
        assert receipt_mtime == backup_mtime
    monkeypatch.delenv("NAGOKI_TEST_TRANSFER_FAULT")

    legacy = backup_root / (".temp-" + "a" * 32)
    (legacy / "stage/extension/parts").mkdir(parents=True)
    (legacy / "stage/extension/parts/add.ini").touch()
    unrelated = backup_root / (".temp-" + "b" * 32)
    (unrelated / "stage").mkdir(parents=True)
    (unrelated / "stage/unrelated.kn5").touch()
    stale = incoming / ("incoming-" + "c" * 20 + "-" + "d" * 32)
    stale.mkdir()
    owner = stale / ".nagoki-i01-owner"
    owner.write_text(stale.name)
    two_days_ago = time.time() - 2 * 24 * 60 * 60
    os.utime(owner, (two_days_ago, two_days_ago))
    unowned = incoming / ("incoming-" + "e" * 20 + "-" + "f" * 32)
    unowned.mkdir()

    applied = execute("send")
    assert applied.returncode == 0, (applied.stdout, applied.stderr)
    assert "控え済み" in applied.stdout and "送付中" in applied.stdout
    assert "照合中" in applied.stdout and "差し替え済み" in applied.stdout
    assert applied.stdout.index("控え済み") < applied.stdout.index("送付中")
    assert applied.stdout.index("送付中") < applied.stdout.index("照合中") < applied.stdout.index("差し替え済み")
    assert not legacy.exists() and unrelated.is_dir()
    assert list(incoming.iterdir()) == [unowned]
    assert (target / "old.kn5").read_bytes() == b"trial\0\r\n"
    assert new_file.read_bytes() == bytes(range(256))
    assert extra.read_bytes() == b"outside"
    assert execute("send").returncode != 0
    monkeypatch.setenv("NAGOKI_TEST_AC_RUNNING", "1")
    running = execute("unsend")
    assert running.returncode != 0 and "Assetto Corsa is running" in running.stderr
    monkeypatch.delenv("NAGOKI_TEST_AC_RUNNING")

    # A changed file aborts undo without restoring even the other files.
    new_file.write_bytes(b"externally changed")
    rejected = execute("unsend")
    assert rejected.returncode != 0 and "extension/parts/add.ini" in rejected.stdout
    assert (target / "old.kn5").read_bytes() == b"trial\0\r\n"
    new_file.write_bytes(bytes(range(256)))
    undone = execute("unsend")
    assert undone.returncode == 0, (undone.stdout, undone.stderr)
    assert (target / "old.kn5").read_bytes() == b"before"
    assert not (target / "extension").exists()

    # Restore after interruption halfway through replacing the files.
    new_file.parent.mkdir(parents=True)
    new_file.write_bytes(bytes(range(256)))
    undone = execute("unsend")
    assert undone.returncode == 0, (undone.stdout, undone.stderr)
    assert (target / "old.kn5").read_bytes() == b"before"
    assert not (target / "extension").exists()
    assert extra.read_bytes() == b"outside"

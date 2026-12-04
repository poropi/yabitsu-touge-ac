"""PreToolUse（Bash）：Codex への依頼（codex exec）を、Blender が落ちる出し方・止まる出し方で出そうとしたら止める。

2026-11-20、sol への依頼 53 を `codex exec -s workspace-write` で出し、全体のテストを流させたところ Blender が 3 回落ちた。
ユーザー「Blender を開こうとしていましたね？直接開かないとエラーになるって学習しませんでしたか？」
（メモ blender-never-sandboxed）。もう一つ、`< /dev/null` を付けずに裏で流すと入力待ちで止まる（Vault Projects/yabitsu-touge-ac.md）。

止める（exit 2）とき：サンドボックスありの出し方で、依頼文（命令の中の文と、命令が名前を出した .md/.txt）に
テスト・Blender・組み立ての言葉がある。同じ命令をもう一度実行したら通す（見比べだけの依頼などで、本当にサンドボックスでよいとき）。
文脈に足すだけ（止めない）とき：`< /dev/null` が無い。
"""
import json
import os
import re
import sys
import time
from pathlib import Path

STATE = Path(__file__).with_name(".codex_exec_state.json")
CODEX = re.compile(r"(?:^|[;&|(\n])\s*(?:(?:nohup|time|caffeinate(?:\s+-\w+)*|env(?:\s+\w+=\S+)*)\s+)?codex\s+exec\b")   # 命令として出すときだけ
QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n.*?\n\s*\1\s*(?:\n|$)", re.S)
UNSANDBOXED = re.compile(r"--dangerously-bypass-approvals-and-sandbox|(?:-s|--sandbox)[\s=]+danger-full-access|--yolo\b")
SANDBOXED = re.compile(r"(?:-s|--sandbox)[\s=]+(?:workspace-write|read-only)|--full-auto\b")
RISKY = re.compile(r"pytest|blender|bpy|\.blend\b|track_blender|make_kn5|track_build_manifest|dress_build|dress_mountain|"
                   r"forest_build|horizon_build|組み立て|テスト|焼き付け|ベイク|描画|レンダ", re.I)
FILES = re.compile(r"[^\s'\"<>|;&]+\.(?:md|txt)\b")


def request_text(cmd, cwd):
    """命令そのものと、命令が名前を出した依頼文ファイルの中身をつなげて返す。読めなかったファイルの名前も返す。"""
    parts, missing = [cmd], []
    bases = [Path(cwd)]
    m = re.search(r"(?:-C|--cd)[\s=]+(['\"]?)([^\s'\"]+)\1", cmd)
    if m:
        bases.insert(0, Path(m.group(2)))
    if os.environ.get("CLAUDE_PROJECT_DIR"):
        bases.append(Path(os.environ["CLAUDE_PROJECT_DIR"]))
    for name in FILES.findall(cmd):
        cands = [Path(name)] if Path(name).is_absolute() else [b / name for b in bases]
        for p in cands:
            try:
                if p.is_file() and p.stat().st_size < 2_000_000:
                    parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                    break
            except OSError:
                pass
        else:
            missing.append(name)
    return "\n".join(parts), missing


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    cmd = (data.get("tool_input") or {}).get("command") or ""
    if not CODEX.search(QUOTED.sub("''", HEREDOC.sub("\n", cmd))):   # echo・grep の文字やヒアドキュメントの中の codex exec は見ない
        return 0
    notes = []
    if not re.search(r"(?<![<0-9])<(?![<(])", QUOTED.sub("''", cmd)):   # 標準入力を何もつないでいない（< /dev/null も < prompt.txt も無い）
        notes.append("`< /dev/null` が付いていない。裏で流すと Codex が入力待ちのまま止まる（付けて出し直す）。")

    sandboxed = bool(SANDBOXED.search(cmd)) or not UNSANDBOXED.search(cmd)   # 何も書かないと ~/.codex/config.toml の既定（サンドボックスあり）
    if sandboxed:
        text, missing = request_text(cmd, data.get("cwd") or ".")
        words = sorted({m.group(0).lower() for m in RISKY.finditer(text)})
        if words or missing:
            try:
                state = json.loads(STATE.read_text(encoding="utf-8"))
            except Exception:
                state = {}
            now = time.time()
            state = {k: v for k, v in state.items() if now - v < 3600}
            key = (data.get("session_id") or "") + "|" + cmd
            if key in state:                       # 2 回目：本当にサンドボックスでよいと判断して出し直した
                del state[key]
                STATE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            else:
                state[key] = now
                STATE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
                why = ("依頼文に「" + "・".join(words[:8]) + "」があります。") if words else \
                      ("依頼文のファイル（" + "・".join(missing[:3]) + "）が見つからず、中身を確かめられません。")
                print("【Codex をサンドボックスの中で出そうとしています】" + why +
                      "このリポジトリのテスト一式と組み立ては Blender を起動し、Blender はサンドボックスの中では落ちます"
                      "（2026-11-20 に 3 回落ちた。メモ blender-never-sandboxed）。\n"
                      "- テスト・組み立て・Blender を使う依頼なら：`-s ...` を外し、"
                      "`--dangerously-bypass-approvals-and-sandbox` を付けて出し直す（いつもの出し方）。\n"
                      "- 見比べだけ（画像を見て書くだけ）でサンドボックスのままでよいなら：依頼文で Blender を起動するテストを名前で除外したうえで、"
                      "同じ命令をもう一度実行する。" + ("\n" + "\n".join(notes) if notes else ""), file=sys.stderr)
                return 2
    if notes:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                                 "additionalContext": "【Codex の出し方】" + " ".join(notes)}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

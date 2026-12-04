#!/usr/bin/env python3
"""Stop フック：完了条件を満たすまで Claude にターンを終えさせない。

状態ファイル .claude/hooks/goal_state.json（無ければ何もしない）:
{
  "active": true,                 # この見張りを有効にする
  "goal": "完了条件の文",
  "remaining": ["残りの作業", ...],  # 空なら完了とみなす
  "done": false,                  # true で完了（止まってよい）
  "waiting_user": "",             # ユーザーにしかできない事を待つときだけ、その理由を書く
  "waiting_process": ""           # 裏で流している長い処理（例 "gh release create"）。動いている間は止まってよい
}

止まってよいのは次のときだけ:
- 状態ファイルが無い／active が false／done が true／remaining が空
- Codex（codex exec）か waiting_process に書いた処理が裏で動いていて、終わりの知らせを待っているとき
- waiting_user に理由が書いてあるとき（理由をユーザーに表示する）
"""
import json
import os
import subprocess
import sys
from pathlib import Path

STATE = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2])) / ".claude/hooks/goal_state.json"


def running(pattern):
    try:
        return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
    except Exception:
        return False


def main():
    try:
        json.load(sys.stdin)
    except Exception:
        pass
    if not STATE.is_file():
        return
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except Exception as e:
        print(json.dumps({"systemMessage": f"goal_state.json を読めません（{e}）。見張りは働いていません。"}, ensure_ascii=False))
        return
    remaining = [r for r in state.get("remaining", []) if str(r).strip()]
    if not state.get("active") or state.get("done") or not remaining:
        return
    waiting = str(state.get("waiting_user", "")).strip()
    if waiting:
        print(json.dumps({"systemMessage": f"ユーザーの操作待ち：{waiting}"}, ensure_ascii=False))
        return
    waiting_process = str(state.get("waiting_process", "")).strip()
    if running("codex exec") or (waiting_process and running(waiting_process)):
        return
    reason = ("まだ完了していません。止まらずに続けてください。\n"
              f"完了条件：{state.get('goal', '')}\n"
              "残りの作業：\n" + "\n".join(f"- {r}" for r in remaining) + "\n"
              f"終わった作業は {STATE} の remaining から消し、全部終わったら done を true にする。"
              "ユーザーにしかできない事（ゲームを閉じてもらう等）を待つときだけ waiting_user に理由を書く。"
              "裏で流している長い処理を待つときは waiting_process にその処理の名前（pgrep -f で探せる文字）を書く。")
    print(json.dumps({"decision": "block", "reason": reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()

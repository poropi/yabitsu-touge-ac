---
name: codex-request
description: このコース（yabitsu-touge-ac）で Codex（gpt-6.2-sol・gpt-6.2-astra）に 3D モデルの形づくり・コードの直し・配置の直しを頼むときに使う。依頼文を書く・codex exec で出す・終わりの知らせを受けて伝える、のどの段でも読む。「Codex に頼んで」「sol に」「astra に」「依頼して」と言われたとき。
---

# Codex への依頼（ヤビツ峠）

依頼の決まりはメモ 5 つに分かれていた。ここにまとめる：codex-makes-models・codex-code-by-astra・
codex-request-with-target-image・user-checks-codex-fixes・blender-never-sandboxed。

## 1. 誰に頼むか

| 頼む内容 | 相手 |
|---|---|
| 写真に写る物の 3D の形・作り直し（石碑・看板・草木など） | `gpt-6.2-astra`（自分では作らない） |
| コード（組み込み・配置・地形・検査） | まず `gpt-6.2-sol` |
| 同じ件で sol が **2 回だめ**だった | `gpt-6.2-astra` に切り替え、切り替えたことをユーザーに言う |

- 「だめ」はユーザーの不合格と、自分の確認で差し戻した回の両方を数える。
- 回数は Vault の `Projects/yabitsu-touge-ac.md` に「W01（sol 1 回目）不合格」のように書いて数える。依頼の前に、その件の回数をノートで確かめる。
- 形づくりは対象を 1 つに絞り、作り直す前と後の見比べの絵を付けさせる。配置は頼まれるまでしない。

## 2. 依頼文を書く前に：正解の絵

数値の条件だけで頼まない（2026-12-01 の W01 は「横の動き 0.4 m 以下」とだけ書いて悪化した）。

1. どちらが正しいか（作り込んだ側か、元の側か）を写真で決める。
2. 正解を絵にする：上から見た写真か実物の写真に、正解の線・位置を描き込み、凡例と直す範囲（赤枠）を添える。
   - **ユーザーが正解の画像を渡したときは、それを下地にする**（国土地理院の写真を引き伸ばすと滲む）。
3. 動かしてはいけない物を名前で挙げる。
4. 新しい物の形を頼むときは、その物が写っているストリートビューの URL を必ず添える。

## 3. 依頼文

ひな形は [templates/request.md](templates/request.md)。置き場は、その作業の `export/<作業名>/`（または `export/<作業名>/work/`）に
`codex_request_<番号>_<短い名前>.md`。番号は同じ作業の続き番号（例 `w06`、`t02`、`r06`）。

必ず入れるもの（ひな形の順）：
- 作業フォルダ・出力フォルダ・ファイル名の頭
- **正解の絵を最初に開いて見ること**
- 変えない物
- 確かめ方：直した所だけでなく全部。前後で違う部品を全部一覧にし、意図しない変化は直してから報告させる
- 組み立て：試し版は Mac の完成品の写し（`cp -c`）に作る。完成品・ゲーム PC には入れない。コミットしない
- 報告：最初の 3 行に結論・悪化の有無・残った点

## 4. 出す

いつもの形（Blender が起動しうるので、サンドボックスは外す。`< /dev/null` が無いと入力待ちで止まる）：

```sh
codex exec -m gpt-6.2-sol -c model_reasoning_effort=high --dangerously-bypass-approvals-and-sandbox \
  -C /Users/poropi/Documents/develop/yabitsu-touge-ac \
  -o export/<作業名>/codex_<番号>_last.txt \
  "export/<作業名>/codex_request_<番号>_<名前>.md を読み、先に正解の絵 <絵の名前> を開いて見てから、そこに書かれた作業を最後まで行ってください。直した所以外も全部確かめることが必須です。説明と報告は日本語で。" \
  < /dev/null > export/<作業名>/codex_<番号>.log 2>&1
```

- Bash の `run_in_background: true` で出す。
- `-o` には、Codex に書かせる報告（`codex_report_<番号>.md`）とは**別の名前**を渡す（同じだと最後の一言で上書きされる）。
- 出したら、記録（`.log`）に `session id:` が出たのを見てから「依頼中」と言う。見る前に言わない。
- 待つ間は `.claude/hooks/goal_state.json` の `waiting_process` に `codex exec` と書く（Stop フックが待ちを許す）。
- 見比べだけ（画像を見て書くだけ）の依頼はサンドボックスのままでもよい。そのときは `-s read-only` で出し、依頼文で Blender を起動するテストを名前で除外する。`codex_exec_guard.py` が一度止めるので、同じ命令をもう一度実行する。

## 5. 終わったら

- 報告（`codex_report_<番号>.md`）と `codex_<番号>_last.txt` を読み、要点・変えたファイル・確認画像の場所をユーザーに伝える。
- **確認（組み立て・比較の描画・写真との照合）はユーザーがする。** 頼まれない限り自分で回さない。
- Vault の `Projects/yabitsu-touge-ac.md` に、依頼の番号・相手・ファイルの場所・結果を書く（obsidian-memory skill）。
- 不合格になったら回数を 1 つ増やし、2 回目なら astra へ。3 回目は同じ流れを繰り返さず、先に何を変えるかを言う（メモ third-try-different-method）。

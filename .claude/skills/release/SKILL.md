---
name: release
description: ヤビツ峠コースの新しい版（v0.0.x）を配る手順。README・zip の説明書の更新、package_release で 2 つの zip を作る、中身の照合、コミット・push・タグ・GitHub のリリース。ユーザーが /release と打ったときだけ使う。
disable-model-invocation: true
argument-hint: <版 例 0.0.6>
---

# 新しい版を配る（v$ARGUMENTS）

外に出る作業（push・タグ・リリース）を含む。**段ごとに止めてユーザーに見せ、OK をもらってから次へ進む。**
タグとリリースは、ユーザーが「公開して」と言ってから作る。

## 0. 始める前に

- `.claude/hooks/goal_state.json` に完了条件と残りの段を書く。
- 配るコースが **この Mac の `export/ac_tracks/yabitsu/`** にそろっているか確かめる。ゲーム PC にしか無い物があれば、先に Mac へ持ってくる（メモ mac-holds-complete-course）。
- 前の版のタグ（`git tag`）と、前の版から入った変更（`git log v<前の版>..HEAD --oneline`、Vault `Projects/yabitsu-touge-ac.md`）を読む。

## 1. 文を直す（見せて止まる）

- `README.md`：「最新版」の版と日付、「いまの状態（v$ARGUMENTS）」の変更点と「わかっていること」、ディスクの大きさ、重さの値をどの版で測ったか。
- `scripts/package_release.py` の `README`（zip の説明書）：同じ変更点・わかっていること。英語の段も合わせる。
- `pyproject.toml` の `version`：**v0.0.5 のときは直さず 0.0.4 のまま**だった（2026-12-04 に気づいた）。合わせるかどうかをユーザーに聞いてから直す。
- 書いたら、差分をユーザーに見せて止まる。

## 2. zip を作る

```sh
uv run pytest -q tests/test_package_release.py
uv run python -m scripts.package_release $ARGUMENTS export/ac_tracks/yabitsu
```

- 2 つ目の引数（コースの場所）は必ず渡す。渡さないと `config.TRACK_DIR` を読み、Mac では `C:\...` という名前の別のフォルダを見にいく。
- できるのは `export/release/yabitsu-touge-ac-v$ARGUMENTS-part1.zip`（大部分）と `-part2.zip`（`yabitsu_main.kn5`・`yabitsu_trees_light.kn5`）。
- **どちらも 2GiB（2,147,483,648 バイト）未満**か確かめる。超えたら、part2 に回す物（`PART2`）を変える案をユーザーに出す。
- 配らない物が入っていないか：`s1_landscape`、`extension/parked_cars/`（他人の車のデータ）。

## 3. 中身を照合する（見せて止まる）

- 2 つの zip を空のフォルダに展開し、`content/tracks/yabitsu/` を Mac の完成品と 1 ファイルずつハッシュで比べる。
  一致しないのは 12 個の `ui_track.json`（版と作者を書き足すため）だけのはず。それ以外の違い・足りない物・余計な物を全部挙げる。
- ファイル数（v0.0.5 の zip 2 つ合わせて 436＝完成品と一致 424＋ui 12）とレイアウト 12 個を数える。
  完成品のフォルダを数えると `.DS_Store` の分だけ多い（2026-12-04 は 437）。`package_release` は `.DS_Store` を入れないので、比べるときは除いて数える。
- 大きさと sha256 を書き出して、ユーザーに見せる。

## 4. コミットと push（OK をもらってから）

- 入れる物だけを名前で `git add` する（`git add -A` は使わない）。`.DS_Store`・`.playwright-mcp/`・`export/`・控えの `.blend` を入れない。
- コミットのメッセージは `release: v$ARGUMENTS ...`（前の版と同じ形）。
- 作業ブランチを push し、main を早送りで合わせて push する（v0.0.5 と同じ）。

## 5. タグとリリース（「公開して」と言われてから）

```sh
git tag -a v$ARGUMENTS -m "v$ARGUMENTS" && git push origin v$ARGUMENTS
gh release create v$ARGUMENTS export/release/yabitsu-touge-ac-v$ARGUMENTS-part1.zip export/release/yabitsu-touge-ac-v$ARGUMENTS-part2.zip \
  --title "v$ARGUMENTS" --notes-file <変更点を書いたファイル> --latest
```

- 上げるのに時間がかかる。裏で流すなら `goal_state.json` の `waiting_process` に `gh release create` と書く。
- 終わったら 2 つを落とし直し、sha256 が元と一致するか確かめる。

## 6. 記録

- Vault の `Projects/yabitsu-touge-ac.md` に、版・日付・zip の大きさと sha256・リリースの URL・確かめたことを書く（obsidian-memory skill）。
- `goal_state.json` を `done: true` にする。

# ヤビツ峠（Assetto Corsa コース）

神奈川県の県道70号（秦野清川線）、名古木からヤビツ峠を越えて宮ヶ瀬北原までの約 29.9km を、地図・標高データ・ストリートビューをもとに Assetto Corsa のコースとして作るプロジェクトです。

> **このコースとデータは、自由に使ってください。** 走る・改造する・別のコースや MOD に組み込む・再配布する・研究や学習に使う、どれも連絡や許可は要りません。
> ただし、**作者は著作権とライセンスを放棄していません**（パブリックドメインや CC0 ではありません）。使うときは、作者名とこのリポジトリの表示・販売しないこと・出典を残すことだけ守ってください。くわしくは [ライセンス](#ライセンス) へ。

最新版：**v0.0.13**（2026-12-29）

## ブラウザーで見る・気になった所を教える

**[コース Viewer を開く](https://yabitsu-viewer.poropi.workers.dev/)**：ゲームが無くても、全線（約 29.9km）をブラウザーで見て回れます。

「実物と違う」「形や色がおかしい」「ここが良い」「こうしてほしい」など、どんな小さな事でも、ぜひ教えてください。

1. 気になる所で、黄色い「ここで止めて指摘する」を押す
2. 絵に印を付けて、気づいた事を書いて送る（場所と画面の絵は、自動で付きます）

- 「昼」「夜」のボタンで、夜の様子（菜の花台からの夜景など）も見られます
- 見るだけなら、登録は要りません。送るときだけ、GitHub のアカウントでログインします
- 送った文と絵は、[Issues](https://github.com/poropi/yabitsu-touge-ac/issues) に公開されます。名前や電話番号などは書かないでください
- PC の新しい Chrome か Edge で開いてください。1 か所で約 100MB 読み込むので、Wi-Fi などでの利用をおすすめします

## 見どころ

道ぎわの物は、ストリートビューと地図を見ながら 1 つずつ作っています。

### v0.0.13 で変わった所

![まん中の縁石](docs/images/v0.0.13/1_kerb.jpg)
**まん中の縁石**：27.2〜27.8km。山形のブロックが道のまん中に並んでいます。乗り上げると車が振動します。

![作り直した路面](docs/images/v0.0.13/2_road_surface.jpg)
**作り直した路面**：14.2km 付近。舗装・側溝・線を、全線で作り直しました。

![唐沢キャンプ場の入口](docs/images/v0.0.13/3_karasawa_camp.jpg)
**唐沢キャンプ場の入口**：25.5km 付近。門・看板・切り株と、奥の場内を作りました。

![ヤビツ峠の階段の下](docs/images/v0.0.13/4_pass_pavement.jpg)
**ヤビツ峠の階段の下**：11.8km 付近。れんが色の舗装を、バス停の前まで 1 枚につなげました。

![菜の花台のトイレの前](docs/images/v0.0.13/5_nanohanadai_toilet.jpg)
**菜の花台のトイレの前**：白い壁・スロープ・手すりを、実際の形に合わせて作り直しました。

![菜の花台の観光客](docs/images/v0.0.13/6_nanohanadai_visitors.jpg)
**菜の花台の観光客**：アニメ調の 16 人に替えました。

![山道](docs/images/v0.0.13/7_trail.jpg)
**山道**：土・落ち葉・石・丸太の段の道にしました。

<sub>この 7 枚は、開発用の「コース Viewer」の画面です。ゲームとは光の感じが少し違い、車は写っていません。</sub>

## ダウンロード（Assetto Corsa の MOD）

**[最新版のダウンロード（Releases）](https://github.com/poropi/yabitsu-touge-ac/releases/latest)** から `yabitsu-touge-ac-v<版>.7z` を落とし（新しい Windows 11 はそのまま開けます。開けないときは無料の [7-Zip](https://www.7-zip.org/)）、7z の中の `content` フォルダを Assetto Corsa のフォルダに上書きでコピーします。前の版から更新するときは、`content/tracks/yabitsu` を消してから入れると古いファイルが残りません。

### 推奨環境

| | |
|---|---|
| 必要 | Custom Shaders Patch（CSP）。森・路面や擁壁の模様・夜の明かり・雨・環境音は CSP で表示します |
| 確かめた CSP | 0.3.0-preview619（これより古い版では確かめていません） |
| 天気 | Pure 2.57 で確かめました（なくても走れます） |
| 確かめた PC | Core i7-14700K / GeForce RTX 5070 / メモリ 64GB / Windows 11 |
| 重さ（DLSS なし） | 5120×1440 全画面、全線の決まった 17 か所で止めて測って、平均 約 67 FPS・最低 約 50 FPS |
| 重さ（DLSS あり） | DLSS Balanced（0.58）で最初の 6km を走って、平均 約 76 FPS・最低 約 61 FPS |
| ディスク | 展開後 約 5.5GB（7z は約 1.34GB）。7z を開くとき、メモリーの空きが 約 1.5GB 要ります |

重さの値は v0.0.4 で測ったものです。v0.0.13 では 27〜29.9km だけ測り、中央の値 71〜74 FPS・最低 59〜61 FPS でした（AI の車 1 台。画面の設定は v0.0.4 のときと同じではありません）。全線を走り通しての測定はまだしていません。

### 確かめたときの AC の設定

- 画面：5120×1440 全画面、垂直同期なし、アンチエイリアス 4x、異方性フィルタ 16x
- 影 2048、ワールドの細かさ 3、煙 3、モーションブラーなし
- CSP：Extra FX・Rain FX・Reflections FX・Particles FX・Windscreen FX を入れた状態
- これより弱い PC では、解像度・影・ワールドの細かさを下げてください。

菜の花台・ヤビツ峠の駐車の車は、作った PC の AC の車のデータを使うため、配布する 7z には入っていません。

このリポジトリにあるのは、コースを作るためのプログラム（Python）と、手で確かめて書いたデータです。できあがったコースのファイル（.kn5 など）と、ダウンロードした地図・標高・空中写真は入っていません。

## いまの状態（v0.0.13）

v0.0.12 からの変更（番号は対応した issue）：

- 道路の幅を、全線で実際の道に合わせた。壁・ガードレール・歩道も、新しい道の縁に合わせて動かした。道の通る位置は変えていない（[#22](https://github.com/poropi/yabitsu-touge-ac/issues/22)）
- 路面を全線で作り直した：舗装・ひび・継ぎ目・側溝・白線とオレンジの線（[#26](https://github.com/poropi/yabitsu-touge-ac/issues/26)）
- 27.2〜27.8km のまん中の縁石（山形のブロック）を作った。乗り上げると車が振動する
- AI の車の走る線を、新しい道の幅と縁石に合わせて作り直した
- キャンプ場を 3 か所作った：唐沢（25.5km 付近）、BOSCO（14.8km 付近）、一ノ瀬（25.9km 付近）。建物の細かい寸法や、机・テントの位置は推定（[#16](https://github.com/poropi/yabitsu-touge-ac/issues/16)・[#17](https://github.com/poropi/yabitsu-touge-ac/issues/17)・[#18](https://github.com/poropi/yabitsu-touge-ac/issues/18)・[#19](https://github.com/poropi/yabitsu-touge-ac/issues/19)）
- 名古木のコンビニ：夜は店内の照明がつき、看板も光るようにした（[#20](https://github.com/poropi/yabitsu-touge-ac/issues/20)）
- 菜の花台の駐車場：何も無い所で車が当たる不具合を直した（[#21](https://github.com/poropi/yabitsu-touge-ac/issues/21)）
- ヤビツ峠の階段の下（11.8km 付近）：2 つに割れていた舗装を 1 枚につなげ、縁石・ベンチ・バス停を直した（[#15](https://github.com/poropi/yabitsu-touge-ac/issues/15)）
- 菜の花台のトイレの前：白い壁・スロープ・手すりを作り直した（[#23](https://github.com/poropi/yabitsu-touge-ac/issues/23)）
- 菜の花台の観光客：アニメ調の 16 人に替えた。夜はいなくなる（[#24](https://github.com/poropi/yabitsu-touge-ac/issues/24)）
- 山道：灰色の板だった所などを、土と落ち葉の道に直した。合わせて約 13.5km（[#25](https://github.com/poropi/yabitsu-touge-ac/issues/25)）
- ダウンロードを小さくした（約 1.92GB → 約 1.34GB）。見た目は変えていない

前の版の変更点は [Releases](https://github.com/poropi/yabitsu-touge-ac/releases) にあります。

わかっていること：

- 新しい路面は、昼の画面で確かめました。夜と雨では、まだ確かめていません
- 新しい路面をゲームで走って確かめたのは、27〜29.9km が中心です。全線を通した走行は、まだしていません（道の幅を直したあと、路面を作り直す前に、AI の車 1 台が全線の上りと下りを走り切っています）
- 縁石のある 27.6km 付近では、AI の車が縁石のすぐ近く（約 10cm）を通ります
- v0.0.9 からあとに作った所の多くは、Viewer の画面と形の検査で確かめました。夜景の明るさと、夜に観光客がいなくなるかは、ゲームではまだ確かめていません
- 重さ（FPS）は、27〜29.9km だけ測りました（5120×1440、GeForce RTX 5070、AI の車 1 台で、中央の値 71〜74 FPS・最低 59〜61 FPS）。全線では測っていません。場所によっては、これより重くなることがあります
- 川の一部で、水の端が角ばって見える（13.90km の門戸口の合流など）
- S5 7899m 付近で、電線が運転席の高さを通る
- S5 10149m 付近の欄干の陰影がおかしい
- 集落との境（S1 3159m・S4 73m 付近）の斜面が黄緑
- 道のそばの奥の森の板が平たく見える所がある（S4 5573m・S5 4399m 付近）
- 日なたの草が少し蛍光色ぎみ
- 家の形・色、電線、庭の地面などは、まだストリートビューと違う所があります
- S1 の擁壁の一部（17 か所）が、実物の石積みと違う模様のまま
- S4 の看板 1 枚（s4_polesign_6）は、板と柱が重なっていて文字が見えないことがある
- 13.35km のトイレの先の林道と、札掛の入口の林道のほかの分かれ道は、工事中の柵や門でふさいであります

## コース

| 区間 | 範囲 | 長さ |
|---|---|---|
| S1 | 名古木 → 蓑毛 | 約 4.3km |
| S2 | 蓑毛 → 菜の花台 | 約 4.2km |
| S3 | 菜の花台 → ヤビツ峠 | 約 3.3km |
| S4 | ヤビツ峠 → 札掛 | 約 6.4km |
| S5 | 札掛 → 宮ヶ瀬北原 | 約 11.7km |

レイアウトは 12 個：区間ごとの上り・下りと、全線（名古木〜宮ヶ瀬北原）の上り・下り。

プログラム内部の区間名（`s1_widths.csv` などのデータ、`layouts.json` の `section`）は作った順の古い番号のまま。内部の `s1` が菜の花台 → ヤビツ峠（表示は S3）、内部の `s3` が名古木 → 蓑毛（表示は S1）。

各区間の確認の記録：`docs/s4-acceptance.md`、`docs/s5-acceptance.md`。設計と作業の計画：`docs/superpowers/`。

## 作り方

必要なもの：Python 3.12 以上と [uv](https://docs.astral.sh/uv/)、Blender 5.2、Assetto Corsa。

### 配布版のコース（v0.0.6）を作る

コースは、前の版に手直しを重ねて作ってきました。手直しの一部は、リポジトリに入れていない作業途中のファイルから作っています。そのため、配布版は「v0.0.5 の完成した部品」に「軽くするプログラム」をかけて作ります。v0.0.6 はこの手順で作りました。

1. [v0.0.5 のリリース](https://github.com/poropi/yabitsu-touge-ac/releases/tag/v0.0.5) から `yabitsu-touge-ac-v0.0.5-part1.zip` と `-part2.zip` を落とし、同じフォルダ（下の例では `v005`）に展開します。
2. 次を順に流します。`out4` が配布版のコースです。

```sh
uv sync
uv run python -m scripts.slim_track   v005/content/tracks/yabitsu out1   # 描かれない部品・使われない画像を除く
uv run python -m scripts.shrink_track out1 out2 --passes color           # 色の画像を圧縮（DXT1／DXT5）
uv run python -m scripts.shrink_track out2 out3 --passes normal          # 凹凸用の画像を圧縮
uv run python -m scripts.shrink_track out3 out4 --passes ai              # AI の線の近傍の表を小さく
```

軽くした結果は [docs/course_size_survey_20261204.md](docs/course_size_survey_20261204.md) にあります（6.2GB → 2.8GB、見た目は変えない範囲）。

### 地図のデータから組み立て直す（改造したい人向け）

作者が使った元のデータ（`data/raw/` と `data/processed/`）は、[v0.0.6 のリリース](https://github.com/poropi/yabitsu-touge-ac/releases/tag/v0.0.6) に `yabitsu-touge-ac-data-1.zip`〜`-4.zip` として置いています。4 つともリポジトリのフォルダで展開すると、`data/raw/` と `data/processed/` ができます。地図・標高を取り直す場合は、展開せずに `track_01_fetch` から流します。

```sh
uv sync
uv run pytest -q                                   # テスト

uv run python -m scripts.track_01_fetch            # 地図（OSM）・標高（地理院）を取る（元のデータを展開したときは不要）
uv run python -m scripts.track_02_profile          # 道の高さ
uv run python -m scripts.track_04_section          # 道の断面・町・土台
uv run python -m scripts.track_05_textures         # 絵
uv run python -m scripts.track_06_terrain          # 地形
uv run python -m scripts.track_build_manifest      # 部品をまとめる
uv run python -m scripts.track_check               # 高さ・位置・道の上に何もないかの確認
uv run python -m scripts.make_kn5 track            # ゲーム用ファイル（.kn5）
uv run python -m scripts.track_08_acfiles          # レイアウト・コース選択の絵・AI の線
```

`.kn5` は Assetto Corsa の `content/tracks/yabitsu/` に書き出されます。

夜間照明・雨・環境音・紅葉と、既存KN5を保持した仕上げの生成手順は [docs/environment.md](docs/environment.md) にあります。

この組み立て直しの手順だけでは、配布版と同じコースにはなりません。配布版には、上の手順に入っていない手直しが入っているからです（v0.0.4 の山の路面の明るさ・遠くの山の絵・草を生やす範囲・擁壁に埋まる下草を除く処理、v0.0.5 の木と生け垣の作り直し・S1 の地面と道ぎわ・ヤビツ峠のまわりの山肌）。それらのプログラム（`scripts/`・`yabitsu/`・`blender_scripts/`・`assets/`）もリポジトリに入れていますが、一部は作業途中のファイルを読むため、そのままでは流せません。

## データの出典

- **OpenStreetMap**：道・建物・橋・トンネル・川・湖・信号などの位置と形。© OpenStreetMap contributors。データは [ODbL](https://opendatacommons.org/licenses/odbl/) のもとで使えます。このリポジトリの `data/manual/` のうち OSM から作ったもの（建物の外形など）も ODbL に従います。
- **国土地理院**：標高タイル（dem5a・dem5b・dem）、空中写真（全国最新写真 seamlessphoto）、基盤地図情報の建物の外形（ベクトルタイル）。出典：国土地理院（[地理院タイル](https://maps.gsi.go.jp/development/ichiran.html)）を加工して作成。
- **神奈川県**：航空レーザ測量の点群。道の位置・高さ、川筋、道ぎわの地面・草木を直すのに使いました。データ提供：（神奈川県環境農政局緑政部森林再生課）、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)、加工して作成。
- **Poly Haven**（[polyhaven.com](https://polyhaven.com)、CC0）：森の木の葉・針葉・シダ・樹皮の写真素材（fir_tree_01・tree_small_02・fern_02）を切り出して組み直しました。森の植える場所と樹種は、上の空中写真から判定しています（`docs/forest.md`）。
- **Overture Maps Foundation**（ODbL）：地理院・OSM に無い建物の輪郭の一部。
- **ambientCG**（[ambientcg.com](https://ambientcg.com)、CC0）：家の壁・屋根の写真素材。
- **Freesound**（CC0）：cartoonrob の日本の蝉、tomasloos の日本の鳥・小川の録音を加工して使用。出典と処理は [docs/environment.md](docs/environment.md) に記載。
- **Microsoft Rocketbox Avatar Library**（[github.com/microsoft/Microsoft-Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox)、MIT、Copyright (c) 2020 Microsoft）：v0.0.12 までの菜の花台の見物客の人物。いまの観光客 16 人は自作です（名前・実在の人・作品とは関係ありません）。ライセンス文は [assets/free/rocketbox/LICENSE.md](assets/free/rocketbox/LICENSE.md)。
- **Google ストリートビュー**：建物・標識・壁などの見た目を確かめるために見ただけです。画像はこのリポジトリに入っていません。

このプロジェクトは Google、国土地理院、OpenStreetMap、Kunos Simulazioni（Assetto Corsa）とは関係ありません。

## ライセンス

**このリポジトリのプログラム・データと、配布しているコースは、自由に使ってかまいません。** 走る、改造する、別のコースや MOD に組み込む、再配布する、研究や学習に使う。どれも作者への連絡や許可は要りません。

ただし、**作者（poropi）は著作権とライセンスを放棄していません。** パブリックドメインや CC0 ではなく、下のライセンスで使えるようにしています。使うときは、次のことだけ守ってください。

- 作者名（poropi）とこのリポジトリ（https://github.com/poropi/yabitsu-touge-ac ）を表示する
- コースとデータを販売しない・有料で配布しない（CC BY-NC 4.0 の「非営利」）
- 下の「データの出典」の表示を、改造版・再配布でも残す

それぞれのライセンス：

- **プログラム**（`yabitsu/`・`scripts/`・`blender_scripts/`・`tests/` など）：[MIT License](LICENSE)。
- **コース**（配布する 7z の中身：`.kn5`・テクスチャ・レイアウトなど、ここで作ったもの）と、**このリポジトリで作ったデータ・素材**（`data/manual/` の手で書いたデータ、`assets/` の自作の部品と絵など）：[クリエイティブ・コモンズ 表示-非営利 4.0 国際（CC BY-NC 4.0）](https://creativecommons.org/licenses/by-nc/4.0/deed.ja)。
- **出典のデータ・素材**：上の出典それぞれのライセンスに従います。OpenStreetMap・Overture から作ったデータ（`data/manual/` の建物の外形など）は ODbL です。Rocketbox の人物は MIT です。

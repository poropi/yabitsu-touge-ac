# ヤビツ峠（Assetto Corsa コース）

神奈川県の県道70号（秦野清川線）、名古木からヤビツ峠を越えて宮ヶ瀬北原までの約 29.9km を、地図・標高データ・ストリートビューをもとに Assetto Corsa のコースとして作るプロジェクトです。

> **このコースとデータは、自由に使ってください。** 走る・改造する・別のコースや MOD に組み込む・再配布する・研究や学習に使う、どれも連絡や許可は要りません。
> ただし、**作者は著作権とライセンスを放棄していません**（パブリックドメインや CC0 ではありません）。使うときは、作者名とこのリポジトリの表示・販売しないこと・出典を残すことだけ守ってください。くわしくは [ライセンス](#ライセンス) へ。

最新版：**v0.0.12**（2026-12-29）

![警告：ゲームの時刻を午前0時〜午前3時に絶対に設定しないこと。これを破った場合、あなたの身の保証はできない。](docs/images/v0.0.11/warning.png)

> [!CAUTION]
> **ゲームの時刻を、午前 0 時〜午前 3 時には絶対に設定しないでください。これを破った場合、あなたの身の保証はできません。**
>
> それでも、どうしてもやりたい場合は、**周りの照明を必ずすべて消し、真っ暗な状態でプレイすることを推奨します。**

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

### v0.0.7 の新しい景色

![塩水橋の滝](docs/images/v0.0.7/1_shiomizu_waterfall.jpg)
**塩水橋の滝**：橋の上から見える滝と淵。水が流れて見えます。

![塩水橋の下の川](docs/images/v0.0.7/3_river.jpg)
**塩水橋の下の川**：地形の測量に合わせた川筋に、瀬・大岩・川原の砂利・岸の草木を置いています。

![門戸口](docs/images/v0.0.7/4_montoguchi.jpg)
**門戸口**：赤い橋と家並みの間を流れる川。

![浅間神社](docs/images/v0.0.7/5_sengen_shrine.jpg)
**浅間神社**：道ぎわの長い石段と、上の鳥居。

![ヤビツ峠](docs/images/v0.0.7/6_yabitsu_pass.jpg)
**ヤビツ峠**：売店と植え込み、道の曲がり。

![吹風トンネルの手前の赤いアーチ橋](docs/images/v0.0.7/7_red_bridge.jpg)
**吹風トンネルの手前の赤いアーチ橋**：欄干と歩道も実物に合わせています。

<sub>この 6 枚は、開発用の「コース Viewer」の画面です（v0.0.7）。ゲームとは光の感じが少し違い、車は写っていません。</sub>

### これまでの景色

![名古木の町並み](docs/images/town_nagoki.jpg)
**名古木の町並み**：家・アパート・物置を、窓・ベランダ・軒・雨樋などの部品で建てています。電柱と電線、石積みの擁壁も実際の大きさです。

![菜の花台の展望台](docs/images/nanohanadai_tower.jpg)
**菜の花台**：十二角形の木の展望台（高さ約 13 m、二重らせんの階段）と、駐車場の縁のベンチ。

![ヤビツ峠の売店と駐車場](docs/images/pass_shop.jpg)
**ヤビツ峠**：売店の店構えと看板・自販機、駐車場の車止め、植え込み、案内板、擁壁の模様まで現地に合わせました。

![山道の林](docs/images/forest_road.jpg)
**山道**：道ぎわの斜面を草と下草で覆い、スギ・ヒノキ・広葉樹の林を空中写真から植えています。路面の落ち葉、ガードレールも入っています。

![吹風トンネル手前の赤いアーチ橋](docs/images/fubuki_arch_bridge.jpg)
**吹風トンネルの手前**：赤いアーチ橋、れんがの門、間知石の擁壁、反射鏡。

![大洞トンネル](docs/images/v0.0.12/1_ohora_tunnel.jpg)
**大洞トンネル**：石積みの門。内側は曲がっていて、白い壁に落書きがあります。

![22.3km 付近の小さいトンネル](docs/images/v0.0.12/2_small_tunnel.jpg)
**22.3km 付近の小さいトンネル**：コンクリートの門と、水の染みた内側。

![吹風トンネルの入口](docs/images/v0.0.12/3_fubuki_tunnel.jpg)
**吹風トンネルの入口**：名前の板の付いた門。

![吹風トンネルの中](docs/images/v0.0.12/4_fubuki_inside.jpg)
**吹風トンネルの中**：苔と染みのある壁、両わきの通路、2 列の灯り。

### 作り込んだ 3D モデル

![菜の花台展望台・ヤビツ峠売店・浅間神社の石碑](docs/images/models_landmarks.jpg)
左から：菜の花台の展望台、ヤビツ峠の売店（自販機・看板つき）、浅間神社の駐車場の石碑「愛林共栄」

![ヤビツ峠のトイレとレストハウス](docs/images/models_buildings.jpg)
左から：ヤビツ峠のトイレ、レストハウス

このほか、カーブミラー・電柱・km の標・標識・ガードレール・擁壁・側溝・ゲート・橋の欄干・トンネルの坑口など、県道70号沿いの物を型ごとに作って並べています。

<sub>「これまでの景色」の画面は Assetto Corsa＋Custom Shaders Patch のゲーム画面（5120×1440 の真ん中を切り出し）。どれも v0.0.4 の画面です。3D モデルの絵は Blender で描いたものです。</sub>

## ダウンロード（Assetto Corsa の MOD）

**[最新版のダウンロード（Releases）](https://github.com/poropi/yabitsu-touge-ac/releases/latest)** から `yabitsu-touge-ac-v<版>.7z` を落とし（新しい Windows 11 はそのまま開けます。開けないときは無料の [7-Zip](https://www.7-zip.org/)）、7z の中の `content` フォルダを Assetto Corsa のフォルダに上書きでコピーします。前の版から更新するときは、`content/tracks/yabitsu` を消してから入れると古いファイルが残りません。（v0.0.5 だけは 2GB を超えたため zip を 2 つに分けていました。v0.0.6 で容量を減らし、1 つに戻しました）

### 推奨環境

| | |
|---|---|
| 必要 | Custom Shaders Patch（CSP）。森・路面や擁壁の模様・夜の明かり・雨・環境音は CSP で表示します |
| 確かめた CSP | 0.3.0-preview619（これより古い版では確かめていません） |
| 天気 | Pure 2.57 で確かめました（なくても走れます） |
| 確かめた PC | Core i7-14700K / GeForce RTX 5070 / メモリ 64GB / Windows 11 |
| 重さ（DLSS なし） | 5120×1440 全画面、全線の決まった 17 か所で止めて測って、平均 約 67 FPS・最低 約 50 FPS |
| 重さ（DLSS あり） | DLSS Balanced（0.58）で最初の 6km を走って、平均 約 76 FPS・最低 約 61 FPS |
| ディスク | 展開後 約 5.6GB（7z は約 1.9GB） |

重さの値は v0.0.4 で測ったものです。v0.0.4 では、山の高い木を軽い作りに置き換えて、DLSS が使えない PC でも 60 FPS 前後を保てるようにしました。v0.0.5 では S1 とヤビツ峠のまわりで 2〜5 FPS 下がることを確かめました。v0.0.6 で容量を減らした前後を全線の同じ 72 か所で比べ、FPS は下がっていません。v0.0.7〜v0.0.12 では、重さをまだ測っていません。全線を走り通しての測定はまだしていません。

### 確かめたときの AC の設定

- 画面：5120×1440 全画面、垂直同期なし、アンチエイリアス 4x、異方性フィルタ 16x
- 影 2048、ワールドの細かさ 3、煙 3、モーションブラーなし
- CSP：Extra FX・Rain FX・Reflections FX・Particles FX・Windscreen FX を入れた状態
- これより弱い PC では、解像度・影・ワールドの細かさを下げてください。

菜の花台・ヤビツ峠の駐車の車は、作った PC の AC の車のデータを使うため、配布する 7z には入っていません。

このリポジトリにあるのは、コースを作るためのプログラム（Python）と、手で確かめて書いたデータです。できあがったコースのファイル（.kn5 など）と、ダウンロードした地図・標高・空中写真は入っていません。

## いまの状態（v0.0.12）

v0.0.11 からの変更（トンネル 3 か所の作り直し）：

- 大洞トンネル（20.7km 付近）：石積みの門、曲がった内側、白い壁と落書き、灯りを作り直した（落書きの絵柄は架空）
- 22.3km 付近の小さいトンネル：コンクリートの門、継ぎ目と水の染みのある内側を作り直した。実物の写真に灯りが見えないので、灯りは外した（夜は真っ暗です）
- 吹風トンネル（28.9km 付近）：門と名前の板、苔と染みのある内側、両わきの通路、2 列の灯りと配線を作り直した。通路の分、車が通れる幅は左右 約 50cm ずつ狭くなった（車線の幅は同じ）

v0.0.11 での変更（v0.0.10 から）：

- 夜の外灯：道ぞいの外灯 113 本を、夜にすべて光らせるようにした。このうち 20 本は、実際にあるのにコースに無かった物で、新しく足した

v0.0.10 での変更（v0.0.9 から。対応した issue）：

- 5.5km 付近のカーブ：実物に無い低い壁を外し、埋まっていたガードレールが見えるようにした。裏は草木の斜面にした（[#11](https://github.com/poropi/yabitsu-touge-ac/issues/11)）
- 菜の花台から見える秦野の町を作った：建物 約 6.2 万棟（位置と形は地図のとおり。高さと色は推定）。夜は約 5.7 万個の明かりで夜景になる（[#12](https://github.com/poropi/yabitsu-touge-ac/issues/12)）
- 菜の花台のトイレから駐車場の入口まで：無かった木・低木・草を植えた（[#13](https://github.com/poropi/yabitsu-touge-ac/issues/13)）
- 菜の花台の手前のカーブの島：石の階段を作り、休憩所を作り直した（奥の柱の数は推定）。向かいの階段を銀色の手すりとブロック積みの壁に替えた（[#14](https://github.com/poropi/yabitsu-touge-ac/issues/14)）

v0.0.9 での変更（v0.0.8 から。対応した issue）：

- 4.4km 付近の橋：下から見上げたときに、道路と斜面が透けて見える所をふさいだ（[#5](https://github.com/poropi/yabitsu-touge-ac/issues/5)・[#6](https://github.com/poropi/yabitsu-touge-ac/issues/6)）
- 5.9km 付近の山道：灰色の板をやめ、人が歩ける土の山道に作り直した。測量で見つけた続きの道も合わせて約 6.6km（丸太の段・道しるべは推定）（[#7](https://github.com/poropi/yabitsu-touge-ac/issues/7)）
- 6.85km 付近：宙に浮いた壁を無くして草木の斜面にし、白線の折れと擁壁の色を直した（[#8](https://github.com/poropi/yabitsu-touge-ac/issues/8)）
- 6.96km 付近：実物に無い壁を外し、茂みにした（[#9](https://github.com/poropi/yabitsu-touge-ac/issues/9)）
- 8.06km 付近のわき道：入口から谷までの約 2.5km と、県道へ戻る土の枝道 約 0.3km を作った。ガードレール・縁石・黄色い看板・白い門も付けた（門が閉まっているので、車では入れません）（[#10](https://github.com/poropi/yabitsu-touge-ac/issues/10)）

v0.0.8 での変更（v0.0.7 から）：

- 菜の花台（8.4km 付近）の展望台のまわりを作り直した：歩道 2 本・広場・草地・ベンチ・木の杭・桜・谷側のススキ。歩道のガタガタを無くし、地面と展望台の高さを測量に合わせた

v0.0.7 での主な変更（v0.0.6 から）：

- 川と沢を作り直した（ヤビツ峠の先から宮ヶ瀬湖の手前まで、合わせて約 18km）：地形の測量に合わせた川筋、淵・瀬・小さな滝・堰堤、川原の砂利と大岩、岸の草木。水が流れて見える（CSP が必要）
- 宮ヶ瀬湖の水面と岸
- ヤビツ峠の売店のまわり、浅間神社（7.3km）、門戸口（13.8km）、札掛（17.7〜18.0km）、寺山富士見橋（26km）のまわりを、測量と写真を見て作り込んだ
- 13.35km のトイレの先の林道と、札掛の入口の林道に、車で入れるようにした
- 道の位置・高さと道ぎわの地面・草木を、神奈川県の航空レーザ測量の点群に合わせて直した
- 道ぎわの標識・看板・電柱・擁壁を、実物に合わせて足した・直した。宮ヶ瀬北原の信号が動く
- 宙に浮いた木を直した。山や森の陰で見えない部品は描かないようにした

わかっていること：

- v0.0.12 で作り直したトンネルは、ゲームの画面で見て確かめました。全線を走り通しての確かめと、重さの測定はまだです
- v0.0.9〜v0.0.10 で直した所、v0.0.8 で作り直した菜の花台は、Viewer の画面と形の検査で確かめました。ゲームで走っての確かめは、まだしていません。夜景の明るさも、ゲームではまだ確かめていません
- 重さ（FPS）は、この版ではまだ測っていません。川・作り込み・秦野の町で物が増えたので、v0.0.6 より重くなることがあります
- 川の一部で、水の端が角ばって見える（13.90km の門戸口の合流など）
- S2 324m 付近の丸い模様の舗装が白いまま
- S5 7899m 付近で、電線が運転席の高さを通る
- S5 10149m 付近の欄干の陰影がおかしい
- 集落との境（S1 3159m・S4 73m 付近）の斜面が黄緑
- 道のそばの奥の森の板が平たく見える所がある（S4 5573m・S5 4399m 付近）
- 日なたの草が少し蛍光色ぎみ
- 家の形・色、電線、庭の地面などは、まだストリートビューと違う所があります
- S1 の擁壁の一部（17 か所）が、実物の石積みと違う模様のまま
- S5 の宮ヶ瀬北原から約 2.4km の所で、AI の車が道から落ちることがある
- S4 の看板 1 枚（s4_polesign_6）は、板と柱が重なっていて文字が見えないことがある
- 上に書いた 2 つの林道のほかの分かれ道は、工事中の柵や門でふさいであります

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
- **Microsoft Rocketbox Avatar Library**（[github.com/microsoft/Microsoft-Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox)、MIT、Copyright (c) 2020 Microsoft）：菜の花台の見物客の人物。ライセンス文は [assets/free/rocketbox/LICENSE.md](assets/free/rocketbox/LICENSE.md)。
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

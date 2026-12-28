"""配布用の 7z（Assetto Corsa の MOD）を export/release/ に作る。
入っているコース（config.TRACK_DIR）をそのまま content/tracks/yabitsu/ の形で入れ、どのレイアウトの ui_track.json にも
version と author を書く（入っているコースのファイルは変えない）。7z のいちばん上に説明書 README.txt。
使い方: uv run python -m scripts.package_release 0.0.4 [コースのフォルダ]"""
import hashlib
import json
import sys
import os
import subprocess
import tempfile
from pathlib import Path

from yabitsu import config

AUTHOR = "poropi"
TRACK_NAME = "yabitsu"
EXCLUDE = ("s1_landscape",    # Codex の S1 景観確認（試作。1.6 GB）は配布しない
           "extension/parked_cars/")   # 菜の花台の駐車車両：組み込んだ PC の AC の車のコピー（他人の車のデータなので配布しない）
README = """ヤビツ峠（Yabitsu Touge）for Assetto Corsa  v{version}

神奈川県の県道70号（秦野清川線）、名古木からヤビツ峠を越えて宮ヶ瀬北原までの約 29.9km を、
公開されている地図・標高データをもとに再現したコースです。

！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
　　　　　　　　　　　　警　　　告
　ゲームの時刻を、午前 0 時〜午前 3 時には「絶対に」設定しないでください。
　これを破った場合、あなたの身の保証はできません。

　それでも、どうしてもやりたい場合は、周りの照明を必ずすべて消し、
　真っ暗な状態でプレイすることを推奨します。
！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！

■ 入れ方
  ・このファイルは 7z 形式です。新しい Windows 11 はそのまま開けます。開けないときは、無料の 7-Zip（https://www.7-zip.org/）で開いてください。
  ・手で入れる（おすすめ）：7z の中の content フォルダを、Assetto Corsa のフォルダ
    （例：C:\\Program Files (x86)\\Steam\\steamapps\\common\\assettocorsa）に上書きでコピーします。
  ・Content Manager の画面に 7z を落として入るかは、このコースではまだ確かめていません。
  ・前の版から更新するときは、content/tracks/yabitsu を消してから入れると、古いファイルが残りません。
  ・コース選択で「ヤビツ峠」を選び、レイアウトを選んでください。

■ 必要なもの・推奨環境
  ・Custom Shaders Patch（CSP）が必要です。森・路面や擁壁の模様・夜の明かり・雨・環境音は CSP で表示します。
    動作を確かめた版：CSP 0.3.0-preview619。これより古い版では確かめていません。
  ・天気：Pure 2.57 で確かめました（なくても走れます）。
  ・Content Manager を使うと入れるのが簡単です。
  ・確かめた PC：Core i7-14700K / GeForce RTX 5070 / メモリ 64GB / Windows 11。
    5120×1440 の全画面・DLSS なしで、全線の決まった 17 か所で止めて測って、平均 約 67 FPS・最低 約 50 FPS。
    DLSS Balanced（0.58）では、最初の 6km を走って平均 約 76 FPS・最低 約 61 FPS。
    （どれも v0.0.4 で測った値です。v0.0.5 では S1 とヤビツ峠のまわりで 2〜5 FPS 下がることを確かめました。全線は測り直していません。
     v0.0.6 で容量を減らした前後を全線の同じ 72 か所で比べ、FPS は下がっていません。v0.0.7〜v0.0.12 では測っていません）
    全線を走り通しての測定はまだしていません。
    これより弱い PC では、解像度・影・ワールドの細かさを下げてください。
  ・ディスク：展開後 約 5.6GB。

■ 確かめたときの AC の設定
  ・画面：5120×1440 全画面、垂直同期 なし、アンチエイリアス 4x、異方性フィルタ 16x
  ・影 2048、ワールドの細かさ 3、煙 3、モーションブラー なし
  ・CSP：Extra FX・Rain FX・Reflections FX・Particles FX・Windscreen FX を入れた状態
  ・夜は CSP の明かり（家の窓・街灯）、雨は Rain FX（水たまりは出しません）で表示します。

■ レイアウト（12）
  S1 名古木→蓑毛 / S2 蓑毛→菜の花台 / S3 菜の花台→ヤビツ峠 / S4 ヤビツ峠→札掛 / S5 札掛→宮ヶ瀬北原 の上り・下り、
  全線（名古木→宮ヶ瀬北原）の上り・下り。
  どれも A 地点から B 地点まで走るコース（point to point）です。

■ v0.0.11 からの変更（トンネル 3 か所の作り直し）
  ・大洞トンネル（20.7km 付近）：石積みの門、曲がった内側、白い壁と落書き、灯りを作り直した（落書きの絵柄は架空）
  ・22.3km 付近の小さいトンネル：コンクリートの門、継ぎ目と水の染みのある内側を作り直した。実物の写真に灯りが見えないので、灯りは外した（夜は真っ暗です）
  ・吹風トンネル（28.9km 付近）：門と名前の板、苔と染みのある内側、両わきの通路、2 列の灯りと配線を作り直した。通路の分、車が通れる幅は左右 約 50cm ずつ狭くなった（車線の幅は同じ）

■ v0.0.11 で変わったこと（v0.0.10 から）
  ・夜の外灯：道ぞいの外灯 113 本を、夜にすべて光らせるようにした。このうち 20 本は、実際にあるのにコースに無かった物で、新しく足した

■ v0.0.10 で変わったこと（v0.0.9 から。番号は https://github.com/poropi/yabitsu-touge-ac/issues/ の issue）
  ・5.5km 付近のカーブ：実物に無い低い壁を外し、埋まっていたガードレールが見えるようにした。裏は草木の斜面にした（issue #11）
  ・菜の花台から見える秦野の町を作った：建物 約 6.2 万棟（位置と形は地図のとおり。高さと色は推定）。夜は約 5.7 万個の明かりで夜景になる（issue #12）
  ・菜の花台のトイレから駐車場の入口まで：無かった木・低木・草を植えた（issue #13）
  ・菜の花台の手前のカーブの島：石の階段を作り、休憩所を作り直した（奥の柱の数は推定）。向かいの階段を銀色の手すりとブロック積みの壁に替えた（issue #14）

■ v0.0.9 で変わったこと（v0.0.8 から。番号は https://github.com/poropi/yabitsu-touge-ac/issues/ の issue）
  ・4.4km 付近の橋：下から見上げたときに、道路と斜面が透けて見える所をふさいだ（issue #5・#6）
  ・5.9km 付近の山道：灰色の板をやめ、人が歩ける土の山道に作り直した。測量で見つけた続きの道も合わせて約 6.6km（丸太の段・道しるべは推定）（issue #7）
  ・6.85km 付近：宙に浮いた壁を無くして草木の斜面にし、白線の折れと擁壁の色を直した（issue #8）
  ・6.96km 付近：実物に無い壁を外し、茂みにした（issue #9）
  ・8.06km 付近のわき道：入口から谷までの約 2.5km と、県道へ戻る土の枝道 約 0.3km を作った。ガードレール・縁石・黄色い看板・白い門も付けた（門が閉まっているので、車では入れません）（issue #10）

■ v0.0.8 で変わったこと（v0.0.7 から）
  ・菜の花台（8.4km 付近）の展望台のまわりを作り直した：歩道 2 本・広場・草地・ベンチ・木の杭・桜・谷側のススキ。歩道のガタガタを無くし、地面と展望台の高さを測量に合わせた

■ v0.0.7 で変わったこと（v0.0.6 から）
  ・川と沢を作り直した（ヤビツ峠の先から宮ヶ瀬湖の手前まで、合わせて約 18km）：地形の測量に合わせた川筋、淵・瀬・小さな滝・堰堤、川原の砂利と大岩、岸の草木。水が流れて見える（CSP が必要）
  ・宮ヶ瀬湖の水面と岸
  ・ヤビツ峠の売店のまわり、浅間神社（7.3km）、門戸口（13.8km）、札掛（17.7〜18.0km）、寺山富士見橋（26km）のまわりを、測量と写真を見て作り込んだ
  ・13.35km のトイレの先の林道と、札掛の入口の林道に、車で入れるようにした
  ・道の位置・高さと道ぎわの地面・草木を、神奈川県の航空レーザ測量の点群に合わせて直した
  ・道ぎわの標識・看板・電柱・擁壁を、実物に合わせて足した・直した。宮ヶ瀬北原の信号が動く
  ・宙に浮いた木を直した。山や森の陰で見えない部品は描かないようにした

■ わかっていること（v{version}）
  ・v0.0.12 で作り直したトンネルは、ゲームの画面で見て確かめました。全線を走り通しての確かめと、重さの測定はまだです
  ・v0.0.9〜v0.0.10 で直した所、v0.0.8 で作り直した菜の花台は、Viewer の画面と形の検査で確かめました。ゲームで走っての確かめは、まだしていません。夜景の明るさも、ゲームではまだ確かめていません
  ・重さ（FPS）は、この版ではまだ測っていません。川・作り込み・秦野の町で物が増えたので、v0.0.6 より重くなることがあります
  ・川の一部で、水の端が角ばって見える（13.90km の門戸口の合流など）
  ・S2 324m 付近の丸い模様の舗装が白いまま
  ・S5 7899m 付近で、電線が運転席の高さを通る
  ・S5 10149m 付近の欄干の陰影がおかしい
  ・集落との境（S1 3159m・S4 73m 付近）の斜面が黄緑
  ・道のそばの奥の森の板が平たく見える所がある（S4 5573m・S5 4399m 付近）
  ・日なたの草が少し蛍光色ぎみ
  ・家の形・色、電線、庭の地面などは、まだストリートビューと違う所があります。
  ・S1 の擁壁の一部（17 か所）が、実物の石積みと違う模様のまま
  ・S5 の宮ヶ瀬北原から 約 2.4km の所で、AI の車が道から落ちることがある
  ・S4 の看板 1 枚（s4_polesign_6）は、板と柱が重なっていて文字が見えないことがある
  ・菜の花台・ヤビツ峠の駐車の車は、作った PC の AC の車を使っているため、この 7z には入っていません（車は表示されません）。
  ・上に書いた 2 つの林道のほかの分かれ道は、工事中の柵や門でふさいであります（柵の向こうは走れません）。

■ 出典
  ・国土地理院：標高タイル・シームレス空中写真・基盤地図情報（ベクトルタイル）を加工して作成
  ・神奈川県：航空レーザ測量の点群（データ提供：神奈川県環境農政局緑政部森林再生課、CC BY 4.0、加工して作成）
  ・© OpenStreetMap contributors（ODbL https://opendatacommons.org/licenses/odbl/）
  ・建物の輪郭の一部：Overture Maps Foundation（ODbL）
  ・森の木の写真素材：Poly Haven（CC0）、壁・屋根の写真素材：ambientCG（CC0）
  ・環境音：Freesound の cartoonrob（日本の蝉）、tomasloos（日本の鳥と小川）の録音（CC0）を加工
  ・菜の花台の見物客：Microsoft Rocketbox Avatar Library（MIT、Copyright (c) 2020 Microsoft。LICENSE-Rocketbox.txt）
  ・建物・標識などの見た目は Google ストリートビューを見て確かめました（画像は入っていません）。
  Google・国土地理院・OpenStreetMap・Overture Maps・Kunos Simulazioni とは関係ありません。

■ ライセンス（自由に使ってください）
  このコースとデータは、自由に使ってかまいません。走る・改造する・別のコースや MOD に組み込む・再配布する・
  研究や学習に使う、どれも作者への連絡や許可は要りません。
  ただし、作者（{author}）は著作権とライセンスを放棄していません（パブリックドメインや CC0 ではありません）。
  CC BY-NC 4.0（クリエイティブ・コモンズ 表示-非営利 4.0 国際）で使えるようにしています。
  https://creativecommons.org/licenses/by-nc/4.0/deed.ja
  使うときは、次のことだけ守ってください。
    ・作者（{author}）とリポジトリの URL を表示する
    ・販売しない・有料で配布しない
    ・上の出典の表示を、改造版・再配布でも残す（地図データは ODbL、測量の点群は CC BY 4.0、見物客の人物は MIT に従います）

■ 作った人
  {author}  https://github.com/poropi/yabitsu-touge-ac

----------------------------------------------------------------
Yabitsu Touge for Assetto Corsa  v{version}
Route 70 (Hadano-Kiyokawa line), Kanagawa, Japan: Nagoki - Yabitsu Pass - Miyagase-Kitahara, about 29.9 km,
built from public map and elevation data. 12 point-to-point layouts.
*** WARNING *** NEVER set the in-game time between 0:00 and 3:00 AM. If you do, your safety cannot be guaranteed.
If you absolutely must, turn off every light around you and play in complete darkness.
Requires Custom Shaders Patch (tested with CSP 0.3.0-preview619; Pure 2.57 weather tested, optional).
Tested PC: i7-14700K / RTX 5070 / 64 GB, 5120x1440 fullscreen without DLSS: about 67 FPS average, 50 FPS minimum
(17 fixed spots along the route). With DLSS Balanced: about 76 FPS average, 61 FPS minimum over the first 6 km.
(Measured on v0.0.4; v0.0.5 is 2-5 FPS slower around S1 and Yabitsu Pass. Not re-measured over the whole route.
v0.0.7 adds rebuilt rivers and roadside scenery and has not been measured; it may be slower than v0.0.6.
v0.0.8 rebuilds the Nanohanadai viewpoint area (paths, plaza, benches, cherry trees); not measured and not yet test-driven in the game.
v0.0.9 fixes issues #5-#10: see-through bridge underside (4.4 km), walking trail (5.9 km), slopes and walls (6.85-6.96 km), gated side road (8.06 km); not measured and not yet test-driven.
v0.0.10 fixes issues #11-#14: guardrail and slope (5.5 km), Hadano city view with night lights from Nanohanadai, trees and the rest shelter around Nanohanadai (8.5 km); not measured and not yet test-driven.
v0.0.11 lights all 113 street lamps at night, 20 of them newly added from a survey of the real road.
v0.0.12 rebuilds the three tunnels (portals, linings, walls and lights): Ohora (20.7 km), a small one (22.3 km, now unlit) and Fubuki (28.9 km); not measured.)
Install: open the 7z (recent Windows 11, or the free 7-Zip) and copy the "content" folder into your assettocorsa folder
(delete content/tracks/yabitsu first when updating). About 5.6 GB unpacked.
Credits: GSI Japan (elevation tiles, seamless aerial photos, basic map vector tiles), Kanagawa Prefecture airborne LiDAR (CC BY 4.0, modified), (c) OpenStreetMap contributors (ODbL),
Overture Maps Foundation buildings (ODbL), Poly Haven and ambientCG textures (CC0), Freesound recordings by cartoonrob and tomasloos (CC0).
Spectators at Nanohanadai: Microsoft Rocketbox Avatar Library (MIT, Copyright (c) 2020 Microsoft, see LICENSE-Rocketbox.txt).
Not affiliated with Google, GSI, OpenStreetMap, Overture Maps or Kunos Simulazioni.
License: feel free to use this course and its data - drive it, modify it, build it into your own tracks or mods, share it,
use it for research - no need to ask. The author ({author}) does NOT waive copyright or the license (this is not public domain
or CC0): it is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Credit {author} and this
repository, do not sell it or distribute it for a fee, and keep the credits above (map data ODbL, LiDAR CC BY 4.0, spectators MIT).
"""
ROCKETBOX_LICENSE = config.PROJECT_ROOT / "assets" / "free" / "rocketbox" / "LICENSE.md"   # 見物客の人物（MIT）：表示を同梱する


SEVEN_ZIP = Path(os.environ.get("SEVEN_ZIP", r"C:\Program Files\7-Zip\7z.exe"))


def package(track_dir, out_dir, version, author=AUTHOR):
    """コースを 1 つの 7z（いちばん上に README.txt と LICENSE-Rocketbox.txt）にする。戻り値は 7z のパス。"""
    track_dir, out_dir = Path(track_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"yabitsu-touge-ac-v{version}.7z"
    path.unlink(missing_ok=True)   # 7z は、あるファイルに足してしまうため
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:   # 入れる形に並べる。大きいファイルは写さずハードリンク
        top = Path(tmp)
        (top / "README.txt").write_bytes(README.format(version=version, author=author).replace("\n", "\r\n").encode("utf-8-sig"))
        (top / "LICENSE-Rocketbox.txt").write_bytes(ROCKETBOX_LICENSE.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
        for p in sorted(track_dir.rglob("*")):
            rel = p.relative_to(track_dir).as_posix()
            if not p.is_file() or p.name == ".DS_Store" or any(k in rel for k in EXCLUDE):
                continue
            q = top / "content" / "tracks" / TRACK_NAME / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if p.name == "ui_track.json":   # 入っているコースは変えず、7z の中だけ version と author を書く
                d = json.loads(p.read_text(encoding="utf-8"))
                d["version"] = version; d["author"] = author
                q.write_bytes(json.dumps(d, ensure_ascii=False, indent=2).encode("utf-8"))
            else:
                os.link(p, q)
        subprocess.run([str(SEVEN_ZIP), "a", "-t7z", "-m0=lzma2", "-mx=7", "-md=128m", "-mmt=16", "-ms=on", "-bso0", "-bsp0",
                        str(path.resolve()), "README.txt", "LICENSE-Rocketbox.txt", "content"], cwd=top, check=True)
    return path


def main():
    version = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else config.TRACK_DIR   # Mac で作るときは、ゲーム PC から写したコースのフォルダ
    p = package(src, config.PROJECT_ROOT / "export" / "release", version)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"{p}  {p.stat().st_size / 1e6:.0f} MB  sha256 {h}")
    if p.stat().st_size >= 2 * 1024**3:
        print("注意：2GiB 以上なので、GitHub のリリースには置けません")


if __name__ == "__main__":
    main()

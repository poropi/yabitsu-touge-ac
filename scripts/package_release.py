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
    （どちらも v0.0.4 で測った値です。
     そのあとは v0.0.13 で 27〜29.9km だけ測って、中央の値 71〜74 FPS・最低 59〜61 FPS でした（AI の車 1 台。画面の設定は v0.0.4 のときと同じではありません））
    全線を走り通しての測定はまだしていません。
    これより弱い PC では、解像度・影・ワールドの細かさを下げてください。
  ・ディスク：展開後 約 5.7GB。7z を開くとき、メモリーの空きが 約 1.5GB 要ります。

■ 確かめたときの AC の設定
  ・画面：5120×1440 全画面、垂直同期 なし、アンチエイリアス 4x、異方性フィルタ 16x
  ・影 2048、ワールドの細かさ 3、煙 3、モーションブラー なし
  ・CSP：Extra FX・Rain FX・Reflections FX・Particles FX・Windscreen FX を入れた状態
  ・夜は CSP の明かり（家の窓・街灯）、雨は Rain FX（水たまりは出しません）で表示します。

■ レイアウト（12）
  S1 名古木→蓑毛 / S2 蓑毛→菜の花台 / S3 菜の花台→ヤビツ峠 / S4 ヤビツ峠→札掛 / S5 札掛→宮ヶ瀬北原 の上り・下り、
  全線（名古木→宮ヶ瀬北原）の上り・下り。
  どれも A 地点から B 地点まで走るコース（point to point）です。

■ v0.0.13 からの変更（番号は https://github.com/poropi/yabitsu-touge-ac/issues/ の issue）
  ・4.3km から終点まで、道の両側を作り直した：石積み・コンクリートの壁、岩肌、斜面、道ばたの地面。公開されている測量データの形に合わせ、汚れ・コケ・つる・草・茂みを足した。道路の幅と路面は変えていない。キャンプ場など、先に細かく作った場所は元のまま
  ・ガードレール・柵・網・木・看板の足もとを、新しい地面と壁に合わせた。茶色くさびて見えたガードレールは、汚れた白にした
  ・15 号橋と廃道（27.5km 付近の脇道）：県道の門、橋、つづら折り、河原、14 号橋、いちばん奥の広場までを作った。14 号橋の橋脚と手すり、15 号橋の下がわは資料が無く、推定（issue #27）
  ・宮ヶ瀬霊園のまわり（28.7km 付近）：霊園の入口・園内の道・墓の区画・休憩所・駐車場と、県道の向かいの脇道、赤い橋の下の谷を作った。墓の数・石碑・建物の細かい所は推定（issue #28）
  前の版の変更点：https://github.com/poropi/yabitsu-touge-ac/releases

■ わかっていること（v{version}）
  ・新しい側面・橋・霊園は、昼の画面で確かめました。夜と雨では、まだ確かめていません
  ・4.3km より手前の町の部分は、側面の作り直しに入っていません
  ・v0.0.13 で作り直した路面も、夜と雨では、まだ確かめていません
  ・重さ（FPS）は、v0.0.14 では測っていません。道の両側の形と草が増えたので、v0.0.13 より重くなることがあります
  ・縁石のある 27.6km 付近では、AI の車が縁石のすぐ近く（約 10cm）を通ります
  ・v0.0.9 からあとに作った所の多くは、Viewer の画面と形の検査で確かめました。夜景の明るさと、夜に観光客がいなくなるかは、ゲームではまだ確かめていません
  ・川の一部で、水の端が角ばって見える（13.90km の門戸口の合流など）
  ・S5 7899m 付近で、電線が運転席の高さを通る
  ・S5 10149m 付近の欄干の陰影がおかしい
  ・集落との境（S1 3159m・S4 73m 付近）の斜面が黄緑
  ・道のそばの奥の森の板が平たく見える所がある（S4 5573m・S5 4399m 付近）
  ・日なたの草が少し蛍光色ぎみ
  ・家の形・色、電線、庭の地面などは、まだストリートビューと違う所があります。
  ・S1 の擁壁の一部（17 か所）が、実物の石積みと違う模様のまま
  ・S4 の看板 1 枚（s4_polesign_6）は、板と柱が重なっていて文字が見えないことがある
  ・菜の花台・ヤビツ峠の駐車の車は、作った PC の AC の車を使っているため、この 7z には入っていません（車は表示されません）。
  ・13.35km のトイレの先の林道と、札掛の入口の林道のほかの分かれ道は、工事中の柵や門でふさいであります（柵の向こうは走れません）。

■ 出典
  ・国土地理院：標高タイル・シームレス空中写真・基盤地図情報（ベクトルタイル）を加工して作成
  ・神奈川県：航空レーザ測量の点群（データ提供：神奈川県環境農政局緑政部森林再生課、CC BY 4.0、加工して作成）
  ・© OpenStreetMap contributors（ODbL https://opendatacommons.org/licenses/odbl/）
  ・建物の輪郭の一部：Overture Maps Foundation（ODbL）
  ・森の木の写真素材：Poly Haven（CC0）、壁・屋根の写真素材：ambientCG（CC0）
  ・環境音：Freesound の cartoonrob（日本の蝉）、tomasloos（日本の鳥と小川）の録音（CC0）を加工
  ・菜の花台の観光客：自作（名前・実在の人・作品とは関係ありません）。v0.0.12 までの見物客は Microsoft Rocketbox Avatar Library（MIT、Copyright (c) 2020 Microsoft。LICENSE-Rocketbox.txt）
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
    ・上の出典の表示を、改造版・再配布でも残す（地図データは ODbL、測量の点群は CC BY 4.0 に従います）

■ 作った人
  {author}  https://github.com/poropi/yabitsu-touge-ac

----------------------------------------------------------------
Yabitsu Touge for Assetto Corsa  v{version}
Route 70 (Hadano-Kiyokawa line), Kanagawa, Japan: Nagoki - Yabitsu Pass - Miyagase-Kitahara, about 29.9 km,
built from public map and elevation data. 12 point-to-point layouts.
Requires Custom Shaders Patch (tested with CSP 0.3.0-preview619; Pure 2.57 weather tested, optional).
Tested PC: i7-14700K / RTX 5070 / 64 GB, 5120x1440 fullscreen without DLSS: about 67 FPS average, 50 FPS minimum
(17 fixed spots along the route). With DLSS Balanced: about 76 FPS average, 61 FPS minimum over the first 6 km.
(Measured on v0.0.4.
v0.0.14 rebuilds both sides of the road from 4.3 km to the end (walls, rock faces, slopes, verges; road width and surface unchanged),
and adds Bridge 15 with the old road behind it (issue #27) and the Miyagase cemetery area (issue #28). Frame rate not measured on v0.0.14;
v0.0.13 at 27-29.9 km: median 71-74 FPS, minimum 59-61 FPS. The new sides are not yet checked at night or in rain.)
Install: open the 7z (recent Windows 11, or the free 7-Zip) and copy the "content" folder into your assettocorsa folder
(delete content/tracks/yabitsu first when updating). About 5.7 GB unpacked; unpacking needs about 1.5 GB of free memory.
Credits: GSI Japan (elevation tiles, seamless aerial photos, basic map vector tiles), Kanagawa Prefecture airborne LiDAR (CC BY 4.0, modified), (c) OpenStreetMap contributors (ODbL),
Overture Maps Foundation buildings (ODbL), Poly Haven and ambientCG textures (CC0), Freesound recordings by cartoonrob and tomasloos (CC0).
Visitors at Nanohanadai: original figures. Up to v0.0.12 they were from the Microsoft Rocketbox Avatar Library (MIT, Copyright (c) 2020 Microsoft, see LICENSE-Rocketbox.txt).
Not affiliated with Google, GSI, OpenStreetMap, Overture Maps or Kunos Simulazioni.
License: feel free to use this course and its data - drive it, modify it, build it into your own tracks or mods, share it,
use it for research - no need to ask. The author ({author}) does NOT waive copyright or the license (this is not public domain
or CC0): it is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Credit {author} and this
repository, do not sell it or distribute it for a fee, and keep the credits above (map data ODbL, LiDAR CC BY 4.0).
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
        subprocess.run([str(SEVEN_ZIP), "a", "-t7z", "-m0=lzma2:d=1536m:lp=2:lc=2", "-mx=7", "-mmt=8",   # 離れた所の同じ絵もまとめる。展開に約 1.5GB のメモリーが要る
                        "-ms=on", "-bso0", "-bsp0",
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

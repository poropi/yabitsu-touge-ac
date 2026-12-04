"""現地写真を参照して選んだCC0スキャンから、地表の色とDirectX法線を作る。"""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[2]
RAW = ROOT / "data/raw/free_assets/g02_polyhaven"
TEX = KIT / "textures"
SIZE = 1024
Y, X = np.mgrid[:SIZE,:SIZE] / SIZE
TAU = 2 * np.pi

# 各タプルは出典、sRGBの平均色、色差の倍率、表示幅（m）。
# sv_3100 の畑の株下、sv_1400 の空き地、sv_0400 の竹林縁から測った sRGB。
# 実写の陰影は照明込み。黒っぽい基調にするため、株下の色を主とする。
SOIL_REFERENCES = (
    ((52, 46, 32), .65),
    ((146, 117, 84), .20),
    ((98, 98, 86), .15),
)
SOIL_MEAN = tuple(np.rint(sum(np.array(rgb)*weight for rgb, weight in SOIL_REFERENCES)).astype(int))
PROFILES = {
    "soil": ("farm_soil", SOIL_MEAN, .96, 2.0),
    "lawn": ("grass_ground", (104, 109, 59), 1.30, 2.51),
    "weeds": ("sparse_grass", (92, 99, 51), 1.18, 2.0),
    "bamboo": ("forest_floor", (76, 70, 48), .70, 2.14),
    "forest": ("forest_leaves_03", (87, 76, 49), 1.03, 3.0),
    "gravel": ("gravel_ground_01", (139, 130, 109), 1.12, 2.0),
    "asphalt": ("asphalt_05", (83, 82, 77), 1.18, 2.0),
    "concrete": ("brushed_concrete", (151, 147, 133), 1.23, 2.5),
    "pavers": ("concrete_pavers_02", (125, 120, 105), 1.12, 2.0),
    "water": ("dry_river_pebbles", (79, 89, 70), .58, 2.0),
    "stone": ("japanese_stone_wall", (116, 112, 99), 1.12, 1.9),
}


def read_source(asset):
    folder = RAW / asset
    source = json.loads((folder / "source.json").read_text())
    color, normal = [np.array(Image.open(folder / source["files"][kind]["path"]).convert("RGB"), dtype="float32")
                     for kind in ("color", "normal")]
    return color, normal / 127.5 - 1


def grade(color, mean, contrast=1):
    return (color - color.mean(axis=(0,1))) * contrast + mean


def mix(left, right, amount):
    if isinstance(amount, np.ndarray) and amount.ndim == 2:
        amount = amount[:,:,None]
    return left * (1-amount) + right * amount


def local_variation(seed):
    rng = np.random.default_rng(seed)
    wave = np.zeros((SIZE, SIZE), dtype="float32")
    for frequency, weight in [(1,.48), (3,.26), (5,.16), (9,.10)]:
        for _ in range(3):
            kx, ky = rng.integers(-frequency, frequency + 1, size=2)
            if kx == ky == 0:
                kx = 1
            wave += weight*np.cos(TAU*(kx*X + ky*Y + rng.random())) / 3
    return np.clip(.5 + wave, 0, 1)


def bamboo_leaves(color, normal):
    rng = np.random.default_rng(2607)
    rgb = Image.fromarray(np.uint8(np.clip(color, 0, 255)))
    pigment = ImageDraw.Draw(rgb)
    heights = Image.new("L", (SIZE,SIZE))
    relief = ImageDraw.Draw(heights)
    # 竹葉の輪郭を葉先・中央脈・葉裏に分ける。端をまたぐ葉は反対側にも描く。
    for _ in range(780):
        x, y = rng.random(2)*SIZE
        theta = rng.uniform(0, TAU)
        length = rng.uniform(29,82)
        width = rng.uniform(2.1,5.5)
        bend = rng.uniform(-.08,.08)*length
        ax,ay=np.cos(theta),np.sin(theta)
        def point(s,t):
            return (x + ax*length*s - ay*t, y + ay*length*s + ax*t)
        spine = [point(-.5,0),point(-.12,bend*.63),point(.23,bend),point(.50,0)]
        outline = [spine[0],point(-.2,width*.8+bend*.5),point(.08,width+bend*.95),spine[3],
                   point(.16,bend*.95-width*.55),point(-.2,bend*.5-width*.72)]
        light = rng.uniform(.64,1.23)
        hue = np.array([119,107,71]) * light + rng.uniform(-5,5,3)
        for dx in (-SIZE,0,SIZE):
            for dy in (-SIZE,0,SIZE):
                if not (-length < x+dx < SIZE+length and -length < y+dy < SIZE+length):
                    continue
                shape=[(a+dx,b+dy) for a,b in outline]
                vein=[(a+dx,b+dy) for a,b in spine]
                pigment.polygon(shape,fill=tuple(hue.astype(int)))
                pigment.line(vein,fill=tuple((hue*1.12).astype(int)),width=1)
                relief.polygon(shape,fill=44)
                relief.line(vein,fill=74,width=1)
    h=np.asarray(heights.filter(ImageFilter.GaussianBlur(.65)),dtype="float32") / 255.
    normal[:,:,0] -= 1.5*(np.roll(h,-1,axis=1)-np.roll(h,1,axis=1))
    normal[:,:,1] -= 1.5*(np.roll(h,-1,axis=0)-np.roll(h,1,axis=0))
    return np.asarray(rgb),normal


def stream(color):
    # 川底の丸石の上に流向に沿った弱い水面のうねりを重ねる。
    # 低周波の流れもタイル境界で連続する。
    phase=TAU*(14*Y+1.15*np.sin(TAU*(2*X+Y))+.4*np.cos(TAU*3*X))
    ripples = .43*np.sin(phase)+.21*np.sin(2*phase + TAU*X)
    ripples += .16*np.sin(TAU*(39*Y+4*X)+1.8*np.cos(TAU*(3*X-Y)))
    n=np.dstack([-(np.roll(ripples,-1,1)-np.roll(ripples,1,1))*1.4,
                 -(np.roll(ripples,-1,0)-np.roll(ripples,1,0))*1.4,
                 np.ones_like(ripples)])
    return color + ripples[:,:,None]*5, n


def add_houselot_surfaces(manifest):
    # 区分01の実敷地用地表は同じCC0素材で組み、道路・建物に合わせたUVで割り付ける。
    manifest["soil"]["grade_srgb"] = list(map(int, SOIL_MEAN))
    manifest["soil"]["field_samples"] = "export/s1_ground/work/g02c/soil_samples.json"
    finishes = {
        "concrete": "3×4 mを基準に目地を配置し、雨染みと車輪幅約1.46 mのタイヤ跡を重ねる。",
        "asphalt": "骨材の細部に雨むらと乗り入れ方向のタイヤ跡を重ねる。",
        "gravel": "砕石を2方向から混ぜ、土間や庭に沿う帯の形状で配置する。",
        "lawn": "刈り向きの波長4 mと、約3〜8 mの乾いた芝・濃い芝のまとまりを加える。",
        "soil": "現地採色した黒褐色の土塊を2方向から混ぜ、花壇と裸地に使う。",
    }
    for kind, process in finishes.items():
        name = f"houselot_{kind}"
        manifest[name] = {
            **manifest[kind], "tile_m": 12.0, "color": f"textures/{name}_color.png",
            "normal": f"textures/{name}_normal.png",
            "size": [1024, 1024],
            "color_dds": f"textures/{name}_color.dds",
            "normal_dds": f"textures/{name}_normal.dds",
            "process": process, "placement": "houselot_rules.py",
            "generator": "houselot_maps.py",
        }
    manifest["houselot_bank"] = {
        **manifest["houselot_soil"],
        "color": "textures/houselot_bank_color.png", "normal": "textures/houselot_bank_normal.png",
        "color_dds": "textures/houselot_bank_color.dds", "normal_dds": "textures/houselot_bank_normal.dds",
        "sources": manifest["soil"]["sources"] + manifest["weeds"]["sources"],
        "process": "20°以上の盛土で舗装・砂利の予定面を置き換える。現地採色した黒土に、雑草・枯れ草のスキャンを群落ごとに重ね、色と法線を同じ範囲で切り替える。",
    }


def build():
    TEX.mkdir(exist_ok=True)
    manifest={}
    for key,(asset, mean, contrast, meters) in PROFILES.items():
        c,n = read_source(asset)
        c = grade(c, mean, contrast)
        sources=[asset]
        method="スキャンの色を調整。元の凹凸を使用。"
        secondary={
            "weeds":("withered_grass",(135,125,76),.52,5),
            "forest":("forest_leaves_02",(101,98,54),.52,11),
            "gravel":("gravel_floor_03",(127,124,119),.84,13),
        }
        if key in secondary:
            second, tint, strength, seed = secondary[key]
            extra, relief = read_source(second)
            weight=np.clip(local_variation(seed)*1.8-.30,0,1)*strength
            c=mix(c,grade(extra,tint),weight)
            n=mix(n,relief,weight)
            sources.append(second)
            method="地表の2スキャンを不規則な斑で混合し、色と法線に同じマスクを使用。"
        if key == "soil":
            # 明るい粒にも赤橙の偏りが戻らないよう、スキャンの色差だけを弱める。
            deviation = c - SOIL_MEAN
            luminance = deviation @ np.array([.2126, .7152, .0722])
            c = SOIL_MEAN + .40 * deviation + .60 * luminance[..., None]
            method = "秦野S1の畑の株下・空き地・竹林縁の採色を65/20/15で混合。スキャンの赤い色差を抑え、土塊の明暗と凹凸を保存。"
        if key in {"lawn", "weeds", "forest"}:
            # 草の走査画像に既に映り込んだ裸地。赤が緑より多く、明るい
            # 枯れ葉でない所だけ旧土から新土への色差を加える。
            brown = np.clip((c[..., 0] - c[..., 1] - 2.) / 12., 0., 1.)
            shade = np.clip((126. - c[..., 1]) / 34., 0., 1.)
            c = c + (brown * shade)[..., None] * (np.array(SOIL_MEAN) - (99, 76, 55))
            method += " 草葉間と落葉の隙間に見える褐色の暗部を選び、共通土の色差を適用。"
        if key=="gravel":
            # 砕石に揉まれて土が出た粒のまばらな部分。
            earth, earth_n=read_source("gravel_road")
            mask=np.clip(local_variation(17)*2.0-.93,0,.52)
            c=mix(c,grade(earth,(105,96,80)),mask)
            n=mix(n,earth_n,mask)
            sources.append("gravel_road")
            method += " 砕石間の土の走査にだけ、現地の土と明るい石粉の中間色を適用。"
        if key=="bamboo":
            soil, soil_n = read_source("farm_soil")
            gray = c @ np.array([.299,.587,.114])
            c = .36*c + .64*gray[:,:,None]
            c = mix(c,grade(soil,(67,62,50),.84),.52)
            n = mix(n,soil_n,.52)
            c,n=bamboo_leaves(c,n)
            sources.append("farm_soil")
            method="竹林縁の影を参考に林床と土の彩度を下げ、細い竹の落葉780枚と中央脈を色・凹凸へ加筆。"
        if key=="water":
            c,n=stream(c)
            method="丸石の川底を暗いオリーブ色に調色。流れの向きに沿う自作波紋から水面法線を生成。"
        n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1.e-5)
        color_file=f"{key}_color.png"
        normal_file=f"{key}_normal.png"
        Image.fromarray(np.uint8(np.clip(np.rint(c),0,255))).save(TEX/color_file)
        Image.fromarray(np.uint8(np.clip(np.rint((n+1)*127.5),0,255))).save(TEX/normal_file)
        manifest[key]=dict(tile_m=meters,color="textures/"+color_file,normal="textures/"+normal_file,
                           normal_space="tangent, DirectX (-Y)",size=[SIZE,SIZE],process=method,
                           sources=[dict(id=s,url="https://polyhaven.com/a/"+s,
                                         provenance=(RAW/s/"source.json").relative_to(ROOT).as_posix(),
                                         license="CC0-1.0") for s in sources])
    add_houselot_surfaces(manifest)
    (KIT/"surfaces.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    build()

"""実寸の局所凹凸を各区分に戻す AC の txDetail / txNormalDetail。"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

tex=Path(__file__).resolve().parent/"textures"
keys=("gravel","soil","soil","lawn","weeds","bamboo","forest","gravel","concrete","weeds")
# 写真に由来する色の細部は非負の乗算にする。大きな色・土と草の境はtxDiffuseが持つ。
for cat,key in enumerate(keys,1):
    if cat == 1:
        from houselot_maps import build_detail
        build_detail()
        continue
    color=np.asarray(Image.open(tex/f"{key}_color.png").convert("RGB").resize((512,512),Image.Resampling.LANCZOS),dtype=float)
    detail_normal=Image.open(tex/f"{key}_normal.png").convert("RGB").resize((512,512),Image.Resampling.LANCZOS)
    lum=color @ np.array([.2126,.7152,.0722])
    hi=(lum-gaussian_filter(lum,7,mode="wrap"))/max(6,lum.std()*.48)
    grain=np.uint8(np.clip(227+hi*23,135,255))
    # 16×64 mのUV空間を8周する。1画像は実寸2×8 mなので縦に4回並べる。
    # 1回ごとの接合端を揃え、大きい色むらは区画固有の画像から重ねる。
    for tag,im in (("color",Image.fromarray(grain).convert("RGB")),("normal",detail_normal)):
        stack=Image.new("RGB",(512,2048))
        for j in range(4): stack.paste(im,(0,512*j))
        stack.save(tex/f"micro_{cat:02}_{tag}.png")
Image.new("RGB",(4,4),(38,12,0)).save(tex/"ground_maps.png")
for path in sorted(tex.glob("parcel_*_color.png")):
    rgb=Image.open(path).convert("RGB")
    rgb.putalpha(102)
    rgb.save(path)

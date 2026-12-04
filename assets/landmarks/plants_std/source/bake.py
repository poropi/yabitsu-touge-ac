"""Poly Haven の葉・枝を空間ごとに二方向から投影し、M1の共通アトラスを作る。"""
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import cKDTree

ASSET = Path(__file__).resolve().parents[1]
ROOT = ASSET.parents[2]
SOURCE = ROOT / "data/raw/polyhaven_models/tree_small_02"
ALPHA = ROOT / "data/raw/polyhaven/tree_small_02/textures/tree_small_02_leaves_alpha_2k.png"
ATLAS = 2048
CELL = 512
PAD = 8
DRAW = (CELL - 2 * PAD) * 2


def read_parts():
    gltf = json.loads((SOURCE / "tree_small_02_2k.gltf").read_text())
    binary = (SOURCE / gltf["buffers"][0]["uri"]).read_bytes()

    def read(index):
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        cols = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[a["type"]]
        return np.frombuffer(binary, dtype, a["count"] * cols,
                             view.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, cols)

    parts = []
    for p in gltf["meshes"][0]["primitives"]:
        mat = gltf["materials"][p["material"]]
        info = mat["pbrMetallicRoughness"]["baseColorTexture"]
        name = gltf["images"][gltf["textures"][info["index"]]["source"]]["uri"]
        tex = Image.open(SOURCE / name).convert("RGBA")
        leaves = "leaves" in mat["name"]
        if leaves:
            tex.putalpha(Image.open(ALPHA).convert("L"))
        loc = read(p["attributes"]["POSITION"])[:, [0, 2, 1]] * [1., -1., 1.]
        norm = read(p["attributes"]["NORMAL"])[:, [0, 2, 1]] * [1., -1., 1.]
        uv = read(p["attributes"][f"TEXCOORD_{info.get('texCoord', 0)}"])
        tr = info.get("extensions", {}).get("KHR_texture_transform", {})
        uv = uv * tr.get("scale", [1, 1]) + tr.get("offset", [0, 0])
        faces = read(p["indices"]).reshape(-1, 3)
        cent = loc[faces].mean(1)
        if "trunk" in mat["name"]:
            keep = cent[:, 2] > 3.15
            faces, cent = faces[keep], cent[keep]
        # かたまりの内側と葉裏の明度を別々に残す。
        outer = np.clip(np.linalg.norm((loc - [0, -.65, 3.]) / [1.5, 2.0, 1.65], axis=1), 0, 1)
        light = .56 + .28 * outer + .24 * np.abs(norm @ [.32, -.35, .88])
        parts.append((loc, uv, faces, cent, light, np.asarray(tex), leaves))
    return parts


def bake_volume(atlas, cards):
    """枝に沿って葉の房を立体に組み、同じ位置・日照で3方向の奥行き層へ投影する。"""
    size = CELL - 2*PAD
    shoots = []
    for i in range(len(cards)):
        x, y = i%4*CELL+PAD, i//4*CELL+PAD
        im = Image.fromarray(atlas[y:y+size, x:x+size])
        shoots.append(im.crop(im.getchannel("A").getbbox()))
    atlas[:] = 0
    rng = np.random.default_rng(2341)
    sprays = []
    # 樹冠の上・肩・下部・内部に、それぞれ小枝を持つ主枝を伸ばす。
    for j in range(31):
        yaw = j*np.pi*(3-np.sqrt(5)) + rng.uniform(-.20,.20)
        z = -.66 + 1.37*(j+.5)/31
        radius = np.sqrt(1-(z/.89)**2)*rng.uniform(.65,.81)
        if j%5 == 0:
            radius *= .37
        axis = np.array([np.cos(yaw), np.sin(yaw), .25])
        anchor = np.r_[radius*axis[:2], z]
        for _ in range(12):
            offset = rng.normal(0,[.115,.115,.10])
            pos = anchor + offset + axis*rng.uniform(-.18,.09)
            span = rng.uniform(.31,.57)
            height = span*rng.uniform(.70,1.08)
            img = shoots[rng.integers(len(shoots))]
            if rng.random() < .5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            img = img.rotate(rng.uniform(-75,75), Image.Resampling.BICUBIC, expand=True)
            img = img.crop(img.getchannel("A").getbbox())
            # 所属する枝の深さと高さで葉に当たる光を決める。各投影で同じ値を使う。
            exposure = np.clip(.30+.28*pos[2]+.46*np.linalg.norm(pos[:2])
                               +.08*pos[0]-.05*pos[1]+rng.uniform(-.22,.22),0,1)
            sprays.append((pos, span, height, img, exposure))
    units = 2.64
    for i, (yaw, layers) in enumerate([(0.,5), (np.pi/3,5), (2*np.pi/3,4)]):
        pitch = np.radians([8,-32,40][i])
        normal = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)])
        across = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        up = np.cross(normal, across)
        depth = np.array([s[0]@normal for s in sprays])
        planes = np.linspace(-.83,.83,layers)
        slots = np.abs(depth[:,None]-planes).argmin(1)
        for n, plane in enumerate(planes):
            projected = Image.new("RGBA",(size,size))
            for si in np.argsort(depth):
                if slots[si] != n:
                    continue
                pos, span, height, img, exposure = sprays[si]
                x, y = size*(.5+(pos@across)/units), size*(.5-(pos@up)/units)
                w, h = round(size*span/units), round(size*height/units)
                thumb = img.resize((w,h), Image.Resampling.LANCZOS)
                rgba = np.array(thumb)
                rgba[:,:,:3] = np.clip(rgba[:,:,:3]*(.46+1.58*exposure**1.4),0,255).astype(np.uint8)
                projected.alpha_composite(Image.fromarray(rgba),(round(x-w/2),round(y-h/2)))
            idx = i*5+n
            x, y = idx%4*CELL+PAD, idx//4*CELL+PAD
            atlas[y:y+size,x:x+size] = projected
            # 3投影の縦横・高さは共通。空白の余白を除いて形とUVを同時に切り詰める。
            l,t,r,b = projected.getchannel("A").getbbox()
            rect = [(l,b),(r,b),(r,t),(l,t)]
            coords = [plane*normal + units*((u/size-.5)*across+(.5-v/size)*up) for u,v in rect]
            cards[idx]["volume_xyz"] = np.array(coords).tolist()
            cards[idx]["uv"] = [[(x+u)/ATLAS,1-(y+v)/ATLAS] for u,v in rect]
            cards[idx]["axis"] = i
            cards[idx]["layer"] = n


def bake():
    parts = read_parts()
    leaf_positions = next(p[3] for p in parts if p[-1])[::105]
    centers, _ = kmeans2(leaf_positions, 7, iter=35, minit="++", seed=41)
    tree = cKDTree(centers)
    groups = []
    for _, _, _, cent, *_ in parts:
        # 枝先の境界を直線で切らず、小枝のスケールで互い違いにする。
        displacement = .095 * np.sin(cent[:, [1, 2, 0]]*17 + cent[:, [2, 0, 1]]*6)
        groups.append(tree.query(cent + displacement)[1])
    atlas = np.zeros((ATLAS, ATLAS, 4), np.uint8)
    cards = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "project.dylib"
        subprocess.run(["cc", "-O3", "-shared", str(Path(__file__).with_name("project.c")), "-o", str(lib)], check=True)
        project = ctypes.CDLL(str(lib)).project
        ptr = ctypes.c_void_p
        project.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ptr, ptr]
        project.restype = None
        for g, center in enumerate(centers):
            subsets = [np.ascontiguousarray(p[2][labels == g], np.uint32) for p, labels in zip(parts, groups)]
            points = np.vstack([p[0][np.unique(f)] for p, f in zip(parts, subsets)])
            radial = np.arctan2(center[1]+.62, center[0]-.05)
            for k in range(2):
                yaw = radial + [.24, 1.83][k]
                pitch = [.34, .93][k] + .18*np.sin(g)
                right = np.array([-np.sin(yaw), np.cos(yaw), 0])
                normal = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)])
                up = np.cross(normal, right)
                plane = np.stack([right, up, normal], axis=1)
                projected = (points-center) @ plane
                lo, hi = projected.min(0), projected.max(0)
                scale = (DRAW-6) / (hi-lo)[:2]
                image = np.zeros((DRAW, DRAW, 4), np.uint8)
                depth = np.full((DRAW, DRAW), -np.inf, np.float32)
                for (loc, uv, _, _, shade, tex, _), faces in zip(parts, subsets):
                    pos = (loc-center) @ plane
                    pos[:, :2] = (pos[:, :2]-lo[:2])*scale+3
                    pos[:, 1] = DRAW-pos[:, 1]
                    args = [np.ascontiguousarray(x, np.float32) for x in (pos, uv, shade)]
                    project(DRAW, len(faces), faces.ctypes.data, *(x.ctypes.data for x in args),
                            tex.ctypes.data, tex.shape[0], depth.ctypes.data, image.ctypes.data)
                # 太い主枝は立体側で受け持ち、葉から離れた切断面を板に残さない。
                r, gr, b, alpha = image.transpose(2, 0, 1).astype(float)
                foliage = (alpha>0) & (gr>r*1.06) & (gr>b*1.2)
                gap = distance_transform_edt(~foliage)
                wood = (alpha>0) & ~foliage
                image[wood, 3] = (255*np.clip(1-(gap[wood]-9)/18, 0, 1)).astype(np.uint8)
                # 太い木質部は立体の幹・主枝に任せ、房には細い枝だけを残す。
                thickness = distance_transform_edt(wood)
                image[wood,3] = (image[wood,3]*np.clip(2.5-thickness[wood],0,1)).astype(np.uint8)
                image[wood, :3] = (image[wood, :3]*.45).astype(np.uint8)
                index = 2*g+k
                x, y = index%4*CELL+PAD, index//4*CELL+PAD
                size = CELL-2*PAD
                tile = np.array(Image.fromarray(image).resize((size, size), Image.Resampling.LANCZOS))
                # 投影の境界で別枝の葉先だけが孤立した場合、その小片は使わない。
                mask = tile[:,:,3]>80
                islands, count = label(distance_transform_edt(~mask)<5.5)
                mass = np.bincount(islands[mask], minlength=count+1)
                supported = islands==np.argmax(mass)
                tile[~supported,3]=0
                atlas[y:y+size, x:x+size] = tile
                l, h = lo[:2]-3/scale, hi[:2]+3/scale
                xyz = [center+right*s+up*t for s,t in [(l[0],l[1]),(h[0],l[1]),(h[0],h[1]),(l[0],h[1])]]
                uv = [[(x+s*size)/ATLAS, 1-(y+(1-t)*size)/ATLAS] for s,t in [(0,0),(1,0),(1,1),(0,1)]]
                cards.append({"xyz": np.array(xyz).tolist(), "uv": uv, "group": g})
    bake_volume(atlas, cards)
    ref = np.array(Image.open(ASSET.parent / "trees_light/trees_light.png").convert("RGBA"))[1450:1710,1060:1940]
    def green(a):
        r,g,b,t = a.transpose(2,0,1).astype(float)
        return (t>210) & (g>1.06*r) & (g>1.3*b)
    goal = np.median(ref[green(ref),:3], axis=0)
    source = np.median(atlas[green(atlas),:3], axis=0)
    rgb = atlas[:,:,:3].astype(float)
    leaf = (rgb[:,:,1]>rgb[:,:,0]) & (rgb[:,:,1]>1.2*rgb[:,:,2])
    # 同じ緑の中央値へ合わせ、房の中の濃淡は保持する。
    screenshot = np.array(Image.open(ROOT/"export/plants_std/ref/q2.jpg").convert("RGBA"))[0:168,1480:1810]
    forest = screenshot[green(screenshot), :3]
    valid = green(atlas)
    # 日なたの上位階調を残す。元の拡散色の中央値だけを移すと黒緑一色になる。
    levels = [0, 12, 35, 55, 78, 90, 98, 100]
    in_values = np.percentile(rgb[valid,1],levels)
    out_values = np.percentile(forest[:,1],levels)
    out_values = .55*out_values+.45*np.array([16,25,32,45,67,86,105,131])
    out_values = np.minimum(out_values,[18,27,34,46,68,88,108,135])
    luminance = np.interp(rgb[leaf,1],in_values,out_values)
    tint = rgb[leaf] / np.maximum(rgb[leaf,1:2],1)
    tint *= (goal/goal[1])/(source/source[1])
    rgb[leaf] = tint*luminance[:,None]
    # 中央値を既存林に合わせつつ、光の当たる葉の階調を残す。
    rgb[leaf] *= (1+.15*np.clip((luminance-40)/78,0,1))[:,None]
    rgb *= goal / np.median(rgb[valid], axis=0)
    atlas[:,:,:3] = np.clip(np.rint(rgb),0,255).astype(np.uint8)
    for i in range(len(cards)):
        x, y = i%4*CELL, i//4*CELL
        tile = atlas[y:y+CELL,x:x+CELL]
        nearest = distance_transform_edt(tile[:,:,3]<48, return_distances=False, return_indices=True)
        empty = tile[:,:,3]<48
        tile[empty,:3] = tile[nearest[0][empty],nearest[1][empty],:3]
    bark = Image.open(SOURCE / "textures/tree_small_02_diff_2k.jpg").convert("RGBA")
    bark = bark.crop((1030, 285, 1245, 1525)).resize((1024,512), Image.Resampling.LANCZOS)
    atlas[1536:,1024:] = np.asarray(bark)
    atlas[1536:,1024:,:3] = (atlas[1536:,1024:,:3]*.77).astype(np.uint8)
    Image.fromarray(atlas).save(ASSET/"broadleaf_summer.png")
    meta = {"cards": cards, "old_median": source.tolist(), "target_median": goal.tolist()}
    (Path(__file__).with_name("boughs.json")).write_text(json.dumps(meta, indent=2)+"\n")
    print("葉色", source, "→", goal)


if __name__ == "__main__":
    bake()

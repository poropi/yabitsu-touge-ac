"""蓑毛の試験版KN5を写真と同じ視点で描画し、比較画像を作る。"""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.s1_uehara_preview import scene_meshes
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo, kn5_patch, s1_roadside
from yabitsu.kominoge_stage import write_json
from yabitsu.minoge_m02_ground import FORMAL, MAIN, REFERENCE, WORK, Ground, Layout
from yabitsu.minoge_m02_stage import MODEL

EXTRA = ("m150_f","m080_f","p025_l","p025_r","p080_f","p080_b","p150_f","p150_b")
NAMES = {
    "m110_f":"南の坂から上り","m050_f":"石積みと赤い縞","m025_f":"折り返し場の手前",
    "p000_f":"横断歩道へ上り","p025_f":"蓑毛橋から上り","p050_f":"橋の北から上り",
    "p110_f":"北の曲がり","m050_b":"石積みを下る","p000_b":"バス停前を下る",
    "p050_b":"橋へ向かう下り","p110_b":"北から下り","p000_l":"折り返し場の正面",
    "p000_r":"道路東の生け垣","m025_r":"林道の入口","m150_f":"南端から上り",
    "m080_f":"路面の「40」を上り側から","p025_l":"蓑毛橋の西側","p025_r":"蓑毛橋の東側",
    "p080_f":"舗装の境目と表示板","p080_b":"舗装の境目を下る","p150_f":"北端から上り",
    "p150_b":"北端から下り",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cameras(ground):
    orig=read(REFERENCE/"work/jobs_before.json")
    available={row["name"].removeprefix("minoge_"):row for row in read(REFERENCE/"work/jobs_all.json")}
    jobs=orig+[available[name] for name in EXTRA]
    for row in jobs:
        xy=np.array(geo.to_local(row["lat"],row["lon"]))
        z=ground.road_z(xy[None])[0]
        h,p=np.radians([row["yaw"],row["pitch"]])
        row.update(position=[*xy,z+2.50],aim=[math.sin(h)*math.cos(p),math.cos(h)*math.cos(p),-math.sin(p)],
                   title=NAMES[row["name"].removeprefix("minoge_")],eye_height_m=2.50)
    xy=ground.layout.at([24.4],-1.70)[0]
    z=ground.road_z(xy[None])[0]
    look=ground.layout.at([15.6],-1.70)[0]
    aim=np.r_[look-xy,-.88]
    extra={"name":"m02_driver_40","position":[*xy,z+1.20],"aim":aim.tolist(),"fov":67.,"eye_height_m":1.20}
    return jobs,extra


def prepare(stage, scratch, jobs, extra, center, *, view_size=(900, 600), samples=16, top_size=340.):
    track=stage/"yabitsu"
    files=s1_roadside.model_files((track/"models_s2_up.ini").read_bytes())
    origin=np.r_[center,318.]

    def radius(file, name):
        if file=="yabitsu_horizon.kn5":
            return 27000.
        if name.startswith(("TERRAIN_FAR_","1GRASS_track_mid_","mtsplit_track_mid_")):
            return 5300.
        return 250.

    parts,mats=scene_meshes(track,track,files,center,scratch,250.,radius_for=radius)
    with kn5_patch.open_flat(track/MODEL) as flat:
        for (filename,i),meta in mats.items():
            if filename != MODEL:
                continue
            meta["alpha_ref"]=flat.alpha_ref[i]
            meta["blend"]=flat.blend[i]
            normal=flat.normal_textures[i]
            if not normal:
                continue
            path=scratch/Path(normal).with_suffix(".png").name
            if not path.is_file():
                a,b=flat.texture_ranges[normal]
                with Image.open(BytesIO(flat.data[a:b])) as img:
                    img.save(path)
            meta["normal_texture"]=path.name

    arrays,meta={},[]
    for i,(name,xyz,f,mat,uv,normals) in enumerate(parts):
        if name.startswith("TREES_s1_"):
            continue  # CSP hides these cards in the formal track.
        key=f"mesh_{i:04}"
        tri=xyz[f].astype(float)
        include=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-9
        if not include.any():
            continue
        used,remap=np.unique(f[include].ravel(),return_inverse=True)
        arrays[f"{key}_xyz"]=(xyz[used]-origin).astype("f4")
        arrays[f"{key}_faces"]=remap.reshape(-1,3)
        arrays[f"{key}_uv"]=uv[used]
        arrays[f"{key}_normals"]=normals[used]
        meta.append([key,name,mats[mat]])
    np.savez(scratch/"scene.npz",**arrays)
    views={j["name"]:{"position":(np.asarray(j["position"])-origin).tolist(),"aim":j["aim"],
                       "fov":j["fov"],"filename":j["name"]+".png",
                       **({"camera_up":j["camera_up"]} if "camera_up" in j else {})}
           for j in [*jobs, *([extra] if extra else [])]}
    write_json(scratch/"scene.json", {"meshes": meta, "views": views, "top_size_m": top_size,
                                      "view_size": view_size, "samples": samples})


def render(stage, jobs, extra, center, *, record="comparison_m02.json", view_size=(900, 600),
           samples=16, top_size=340.):
    views=stage/"views"
    views.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=stage) as temp:
        scratch=Path(temp)
        prepare(stage, scratch, jobs, extra, center, view_size=view_size, samples=samples, top_size=top_size)
        subprocess.run([str(config.BLENDER_EXE),"-b","--factory-startup","--python-exit-code","1",
                        "--python",str(config.PROJECT_ROOT/"blender_scripts/render_kominoge_t02.py"),
                        "--",str(scratch),str(views)],check=True)
    write_json(stage/record,{"camera_jobs":jobs,"driver":extra,"top_size_m":top_size,
                                          "center_xy_m":center.tolist()})


def street_images(jobs, views, notes, *, output=WORK/"m02_sv_compare.jpg"):
    w,h=580,387
    stride_w,stride_h=w*2+18,h+62
    canvas=Image.new("RGB",(stride_w*2+10,stride_h*math.ceil(len(jobs)/2)+62),"#1b1e20")
    pen=ImageDraw.Draw(canvas)
    title=ImageFont.truetype(config.font_file("gothic"),24)
    font=ImageFont.truetype(config.font_file("gothic"),17)
    pen.text((10,11),"蓑毛のバス停周辺　左が現地の写真、右が試験版。",font=title,fill="white")
    for i,job in enumerate(jobs):
        x=8+stride_w*(i%2)
        y=56+stride_h*(i//2)
        pen.text((x,y),job["title"],font=font,fill="white")
        y+=24
        for side,path in enumerate((Path(job["photo"]),views/f"{job['name']}.png")):
            with Image.open(path) as src:
                canvas.paste(src.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),(x+side*(w+3),y))
        detail=notes.get(job["name"],{})
        for a,b,c,d in detail.get("boxes",[]):
            right=x+w+3
            pen.rectangle((right+a*w,y+b*h,right+c*w,y+d*h),outline="#ee4b43",width=3)
        pen.text((x,y+h+3),detail.get("note",""),font=font,fill="#ffaaa3")
    canvas.save(output,quality=94,subsampling=0)


def top_images(views, notes, *, output=WORK/"m02_top_compare.jpg"):
    size=1200
    paths=[WORK/"m02_aerial_gsi.jpg",views/"top.png"]
    sheet=Image.new("RGB",(size*2,size+89),"#1b1e20")
    font=ImageFont.truetype(config.font_file("gothic"),23)
    draw=ImageDraw.Draw(sheet)
    for i,(path,title) in enumerate(zip(paths,("国土地理院の空中写真","試験版を真上から"),strict=True)):
        with Image.open(path) as src:
            sheet.paste(src.convert("RGB").resize((size,size),Image.Resampling.LANCZOS),(i*size,42))
        draw.text((i*size+12,6),title+"　340 m 四方・上が北",font=font,fill="white")
    for a,b,c,d in notes.get("boxes",[]):
        draw.rectangle((size*(1+a),42+b*size,size*(1+c),42+d*size),outline="#ee4b43",width=3)
    draw.text((15,size+52),notes.get("note",""),font=font,fill="#ffaaa3")
    sheet.save(output,quality=94,subsampling=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("--render",action="store_true")
    p.add_argument("--notes",type=Path)
    p.add_argument("--formal",type=Path,default=FORMAL)
    args=p.parse_args()
    stage=args.stage.resolve()
    layout=Layout()
    center=layout.at([85.])[0]
    jobs,extra=cameras(Ground(layout,args.formal))
    if args.render:
        render(stage,jobs,extra,center)
    aerial=WORK/"m02_aerial_gsi.jpg"
    if not aerial.is_file():
        upscaled_aerial(center,340.,1360).save(aerial,quality=96)
    notes=read(args.notes) if args.notes else {}
    street_images(jobs,stage/"views",notes.get("street",{}))
    top_images(stage/"views",notes.get("top",{}))


if __name__=="__main__":
    main()

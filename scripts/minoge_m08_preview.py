"""現地の撮影点でM07とM08を照合し、既存の運転席42視点も同じ条件で描く。"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from scripts import minoge_m02_preview as preview, minoge_m05_preview as camera
from scripts.minoge_m07_preview import render
from scripts.split_top import upscaled_aerial
from yabitsu import config, geo
from yabitsu.kominoge_stage import write_json
from yabitsu.kominoge_t04_placement import Height
from yabitsu.minoge_m02_ground import REFERENCE, WORK, Layout
from yabitsu.minoge_m06_audit import read_surfaces

BASE = WORK/"build_m07.final"
GROUPS = [
    ["00_b"], ["02_f","03_b"], ["03_f"], ["07_f"], ["08_f"], ["09_b"], ["10_b"],
    ["12_f"], ["13_f","h08_near"], ["18_f","19_f","20_f","20_b"], ["18_f","19_f"], ["19_b"],
]


def cameras(stage):
    archive = preview.read(WORK/"build_m06.finish/comparison_m06.json")["camera_jobs"]
    drivers = [j for j in archive if j["name"].endswith("_driver")]
    assert len(drivers)==42 and all(j["eye_height_m"]==1.2 for j in drivers)
    photos = {j["id"].removeprefix("m05_"):j for j in preview.read(WORK/"m05_photo_positions.json")}
    photos.update({j["id"]:j for j in preview.read(stage/"bridge_shots.json")})
    measured = preview.read(REFERENCE/"around/work/m03_compare_camera_measure.json")
    surfaces,_ = read_surfaces(BASE/"yabitsu",Layout())
    road = Height(np.concatenate([surfaces["road"],surfaces["gutter"]]))
    jobs={}
    for key in dict.fromkeys(k for group in GROUPS for k in group):
        shot=photos[key]
        xy=np.asarray(geo.to_local(shot["lat"],shot["lon"]))
        record=measured.get(shot["panoid"],{})
        eye=record.get("road_plane_vertical_m",2.1)
        ref=stage/shot["file"] if key=="h08_near" else WORK/"m05_photos"/shot["file"]
        title=("枝道の対岸から見たH08" if key=="h08_near" else
               next(j["title"] for j in drivers if j["name"]==f"m06_{key}_driver").replace("運転席","現地撮影点"))
        jobs[key]=dict(name="actual_"+key, title=title,position=[*xy,road(xy)[0]+eye],
                       aim=camera.direction(shot["heading"],shot["pitch_up_deg"]),
                       fov=camera.horizontal_fov(shot["vertical_fov_deg"]),photo=str(ref),url=shot["resolved_url"],
                       panorama=shot["panoid"],eye_height_m=eye,height_estimated=not bool(record))
        if not np.isfinite(jobs[key]["position"]).all():
            raise ValueError(key)
    return jobs,drivers


def sheet(path,rows, *, headings=("現地写真", "M07", "M08")):
    font=ImageFont.truetype(config.font_file("gothic"),27)
    w,h=camera.SIZE
    page=Image.new("RGB",(3*w+12,48+(h+44)*len(rows)),"#25282b")
    draw=ImageDraw.Draw(page)
    for i,label in enumerate(headings):
        draw.text((12+i*(w+6),6),label,font=font,fill="white")
    for index,(title,paths) in enumerate(rows):
        y=48+index*(h+44)
        draw.text((12,y),title,font=font,fill="white")
        for i,p in enumerate(paths):
            with Image.open(p) as pic:
                if pic.size!=(w,h):
                    raise ValueError(f"{p} の解像度が違います")
                page.paste(pic.convert("RGB"),(i*(w+6),y+39))
    page.save(path,quality=94,subsampling=0)


def main(stage,action):
    jobs,drivers=cameras(stage)
    if action=="before":
        write_json(stage/"comparison_cameras.json",dict(photo_jobs=jobs,driver_jobs=drivers))
        render(BASE,stage/"before_views",list(jobs.values()))
    elif action=="after":
        render(stage,stage/"views",[*jobs.values(),*drivers])
    else:
        def row(j,old):
            f=j["name"]+".png"
            return j["title"],(j["photo"],old/f,stage/"views"/f)
        for i,keys in enumerate(GROUPS,1):
            sheet(WORK/f"m08_fix_{i:02}.jpg",[row(jobs[k],stage/"before_views") for k in keys])
        for i in range(0,len(drivers),4):
            sheet(WORK/f"m08_review_{i//4+1:02}.jpg",[row(j,BASE/"views") for j in drivers[i:i+4]])
        center=Layout().at([95.])[0]
        aerial=upscaled_aerial(center,camera.TOP_SIZE,1562).convert("RGB")
        old=Image.open(BASE/"views/top.png").convert("RGB")
        new=Image.open(stage/"views/top.png").convert("RGB")
        size=aerial.width
        page=Image.new("RGB",(2*size,2*(size+48)),"#25282b")
        pen=ImageDraw.Draw(page)
        font=ImageFont.truetype(config.font_file("gothic"),27)
        for i,(pic,title) in enumerate([(aerial,"地理院空中写真"),(old,"M07"),(Image.blend(aerial,new,.5),"空中写真とM08"),(new,"M08")]):
            x,y=i%2*size,i//2*(size+48)
            pen.text((x+12,y+5),title+"　北が上・400 m四方",font=font,fill="white")
            page.paste(pic,(x,y+48))
        page.save(WORK/"m08_top_compare.jpg",quality=95,subsampling=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("action",choices=["before","after","sheets"])
    a=p.parse_args()
    main(a.stage.resolve(),a.action)

"""北原の配置と撮影に共通の真東・真北・標高差（m）。"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/landmarks/kitahara_around'
WORK = ROOT / 'export/compare/kitahara_goal/around/work'
SITE = json.loads((ASSET / 'site.json').read_text())
ORIGIN = SITE['origin']
ROAD = np.array(SITE['road_enz_m'])
GROUND = np.load(ASSET / SITE['ground_file'])['relative_height']

# 国土地理院の屋根と道路端、現地写真の入口と植え込みから拾った敷地。
YARD = [(3.4,-6.4),(5.4,-6.7),(7.8,-10.5),(13,-13.5),(21,-17.2),(31,-12),
        (51,18),(49,29),(40,41),(29,40),(17,34),(11,31),(2.0,22),(2.3,14),(2.6,7.7)]
ENTRY = [(3.6,-6.4),(5.4,-6.7),(10,-8.7),(12.8,-5.6),(14.2,2.4),(9.3,5.2),(3.0,7.6)]

def en(lat,lon):
    return (np.stack(np.broadcast_arrays((np.asarray(lon)-ORIGIN['lon'])*ORIGIN['meters_per_degree_lon'],
                                         (np.asarray(lat)-ORIGIN['lat'])*ORIGIN['meters_per_degree_lat']),axis=-1))
def ll(x,y):
    return ORIGIN['lat']+y/ORIGIN['meters_per_degree_lat'], ORIGIN['lon']+x/ORIGIN['meters_per_degree_lon']
def height_grid(x,y):
    a,b=SITE['ground_origin_m'];step=SITE['ground_step_m']
    u=np.clip((np.asarray(x)-a)/step,0,GROUND.shape[1]-1.000001)
    v=np.clip((np.asarray(y)-b)/step,0,GROUND.shape[0]-1.000001)
    i=u.astype(int);j=v.astype(int);u=u-i;v=v-j
    return (1-u)*(1-v)*GROUND[j,i]+u*(1-v)*GROUND[j,i+1]+(1-u)*v*GROUND[j+1,i]+u*v*GROUND[j+1,i+1]
def grade(x,y):
    # 小屋の基部は撮影点K24の路面より約0.2 m上。緩い砂利庭の横断勾配を推定。
    return -.046+.014*np.asarray(x)-.009*np.asarray(y)
def placement_height(x,y,group):
    if group=='houses' and 108<y<123 and 26<x<42:
        return float(height_grid(19.51,106.16))+.30
    if group == 'houses' or x>60:
        return float(height_grid(x,y))
    return float(grade(x,y))
def camera_ground(x,y):
    n=np.argmin((ROAD[:,0]-x)**2+(ROAD[:,1]-y)**2)
    if np.linalg.norm(ROAD[n,:2]-[x,y])<8:
        return float(ROAD[n,2])
    return float(height_grid(x,y))

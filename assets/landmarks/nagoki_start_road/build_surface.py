"""修正済みの舗装を組み、点字・北口の白しまを実際の上面に沿わせる。通常のPython（Shapely 2.1以上）で実行。"""
from pathlib import Path
import json,math,sys
from functools import lru_cache
from shapely.geometry import Polygon,LineString,Point
from shapely import constrained_delaunay_triangles
import numpy as np
from shapely.ops import unary_union
A=Path(__file__).resolve().parent
D=json.loads((A/'layout.json').read_text()); H=D['height_field']; step=H['step_m']
def grid(i,j):return H['x0']+i*step,H['y0']+j*step,H['z_m'][j][i]
def height(x,y):
    u=(x-H['x0'])/step;v=(y-H['y0'])/step;i=math.floor(u);j=math.floor(v);a=u-i;b=v-j
    z00=grid(i,j)[2];z11=grid(i+1,j+1)[2]
    if a>b:return z00*(1-a)+grid(i+1,j)[2]*(a-b)+z11*b
    return z00*(1-b)+grid(i,j+1)[2]*(b-a)+z11*a
@lru_cache(maxsize=None)
def cells(i,j):
    a,b,c,d=[grid(x,y)[:2] for x,y in [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]]
    return Polygon([a,b,c]),Polygon([a,c,d])
def polys(g):
    if g.is_empty:return
    if g.geom_type=='Polygon':
        if g.area>1e-6:yield g
    else:
        for part in getattr(g,'geoms',[]):yield from polys(part)
walks={w['id']:(LineString(w['points_xy']),w) for w in D['walks']}
def rise(c,x,y):
    path,w=walks[c];s=path.project(Point(x,y));h=w['curb_height_m']
    for cut in w['cuts']:
        dist=max(0,abs(s-cut['station_m'])-cut['length_m']/2)
        t=min(1,dist/w['ramp_transition_m']);h=min(h,cut['height_m']+(.15-cut['height_m'])*t)
    return h
gates=[(LineString(g['points_xy']),g) for g in D.get('entrance_grades',[])]
def gate_height(x,y,nominal):
    for line,g in gates:
        dist=line.distance(Point(x,y));t=max(0.,1-dist/g['transition_m'])
        if t>0:
            target=g['top_z_m']
            if 'end_z_m' in g:
                u=line.project(Point(x,y),normalized=True);a,b=g['end_z_m'];target=a+(b-a)*u
            return nominal+(target-nominal)*t*t*(3-2*t)
    return nominal
def polygons(row):
    if row['style']=='line':
        return LineString(row['points_xy']).buffer(row['width_m']/2,cap_style='flat',join_style='mitre')
    return unary_union([Polygon(a['shell'],a['holes']).buffer(0) for a in row['polygons']])
def group(row):
    surf=row.get('surface');m=row['material'];c=row.get('corner','')
    if surf=='drive':return '車道 '+row['name']
    if surf in ('walk','curb','vertical','gutter','grate','cover','tactile','repair'):return {'walk':'歩道舗装 ','curb':'縁石 天端 ','vertical':'縁石 立上り ','gutter':'側溝 ','grate':'側溝 格子蓋 ','cover':'丸い点検蓋 ','tactile':'点字ブロック ','repair':'舗装の補修 '}[surf]+c+m
    if row['id'].startswith('Z_') or row['id'].startswith('EB_ZEBRA') or '横断歩道' in row['name']:return '横断歩道 '+row['id'].split('_')[0]
    if '矢印' in row['name'] or any(t in row['name'] for t in ['右折','左折','直進']) and '待機' not in row['name']:return '進行方向の矢印'
    if row['id'].startswith('EB_TEXT') or '文字' in row['name'] or '40' in row['name'] or '止まれ' in row['name']:return '路面の文字'
    if row['id'].startswith('STOP') or '停止線' in row['name']:return '停止線'
    if row['id'].startswith('EDGE_'):return '路肩の白線'
    if row['id'].startswith('C_WAIT'):return '右折待機線'
    if '導流' in row['name'] or 'ハッチ' in row['name']:return '導流帯'
    return '路面の線 '+m
out={}
def put(row,vertices):
    name=group(row);batch=out.setdefault(name,dict(faces=[],materials=[],uv=[],ids=[]))
    mat=row['material'];s=row.get('surface');pos=row.get('origin_xy',[0.,0.]);angle=row.get('rotation_rad',0);cs=math.cos(angle);sn=math.sin(angle)
    scale={'junction':1.4,'prefecture':1.6,'walk':.9,'curb':.65,'plant':.72,'white':.75,'orange':.75,'repair':1.4}.get(mat,1)
    if mat.startswith('tactile'):u,v=.3,.3
    elif mat in ('iron_cover','grating'):u,v=row.get('texture_length_m',row['length_m']),row['width_m']
    else:u,v=scale,scale
    uv=[]
    for x,y,z in vertices:
        a=x-pos[0];b=y-pos[1];uv.append([round((cs*a+sn*b)/u,5),round((-sn*a+cs*b)/v,5)])
    precision=5 if s in (None,'repair') and not row['id'].startswith('Z_N') else 7
    batch['faces'].append([[round(x,precision),round(y,precision),round(z,precision)] for x,y,z in vertices]);batch['materials'].append(mat);batch['uv'].append(uv);batch['ids'].append(row['id'])
supports=[]
for old in D.get('existing_support',[]):
    for face in old['faces']:
        g=Polygon([v[:2] for v in face]).buffer(0)
        if g.is_empty or g.area<.02:continue
        m=np.array([[x,y,1.] for x,y,z in face]);zz=np.array([z for x,y,z in face])
        co=np.linalg.lstsq(m,zz,rcond=None)[0]
        if max(abs(m@co-zz))<.25:supports.append((g.bounds,g,co))
def place_on_surface(row,shape):
    # 既作と今回の歩道の境で高さが異なるとき、板を両者の境で切って各上面に直接置く。
    # 各部の実際の面で分割し、境をまたぐ斜めの浮き板を避ける。
    candidates=[]
    for bounds,g,co in supports:
        if g.intersects(shape):candidates.append((g,co))
    targets=('歩道舗装','縁石 天端') if row.get('surface')=='tactile' else ('車道 ','側溝 gutter')
    bounds=shape.bounds
    for name,data in out.items():
        if not name.startswith(targets):continue
        for f in data['faces']:
            xmin=min(p[0] for p in f);xmax=max(p[0] for p in f);ymin=min(p[1] for p in f);ymax=max(p[1] for p in f)
            left,bot,right,top=bounds
            if xmax<left or xmin>right or ymax<bot or ymin>top:continue
            g=Polygon([p[:2] for p in f]).buffer(0)
            if g.is_empty or not g.intersects(shape):continue
            m=np.array([[x,y,1.] for x,y,z in f]);co=np.linalg.lstsq(m,[z for x,y,z in f],rcond=None)[0]
            candidates.append((g,co))
    sample=shape.representative_point();xy1=[sample.x,sample.y,1.]
    for g,co in sorted(candidates,key=lambda p:float(p[1]@xy1),reverse=True):
        inter=shape.intersection(g)
        for part in polys(inter):
            for face in constrained_delaunay_triangles(part).geoms:
                if face.area<1e-5:continue
                path=list(face.exterior.coords)[:-1]
                if not face.exterior.is_ccw:path.reverse()
                put(row,[(x,y,float(co[0]*x+co[1]*y+co[2]+.005)) for x,y in path])
        shape=shape.difference(g)
        if shape.is_empty:break
def build():
    rows={r['id']:r for r in D['features']}
    paving=json.loads((A/'pavement.json').read_text())
    for key, faces in paving.items():
        for face in faces:
            put(rows[key],face)
    out.update(json.loads((A/'fixed_covers.json').read_text()))
    paintable=unary_union([polygons(r) for r in D['features'] if r.get('surface')=='drive']+
                          [Polygon([p[:2] for p in f]).buffer(0) for row in D['existing_support'] if '側道の舗装' in row['name'] for f in row['faces']])
    for row in D['features']:
        s=row.get('surface','paint')
        if row['id'] in paving or s in ('grate','cover'):
            continue
        g=polygons(row)
        if s=='paint':g=g.intersection(paintable)
        if s=='tactile' or row['id'].startswith('Z_N'):
            place_on_surface(row,g);continue
        # The remaining paint and repairs keep their original O09 coordinates.
        lifted={'repair':.0017,'paint':.007}[s]
        def coord(x,y):
            return x,y,gate_height(x,y,height(x,y))+lifted
        for polygon in polys(g):
            x0,y0,x1,y1=polygon.bounds
            for i in range(math.floor((x0-H['x0'])/step),math.ceil((x1-H['x0'])/step)):
                for j in range(math.floor((y0-H['y0'])/step),math.ceil((y1-H['y0'])/step)):
                    for tri in cells(i,j):
                        if not polygon.intersects(tri):continue
                        for p in polys(polygon.intersection(tri)):
                            parts=constrained_delaunay_triangles(p).geoms if len(p.exterior.coords)>5 or p.interiors else [p]
                            for face in parts:
                                if face.area<1e-6:continue
                                points=list(face.exterior.coords)[:-1]
                                if not face.exterior.is_ccw:points.reverse()
                                put(row,[coord(x,y) for x,y in points])
    return out
if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False,separators=(',',':')))

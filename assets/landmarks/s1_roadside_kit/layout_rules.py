"""R02見本を選んで変換する純粋関数。入出力はメートルのローカルBlender座標。

計画は写真で確定した連続区間ごとに呼ぶ。車庫・門の開口や既存の壁をまたがない。
rows に R01 CSV、anchors に「上り向きに」並ぶ現地境界の (x,y,z) を渡す。
このモジュールはコース、配置表、KN5へ書き込まない。
"""
import bisect
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def eligible(rows):
    """候補の抽出だけ。根拠写真が同じでも未確認・違う・既設は足さない。"""
    return [r for r in rows if r['ゲームの状態']=='無い']


def model(slug):
    path=ROOT/slug
    if path.parent!=ROOT or not (path/'models.json').is_file():
        raise ValueError(f'見本がありません: {slug}')
    return json.loads((path/'asset.json').read_text())


def point_frame(origin, facing):
    """門・木・小屋・標識用。facingは正面(裏面見本は金具側)から観察者への水平ベクトル。"""
    x,y=facing[:2]
    length=math.hypot(x,y)
    if not length:
        raise ValueError('正面方向が未指定です')
    return dict(origin=list(origin),x_axis=[-y/length,x/length,0],
                y_axis=[-x/length,-y/length,0],z_axis=[0,0,1])


def plan_span(slug,anchors,side):
    """指定された境界の折れ線に沿う。長い手すり・葉を曲げる際は map_vertex を使う。"""
    a=model(slug)
    pitch=a['length']
    if not pitch or side not in ('右','左') or len(anchors)<2:
        raise ValueError('線状見本・2点以上の境界・台帳の左右が必要です')
    knots=[tuple(map(float,p)) for p in anchors]
    if side=='右':
        knots.reverse()
    distance=[0.]
    for p,q in zip(knots,knots[1:]):
        step=math.hypot(q[0]-p[0],q[1]-p[1])
        if step<=0:
            raise ValueError('同一の水平位置が連続しています')
        distance.append(distance[-1]+step)
    total=distance[-1]
    # 挿入門は1組のみ。これを含む開口長・隣のパネル区間は呼出元で切り分ける。
    single=slug=='hoarding_mesh_gate' or a.get('placement_override',{}).get('max_instances')==1
    if single and not .75*pitch<=total<=1.25*pitch:
        raise ValueError('挿入部品の長さに合わせて境界を先に分割してください')
    count=1 if single else max(1,math.floor(total/pitch+.5))
    width=total/count
    cap=a.get('terminal_post',{})
    return dict(model=slug,knots=knots,distance=distance,pitch=pitch,count=count,width=width,
                terminal_post=cap if cap.get('add_at_run_end') else None)


def map_vertex(plan,index,xyz):
    """NPZの位置を境界に沿って写す。Zは足元に足し、支柱を鉛直に保つ。"""
    if not 0<=index<plan['count']:
        raise IndexError(index)
    x,y,z=xyz
    s=(index+x/plan['pitch'])*plan['width']
    ds,pts=plan['distance'],plan['knots']
    i=min(max(0,bisect.bisect_right(ds,s)-1),len(pts)-2)
    p,q=pts[i],pts[i+1]
    step=ds[i+1]-ds[i]
    dx,dy=(q[0]-p[0])/step,(q[1]-p[1])/step
    along=s-ds[i]
    return (p[0]+along*dx-y*dy,p[1]+along*dy+y*dx,p[2]+(q[2]-p[2])*along/step+z)


def terminal_vertex(plan,xyz):
    """models.json の各part.terminal_source_face_ranges [開始, 終了)にのみ適用。"""
    cap=plan['terminal_post']
    if not cap:
        raise ValueError('この見本には別の端柱がありません')
    x,y,z=xyz
    shift=plan['pitch']-cap['end_center_inset_m']-cap['source_center_x_m']
    return map_vertex(plan,plan['count']-1,(x+shift,y,z))


def r04_sample_for(inventory_id):
    """R01の地点IDに対応するR04見本名を返す。表にない地点はNone。"""
    rules = json.loads((ROOT / 'layout_rules.json').read_text())
    row = rules['r04_sample_correspondence']['rows'].get(inventory_id)
    return row['sample'] if row else None

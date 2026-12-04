"""保存した単体の検査原票を集計し、引き渡しの表を出力する。"""
import csv
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from r02_comparisons import ORDER, KIT, WORK, OUT
from r02_materials import decode_levels

sys.path.insert(0,str(KIT))
sys.dont_write_bytecode=True
import layout_rules

TYPES='白い高い壁（仮囲い） ブロック塀 金網 鉄の柵 生け垣 門・門柱 車止め 案内板・道路標識 庭木 物置・小屋'.split()


def read(path):
    return json.loads(path.read_text())


def inspect(n,slug):
    folder=KIT/slug
    w=WORK/slug
    a=read(folder/'asset.json')
    m=read(folder/'models.json')['models'][0]
    check=read(w/'kn5_check.json')
    shape=read(w/'shape.json')
    assert shape['ok'] and all(shape['required_matches'].values())
    assert all(r['ゲームの状態']!='未確認' for r in a['r01'])
    assert hashlib.sha256((folder/m['kn5']).read_bytes()).hexdigest()==check['sha256']
    assert all(x['vertices']<=65535 for x in check['nodes'])
    assert a['comparison_source']['heading_deg'] is not None
    for tex,t in m['textures'].items():
        data=(folder/tex).read_bytes()
        assert hashlib.sha256(data).hexdigest()==t['sha256']
        assert len(list(decode_levels(data)))==t['mip_levels']
    if slug.startswith('hedge_'):
        assert 1.2<=a['dimensions_m'][2]<=2.
    cameras=read(w/'cameras.json')
    assert len(cameras)==4 and {v['eye_height_m'] for v in cameras.values()}=={1.2,2.4}
    assert all(abs(v['vertical_deg']-67.7)<.1 and v['horizontal_deg']==100 for v in cameras.values())
    for f in [OUT/f'r02_kit_{n:02}.jpg',*[w/(k+'.png') for k in [*cameras,'front','left','right','top','rear','oblique']]]:
        with Image.open(f) as img:
            img.verify()
    end=sum(b-s for part in m['parts'] for s,b in part['terminal_source_face_ranges'])
    pitch=a['length']
    if pitch:
        anchors=[(0,0,0),(pitch,0,1)]
        for side in ('左','右'):
            plan=layout_rules.plan_span(slug,anchors,side)
            np.testing.assert_allclose(layout_rules.map_vertex(plan,0,(pitch,0,0)),anchors[side=='左'])
            assert bool(plan['terminal_post'])==bool(end)
            if end and side=='左':
                c=plan['terminal_post']
                centre=layout_rules.terminal_vertex(plan,(c['source_center_x_m'],0,0))
                assert abs(centre[0]-pitch+c['end_center_inset_m'])<1e-5
    else:
        frame=layout_rules.point_frame((4,3,2),(1,0))
        np.testing.assert_allclose(np.cross(frame['x_axis'],frame['y_axis']),frame['z_axis'])
    return dict(number=n,slug=slug,label=a['label'],ids=a['ids'],group=a['group'],dimensions_m=a['dimensions_m'],
        details=a['details'],limits=a['limits'],length=pitch,triangles=m['triangles'],reverse=m['reverse_triangles'],
        terminal_triangles=end,per_10m=m['triangles']*10/pitch if pitch else None,
        dds_bytes=sum(x['bytes'] for x in m['textures'].values()),dds_count=len(m['textures']),draw_nodes=len(check['nodes']),
        mip_levels=sorted({t['mip_levels'] for t in m['textures'].values()}),near_m=min(v['plan_distance_m'] for v in cameras.values()))


def main():
    rows=list(csv.DictReader((OUT/'r01_inventory.csv').open(encoding='utf-8-sig')))
    missing=layout_rules.eligible(rows)
    arr=[inspect(n,slug) for n,slug in enumerate(ORDER,1)]
    ids=[i for a in arr if a['group']=='sign' for i in a['ids']]
    assert set(ids)=={r['id'] for r in missing if r['種類']=='案内板・道路標識'} and len(ids)==9
    assert len(missing)==95 and not list(KIT.rglob('*.jpg'))
    for side in ('左','右'):
        p=layout_rules.plan_span('chainlink_green',[(0,0,0),(9,0,.4),(18,4,1)],side)
        assert p['count']==2
        np.testing.assert_allclose(layout_rules.map_vertex(p,0,(10,0,0)),layout_rules.map_vertex(p,1,(0,0,0)))
    stats=dict(variants=len(arr),groups=len(set(a['group'] for a in arr)),inventory=len(rows),missing=len(missing),
        missing_in_named_types=sum(r['種類'] in TYPES for r in missing),dds_bytes=sum(a['dds_bytes'] for a in arr),
        texture_count=sum(a['dds_count'] for a in arr),kn5_triangles_one_each=sum(a['triangles'] for a in arr),
        comparison_jpegs=len(arr),driving_views=len(arr)*4,orthographic_views=len(arr)*6)
    (WORK/'audit.json').write_text(json.dumps(dict(summary=stats,models=arr),ensure_ascii=False,indent=2)+'\n')
    catalog={}
    for a in arr:
        asset=read(KIT/a['slug']/'asset.json')
        # これらの付帯物は別個のキットとして二重に扱わない。
        optional={'hoarding_white':{'R021'},'chainlink_green':{'R014'},'hoarding_mesh_gate':{'R016'},
                  'hoarding_white_slit':{'R021'}}
        candidates=[r['id'] for r in asset['r01'] if r['ゲームの状態']=='無い' and
                    r['id'] not in optional.get(a['slug'],set())]
        catalog[a['slug']]=dict(label=a['label'],group=a['group'],models=a['slug']+'/models.json',
            unit_m=a['length'] or None,evidence=a['ids'],missing_reference_candidates=candidates,
            placement_override=asset.get('placement_override'),terminal_post=asset.get('terminal_post'),
            facing_comparison=asset.get('view','road'),view_yaw_deg=asset.get('camera_yaw_deg',0))
    routing=dict(frame='Blender meters +X repeat, -Y road, +Z up',catalog=catalog,
                 candidate_note='写真根拠と一致する無い行のみ。開口・重複・取付面は要照合。候補がない行は自動割当しない。',
                 in_named_categories=[dict(id=r['id'],kind=r['種類'],
                     candidates=[k for k,v in catalog.items() if r['id'] in v['missing_reference_candidates']])
                     for r in missing if r['種類'] in TYPES])
    (KIT/'layout_rules.json').write_text(json.dumps(routing,ensure_ascii=False,indent=2)+'\n')
    table=['| 比較・見本 | 外寸 X × Y × Z（m） | 単位 | KN5三角形 | 10 m換算 | 終端柱の追加面 | 描画ノード | DDS（KiB） |','|---|---|---:|---:|---:|---:|---:|---:|']
    basis=['| 見本・R01 ID | 写真から作った部分 | 推定・未再現 |','|---|---|---|']
    for a in arr:
        n=a['number']; slug=a['slug']
        dims=' × '.join(f'{v:.2f}' for v in a['dimensions_m'])
        unit=f"{a['length']:g} m" if a['length'] else '1個'
        norm=f"{a['per_10m']:,.0f}" if a['per_10m'] else '—'
        table.append(f"| [{n:02} {a['label']}](../r02_kit_{n:02}.jpg) | {dims} | {unit} | {a['triangles']:,} | {norm} | {a['terminal_triangles'] or '—'} | {a['draw_nodes']} | {a['dds_bytes']/1024:.1f} |")
        basis.append(f"| [{n:02} {'・'.join(a['ids'])}](../../../assets/landmarks/s1_roadside_kit/{slug}/asset.json) | {a['details']} | {a['limits']} |")
    report=OUT/'work/codex_report_r02.md'
    body=report.read_text()
    for name,lines in [('weights',table),('references',basis)]:
        start=f'<!-- {name} -->';end=f'<!-- /{name} -->'
        before,section=body.split(start)
        _,after=section.split(end)
        body=before+start+'\n\n'+'\n'.join(lines)+'\n\n'+end+after
    report.write_text(body)
    print(stats)


if __name__=='__main__':
    main()

"""12視点の全景と、変更前の通常段がよく見える同一原寸窓を左右に並べる。"""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from yabitsu import config

WORK = ROOT / 'export/plants_std/work/p18/views'
CAMERAS = ROOT / 'export/plants_std/integrate/work/p17_views/cameras.json'
OUT = ROOT / 'export/plants_std/compare/p18_g1_trim.jpg'
PANEL = 960
H = 270
DETAIL = 182
HEADER = 95
ROW = 34 + H + 23 + DETAIL + 10


def detail_box(old):
    # 変更前の通常段の可視面積が最大になる原寸窓を選ぶ。変更後の画像は参照しない。
    # 32 px間隔で候補窓を走査し、同点なら画面中央に近い窓を優先する。
    mask = (old == 1).astype('i4')
    integral = np.pad(mask,((1,0),(1,0))).cumsum(axis=0,dtype='i4').cumsum(axis=1,dtype='i4')
    height,width = old.shape
    yy,xx = np.meshgrid(np.arange(0,height-DETAIL+1,32),np.arange(0,width-PANEL+1,32),indexing='ij')
    counts = integral[yy+DETAIL,xx+PANEL]-integral[yy+DETAIL,xx]-integral[yy,xx+PANEL]+integral[yy,xx]
    seek = np.where(counts == counts.max(),(xx+PANEL/2-width/2)**2+(yy+DETAIL/2-height/2)**2,np.inf)
    where = np.unravel_index(seek.argmin(),seek.shape)
    x,y = int(xx[where]),int(yy[where])
    return x,y,x+PANEL,y+DETAIL


def lod_effects(dest, a, ctrl, old_color_diff):
    """P08と同色再描画で、各画素が実際に参照した最小の縮小段を比べる。"""
    before,after=(np.load(dest/(ver+'_lod.npz'))['tier'] for ver in ('p08','p18_p08color'))
    assert np.array_equal(a,np.where(before>=3,1,before))
    assert np.array_equal(ctrl,np.where(after>=3,1,after))
    # 2048角の元画像。3が第0段、4が第1段、14が第11段の1角。
    lod=np.maximum(before,after).astype(int)-3
    changed=(a==1)^(ctrl==1)
    return {str(2048>>k):{
                'union_visible':int(np.count_nonzero(lod==k)),
                'changed_occupancy':int(np.count_nonzero(changed & (lod==k))),
                'same_dds_rgb_gt8':int(np.count_nonzero((old_color_diff>8) & (lod==k))),
            } for k in range(12)}


def summarize(rows, cameras):
    summary={}
    for label,names in [('forward',[c['name'] for c in cameras if c['group']!='g1_close']),
                        ('upward',[c['name'] for c in cameras if c['group']=='g1_close']),
                        ('all',[c['name'] for c in cameras])]:
        counts=[rows[name] for name in names]
        overall={k:sum(r['old_color_control'][k] for r in counts) for k in counts[0]['old_color_control']}
        first=counts[0]['finest_to_coarsest']
        bins={size:{k:sum(r['finest_to_coarsest'][size][k] for r in counts) for k in first[size]}
              for size in first}
        coarse={k:sum(bins[str(size)][k] for size in (8,4,2,1)) for k in bins['8']}
        summary[label]={'all':overall,'coarsest_4_sizes':coarse,'each_size':bins}
    return summary


def main():
    cams = json.loads(CAMERAS.read_text())
    sheet=Image.new('RGB',(2*PANEL+8,HEADER+ROW*len(cams)),'#192127')
    pen=ImageDraw.Draw(sheet)
    fontpath=config.font_file('gothic')
    heading, body, small = [ImageFont.truetype(fontpath,n) for n in (29,21,16)]
    pen.text((12,6),'通常段の葉の輪郭  ｜  P17と同じ12視点',font=heading,fill='white')
    pen.text((12,51),'P17   通常段 P08 ＋ 最前列 P16',font=body,fill='#e0e9ed')
    pen.text((PANEL+20,51),'P18   通常段 P18 ＋ 最前列 P16',font=body,fill='#e0e9ed')
    counts={}
    for i,c in enumerate(cams):
        d=WORK/c['name']
        a,b=(np.load(d/(name+'_tiers.npz'))['tier'] for name in ('p08','p18'))
        box=detail_box(a)
        x1,y1,x2,y2=box
        stats={}
        y=HEADER+i*ROW
        pen.text((12,y+2),f"{c['label']}    {c['name']}",font=body,fill='white')
        imgs=[]
        for j,(edition,mask) in enumerate(zip(('p08','p18'),(a,b))):
            x=j*(PANEL+8)
            with Image.open(d/(edition+'.png')) as im:
                assert im.size==(5120,1440)
                imgs.append(np.asarray(im))
                overview=im.resize((PANEL,H),Image.Resampling.LANCZOS)
                draw=ImageDraw.Draw(overview)
                draw.rectangle(tuple(round(v*PANEL/im.width) for v in box),outline='#ffd484',width=2)
                sheet.paste(overview,(x,y+34))
                sheet.paste(im.crop(box),(x,y+34+H+23))
            stats[edition] = np.bincount(mask.ravel(),minlength=3).tolist()
            pen.text((x+8,y+34+H+1),f'枠内の原寸   {PANEL} × {DETAIL} px',font=small,fill='#e5cf9e')
        diff=np.abs(imgs[0].astype('i2')-imgs[1].astype('i2')).max(2)
        common=(a!=1)&(b!=1)
        stats.update(window_xyxy=box,changed_rgb=int((diff>0).sum()),
                     invariant_other_errors=int((common & (diff>0)).sum()),
                     delta_more_than_8=int((diff>8).sum()))
        assert stats['invariant_other_errors']==0, c['name']
        with Image.open(d/'p18_p08color.png') as control:
            old_color_diff=np.abs(imgs[0].astype('i2')-np.asarray(control).astype('i2')).max(2)
        ctrl=np.load(d/'p18_p08color_tiers.npz')['tier']
        occupied=(a==1)|(ctrl==1)
        stats['old_color_control']={
            'normal_in_p08': int((a==1).sum()),
            'normal_in_control': int((ctrl==1).sum()),
            'normal_gone': int(((a==1)&(ctrl!=1)).sum()),
            'normal_added': int(((a!=1)&(ctrl==1)).sum()),
            'normal_union': int(occupied.sum()),
            'rgb_delta_gt_0': int((old_color_diff>0).sum()),
            'rgb_delta_gt_8': int((old_color_diff>8).sum()),
            'rgb_delta_gt_24': int((old_color_diff>24).sum()),
            'unaffected_pixels_with_errors': int((~occupied & (old_color_diff>0)).sum()),
            'p18_color_changed_tier_id': int((b!=ctrl).sum()),
        }
        assert not stats['old_color_control']['unaffected_pixels_with_errors']
        stats['finest_to_coarsest'] = lod_effects(d,a,ctrl,old_color_diff)
        counts[c['name']]=stats
    sheet.save(OUT,quality=94,subsampling=0)
    (WORK/'comparison.json').write_text(json.dumps(counts,indent=2))
    (WORK/'coarsest_mips.json').write_text(json.dumps(summarize(counts,cams),indent=2))
    print(OUT,sheet.size,flush=True)


if __name__=='__main__':
    main()

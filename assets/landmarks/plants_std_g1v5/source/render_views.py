"""P15 のカメラ・GPUバッチを使い、P17の12視点を同じ背景・照明で描画。"""
import json
import math
from pathlib import Path
import sys

import gpu
import numpy as np
import OpenImageIO as oiio

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT/'export/plants_std/work'
OUT = WORK/'p18/views'
sys.path.insert(0,str(WORK/'p15'))
import render as r


def shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4','mvp')
    info.push_constant('FLOAT','sizeTex')
    info.push_constant('FLOAT','cutoff')
    info.push_constant('FLOAT','tierID')
    info.push_constant('FLOAT','recordLod')
    for i,(typ,name) in enumerate([('VEC3','pos'),('VEC2','texcoord'),('VEC3','normal')]):
        info.vertex_in(i,typ,name)
    interface = gpu.types.GPUStageInterfaceInfo('view_vary')
    interface.smooth('VEC2','uv')
    interface.smooth('VEC3','nrm')
    info.vertex_out(interface)
    info.sampler(0,'FLOAT_2D','dds')
    info.fragment_out(0,'VEC4','color')
    info.vertex_source('void main(){gl_Position=mvp*vec4(pos,1); uv=texcoord; nrm=normal;}')
    info.fragment_source("""
vec4 mip(float level){
    float w=max(1.0,sizeTex*exp2(-level));
    vec2 origin=level==0.0 ? vec2(0.0) : vec2(sizeTex,sizeTex-2.0*w);
    vec2 xy=origin+clamp(uv*w,vec2(0.5),vec2(w-0.5));
    return texture(dds,xy/vec2(sizeTex*1.5,sizeTex));
}
void main(){
    vec4 c;
    float lod=0.;
    if(tierID==0.0) { c=texture(dds,fract(uv)); }
    else {
        vec2 dx=dFdx(uv)*sizeTex, dy=dFdy(uv)*sizeTex;
        float major=max(length(dx),length(dy)), minor=abs(dx.x*dy.y-dx.y*dy.x)/max(major,0.00001);
        lod=clamp(log2(max(1.0,max(minor,major/8.0))),0.0,log2(sizeTex));
        float l=floor(lod);
        c=mix(mip(l),mip(min(l+1.0,log2(sizeTex))),fract(lod));
    }
    if(c.a<=cutoff) discard;
    float diffuse=max(0.0,dot(normalize(nrm),normalize(vec3(.53,-.32,.785))));
    float id=tierID;
    if(recordLod>0.5 && tierID==1.0) id=3.0+ceil(lod);
    color=vec4(c.rgb*pow(.45+.35*diffuse,1.0/2.2),id/255.);
}
""")
    return gpu.shader.create_from_info(info)


def draw_mesh(proj, tex, cutoff, tier_id, v,uv,n,f):
    r.sh.bind()
    r.sh.uniform_float('mvp',proj)
    r.sh.uniform_float('sizeTex',tex.height)
    r.sh.uniform_float('tierID',tier_id)
    r.sh.uniform_float('recordLod',int(record_lod))
    r.sh.uniform_float('cutoff',cutoff)
    r.sh.uniform_sampler('dds',tex)
    r.batch(v,uv,n,f).draw(r.sh)


def background(dest, proj):
    for stem,name,cutoff,*_ in json.loads((dest/'background.json').read_text()):
        tex = r.load_texture(OUT/'textures'/name)
        with np.load(dest/(stem+'.npz')) as data:
            v = data['v']
            draw_mesh(proj,tex,cutoff,0,v[:,:3],v[:,3:5],v[:,5:],data['f'])


def draw_trees(proj, origin, axis, front, edition):
    ty=math.tan(math.radians(43)/2)
    tx=ty*r.W/r.H
    version = '4' if front else ('2' if edition=='p08' else '5')
    base = r.ASSETS/f'plants_std_g1v{version}'/'export'
    for name in np.unique(variants):
        with np.load(base/(name+'.npz')) as m:
            v,f,n,uv=(m[k] for k in ('verts','faces','normals_blender','uvs'))
        ids=np.flatnonzero((variants==name)&((tier==1)==front))
        lo,hi=v.min(0),v.max(0)
        delta=((lo+hi)/2)@transforms[ids]+roots[ids]-origin
        rad=np.linalg.norm(hi-lo)*.5*np.linalg.norm(transforms[ids],ord=2,axis=(1,2))
        x,y,z=(delta@axis).T
        ids=ids[(z<rad)&(abs(x)<-z*tx+rad*np.hypot(1,tx))&(abs(y)<-z*ty+rad*np.hypot(1,ty))]
        tex=textures[name.split('_')[1],front]
        for start in range(0,len(ids),128):
            group=ids[start:start+128]
            xyz=(v@transforms[group]+roots[group,None,:]).astype('f4').astype(float)-origin
            normals=n@np.linalg.inv(transforms[group]).transpose(0,2,1)
            normals/=np.linalg.norm(normals,axis=2,keepdims=True)
            faces=f[None,:,:]+(np.arange(len(group))*len(v))[:,None,None]
            draw_mesh(proj,tex,.5 if front else .3,2 if front else 1,xyz.reshape(-1,3),
                      np.tile(uv*[1,-1]+[0,1],(len(group),1)),normals.reshape(-1,3),faces.reshape(-1,3))


def draw(cam, edition):
    assert cam['fov']==43.
    dest=OUT/cam['name']
    if not (dest/'background.json').exists():
        raise ValueError('背景を先に準備してください')
    origin,aim=(np.array([a[0],-a[2],a[1]]) for a in (cam['pos'],cam['dir']))
    proj=r.camera(aim)
    axis=np.array(r.eye.matrix_world)[:3,:3]
    off=gpu.types.GPUOffScreen(r.W,r.H)
    with off.bind():
        fb=gpu.state.active_framebuffer_get()
        fb.clear(color=(.61,.66,.73,0),depth=1.)
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set('NONE')
        gpu.state.face_culling_set('NONE')
        background(dest,proj)
        for front in (False,True):
            draw_trees(proj,origin,axis,front,edition)
        a=np.asarray(fb.read_color(0,0,r.W,r.H,4,0,'UBYTE')).reshape(r.H,r.W,4)[::-1].copy()
    off.free()
    if record_lod:
        np.savez_compressed(dest/(edition+'_lod.npz'),tier=a[:,:,3])
        return np.bincount(a[:,:,3].ravel(),minlength=5).tolist()
    file=dest/(edition+'.png')
    writer=oiio.ImageOutput.create(str(file))
    assert writer.open(str(file),oiio.ImageSpec(r.W,r.H,3,oiio.UINT8))
    assert writer.write_image(np.ascontiguousarray(a[:,:,:3]))
    writer.close()
    np.savez_compressed(dest/(edition+'_tiers.npz'),tier=a[:,:,3])
    return np.bincount(a[:,:,3].ravel(),minlength=3).tolist()


if __name__=='__main__':
    edition=sys.argv[sys.argv.index('--')+1]
    record_lod='--lod' in sys.argv
    assert edition in ('p08','p18','p18_p08color')
    tier=np.load(r.ASSETS/'plants_std_g1v4/frontrow.npz')['tier']
    with np.load(r.INTEG/'work/p14_placements.npz') as p:
        roots,transforms,variants=(p[k] for k in ('root','transform','variant'))
    r.sh=shader()
    textures={}
    for s in ('sugi','hinoki','broadleaf'):
        textures[s,True]=r.load_texture(OUT/f'p16_{s}.npy')
        tex_edition = 'p18' if edition=='p18' else 'p08'
        textures[s,False]=r.load_texture(OUT/f'{tex_edition}_{s}.npy')
    cameras=json.loads((r.INTEG/'work/p17_views/cameras.json').read_text())
    stats={}
    for cam in cameras:
        stats[cam['name']]=draw(cam,edition)
        print(cam['name'],stats[cam['name']],flush=True)
    (OUT/(edition+('_lod_pixels.json' if record_lod else '_pixels.json'))).write_text(json.dumps(stats,indent=2))

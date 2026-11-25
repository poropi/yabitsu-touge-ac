"""運転席・撮影車の視錐台で、透過を含むKN5の実ジオメトリを面番号として描く。"""
import argparse
from collections import Counter, defaultdict
import ctypes
from fnmatch import fnmatchcase
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import shapely

from scripts.kitahara_k02_preview import hidden_patterns
from yabitsu import kn5_patch
from yabitsu.kitahara_k02_scene import Layout, WORK
from yabitsu.kominoge_stage import circle_hits, in_bbox, write_json
from yabitsu.s1_roadside import model_files, read_json

# macOS標準のオフスクリーンOpenGL。深度は視点に近いほど大きくする。
CGL = r"""
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#include <stdio.h>
#include <stdlib.h>
static GLuint program, fb, vao, vbo;
static GLint proj, origin_id, cutoff, image;
static int width,height;
static CGLContextObj ctx;
static GLuint shader(GLenum type,const char *src) {
    GLuint sh=glCreateShader(type); glShaderSource(sh,1,&src,NULL); glCompileShader(sh);
    GLint ok; glGetShaderiv(sh,GL_COMPILE_STATUS,&ok);
    if(!ok){char msg[1024];glGetShaderInfoLog(sh,sizeof(msg),NULL,msg);fprintf(stderr,"%s\n",msg);}
    return sh;
}
int setup(int w,int h) {
    width=w;height=h;
    CGLPixelFormatAttribute attrs[]={kCGLPFAOpenGLProfile,(CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,(CGLPixelFormatAttribute)0};
    CGLPixelFormatObj fmt;GLint n;
    if(CGLChoosePixelFormat(attrs,&fmt,&n)||!n||CGLCreateContext(fmt,NULL,&ctx))return 1;
    CGLDestroyPixelFormat(fmt); CGLSetCurrentContext(ctx);
    GLuint vs=shader(GL_VERTEX_SHADER,"#version 150\nin vec3 xyz;in vec2 uv;uniform mat4 proj;uniform int origin_id;out vec2 tex;flat out int ident;void main(){gl_Position=proj*vec4(xyz,1);tex=uv;ident=origin_id+gl_VertexID/3;}");
    GLuint fs=shader(GL_FRAGMENT_SHADER,"#version 150\nin vec2 tex;flat in int ident;uniform sampler2D image;uniform float cutoff;out uint color;void main(){if(cutoff>=0.0 && texture(image,tex).r<=cutoff)discard;color=uint(ident);}");
    program=glCreateProgram();glAttachShader(program,vs);glAttachShader(program,fs);
    glBindAttribLocation(program,0,"xyz");glBindAttribLocation(program,1,"uv");glLinkProgram(program);
    GLint ok; glGetProgramiv(program,GL_LINK_STATUS,&ok);if(!ok)return 2;glUseProgram(program);
    proj=glGetUniformLocation(program,"proj");origin_id=glGetUniformLocation(program,"origin_id");
    cutoff=glGetUniformLocation(program,"cutoff");image=glGetUniformLocation(program,"image");
    glGenVertexArrays(1,&vao);glBindVertexArray(vao);glGenBuffers(1,&vbo);glBindBuffer(GL_ARRAY_BUFFER,vbo);
    glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,20,NULL);
    glEnableVertexAttribArray(1);glVertexAttribPointer(1,2,GL_FLOAT,GL_FALSE,20,(void*)12);
    glGenFramebuffers(1,&fb);glBindFramebuffer(GL_FRAMEBUFFER,fb);GLuint color,depth;
    glGenRenderbuffers(1,&color);glBindRenderbuffer(GL_RENDERBUFFER,color);glRenderbufferStorage(GL_RENDERBUFFER,GL_R32UI,w,h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,color);
    glGenRenderbuffers(1,&depth);glBindRenderbuffer(GL_RENDERBUFFER,depth);glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT32F,w,h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);glReadBuffer(GL_COLOR_ATTACHMENT0);
    glViewport(0,0,w,h);glEnable(GL_DEPTH_TEST);glDepthFunc(GL_GREATER);glFrontFace(GL_CCW);
    glPixelStorei(GL_UNPACK_ALIGNMENT,1);glPixelStorei(GL_PACK_ALIGNMENT,1);
    return glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE || glGetError();
}
void upload(int faces,const float *verts){glBufferData(GL_ARRAY_BUFFER,(size_t)faces*3*20,verts,GL_STATIC_DRAW);}
int alpha(int w,int h,const unsigned char *data){
    GLuint id;glGenTextures(1,&id);glBindTexture(GL_TEXTURE_2D,id);
    glTexImage2D(GL_TEXTURE_2D,0,GL_R8,w,h,0,GL_RED,GL_UNSIGNED_BYTE,data);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);return id;
}
void start(const float *p){
    const GLuint color[4]={0}; const GLfloat depth=0;
    glClearBufferuiv(GL_COLOR,0,color);glClearBufferfv(GL_DEPTH,0,&depth);
    glUniformMatrix4fv(proj,1,GL_FALSE,p);
}
void draw(int start,int count,int tex,float threshold,int cull){
    if(cull)glEnable(GL_CULL_FACE);else glDisable(GL_CULL_FACE);
    glBindTexture(GL_TEXTURE_2D,tex);glUniform1f(cutoff,threshold);glUniform1i(image,0);
    glUniform1i(origin_id,1);glDrawArrays(GL_TRIANGLES,start*3,count*3);
}
int finish(unsigned int *pixels){
    glReadPixels(0,0,width,height,GL_RED_INTEGER,GL_UNSIGNED_INT,pixels);
    return glGetError();
}
void close_gpu(){ CGLSetCurrentContext(NULL); CGLDestroyContext(ctx); }
"""


def category(name, material):
    n = name.lower()
    if n.startswith(("1grass_", "1road_", "lines_")):
        return "地面"
    n=n.removeprefix("1wall_")
    if any(s in n for s in ("plants_", "growth_", "treelight", "trees_", "yard_tree", "leaves_", "tree_")):
        return "草木"
    if "bridge" in n and ("bear_" in n or "mount_" in n):
        return "橋の欄干"
    if any(s in n for s in ("rail", "fence", "mesh_south", "mesh_north","chainlink","sports_net","guardrail")):
        return "柵"
    if any(s in n for s in ("sign", "signal", "cable", "electric", "poles", "wires", "lamp", "r70_lm", "cone_", "drum_", "street_head", "approach_light", "orange_post")):
        return "標識・信号・電柱と電線"
    if any(s in n for s in ("wall_", "retaining", "kitahara_block")):
        return "壁"
    if any(s in n for s in ("mill_", "yard_", "lumber", "forklift", "timber", "firewood")) and "grade" not in n:
        return "製材所"
    if any(s in n for s in ("_bld", "bld_", "k04_kh_", "env_window", "house")):
        return "建物"
    return "地面"


def ptr(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def setup_gpu(folder, size):
    src=Path(folder)/"visibility.c"
    src.write_text(CGL)
    lib=src.with_suffix(".dylib")
    subprocess.run(["clang","-O2","-w","-dynamiclib",str(src),"-framework","OpenGL","-o",str(lib)],check=True)
    gpu=ctypes.CDLL(str(lib))
    integer,pointer=ctypes.c_int,ctypes.c_void_p
    for name,args in {"setup":[integer,integer],"upload":[integer,pointer],"alpha":[integer,integer,pointer],
                      "start":[pointer],"draw":[integer,integer,integer,ctypes.c_float,integer],
                      "finish":[pointer],"close_gpu":[]}.items():
        getattr(gpu,name).argtypes=args
    if gpu.setup(*size):
        raise RuntimeError("OpenGLの整数・深度バッファを作れません")
    return gpu


def matrix(job, origin):
    aim=np.asarray(job["aim"])
    aim=aim/np.linalg.norm(aim)
    right=np.cross(aim,[0,0,1])
    right/=np.linalg.norm(right)
    up=np.cross(right,aim)
    w,h=job["image_size"]
    sx=1./np.tan(np.deg2rad(job["camera_fov"])*.5)
    rows=np.array([right*sx,up*sx*w/h,-aim,aim])
    trans=-rows@(np.asarray(job["position"])-origin)
    trans[2]+=.1
    return np.ascontiguousarray(np.column_stack((rows,trans)).T,dtype="f4")


def inventory(track, gpu, origin):
    layout=Layout()
    region=layout.read_scope
    bbox=np.asarray(region.bounds)
    # Outside geometry also writes depth. This is over 500m past the last
    # counted face in each direction. Sky and distant mountains are behind it.
    extent=bbox+[-550,-550,550,550]
    hidden=hidden_patterns(track)
    groups=defaultdict(list)
    totals=Counter()
    for file in model_files((track/"models_s5_up.ini").read_bytes()):
        textures={}
        with kn5_patch.open_flat(track/file) as flat:
            for n,node in flat.nodes.items():
                if not node.sphere or not circle_hits(node.sphere, extent):
                    continue
                v,f=node.mesh(flat.data)
                xyz=kn5_patch.world_vertices(v)
                tri=xyz[f,:2]
                select=in_bbox(tri,extent)
                if not select.any():
                    continue
                ix=np.flatnonzero(select)
                ff=f[ix]
                inside=shapely.intersects_xy(region,*tri[ix].mean(1).T)
                cat=category(n,flat.materials[node.material])
                totals[cat]+=int(inside.sum())
                if not flat.data[node.end-1] or n.startswith(("env_city","env_signal","env_window")) or any(fnmatchcase(n,p) for p in hidden):
                    continue
                mat=node.material
                alpha=flat.alpha_tested[mat] or flat.blend[mat]
                tex,cut=0,-1.
                if alpha:
                    texname=flat.diffuse_textures[mat]
                    cut=flat.alpha_ref[mat] if flat.alpha_tested[mat] else .01
                    if texname not in textures:
                        a,b=flat.texture_ranges[texname]
                        with Image.open(BytesIO(flat.data[a:b])) as im:
                            channel=np.ascontiguousarray(im.convert("RGBA").getchannel("A"))
                        textures[texname]=gpu.alpha(channel.shape[1],channel.shape[0],ptr(channel))
                    tex=textures[texname]
                # Matching reverse-wound foliage buffers represent two AC faces.
                cull=n.endswith("_back") or n+"_back" in flat.nodes
                used=np.column_stack((xyz-origin,v[:,6:8])).astype("f4")
                groups[tex,cut,int(cull)].append((file,n,ix,inside,cat,used[ff]))
    blocks=[]
    mesh_ids={}
    mapping=[]
    pieces=[]
    count=0
    for (tex,cut,cull),items in groups.items():
        begin=count
        for file,n,ix,inside,cat,vertices in items:
            mesh_ids[file,n]=(ix,count)
            mapping.append((count,len(ix),inside,cat))
            pieces.append(vertices)
            count+=len(ix)
        blocks.append((begin,count-begin,tex,cut,cull))
    vertices=np.concatenate(pieces)
    gpu.upload(count,ptr(vertices))
    return totals,mesh_ids,mapping,blocks,count


def measure(track, jobs=None, *, all_cameras=False):
    data=read_json(WORK/"k05_trial/k04_cameras.json")
    if jobs is None:
        jobs=[j for j in data["jobs"] if j["kind"]=="driver"]
    origin=np.r_[data["top"]["center_xy_m"],300.]
    with TemporaryDirectory() as folder:
        gpu=setup_gpu(folder,(1500,1000))
        try:
            totals,mesh_ids,mapping,blocks,count=inventory(Path(track),gpu,origin)
            seen=np.zeros(count+1,bool)
            pixels=np.zeros((1000,1500),"u4")
            for job in jobs:
                gpu.start(ptr(matrix(job,origin)))
                for draw in blocks:
                    gpu.draw(*draw)
                if gpu.finish(ptr(pixels)):
                    raise RuntimeError("面番号の描画に失敗しました")
                seen[pixels]=True
            visible=Counter()
            for start,length,inside,cat in mapping:
                visible[cat]+=int((seen[start+1:start+length+1]&inside).sum())
            view_by_mesh={}
            if all_cameras:
                view_by_mesh={(file,n):ix[seen[pos+1:pos+len(ix)+1]] for (file,n),(ix,pos) in mesh_ids.items()}
            summary={cat:{"面数":int(total),"見える面":visible[cat],"見えない面":int(total)-visible[cat]}
                     for cat,total in totals.items() if total}
            return summary,view_by_mesh
        finally:
            gpu.close_gpu()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result,_=measure(args.track)
    write_json(args.output,{"運転席56視点":result,"測定条件":"1500×1000画素の画素中心、透過・深度・モデルの描画フラグとCSPの非表示を反映。裏面を備えた植生等は片面ずつ判定。"})
    print(result,flush=True)

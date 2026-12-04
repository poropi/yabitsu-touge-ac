// Orthographic albedo bake. UVs are in glTF image coordinates.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void project(int size, int count, const uint32_t *faces, const float *points,
             const float *uv, const float *light, const uint8_t *tex, int tex_size,
             float *depth, uint8_t *rgba) {
    for (int face = 0; face < count; ++face) {
        const uint32_t *ii = faces + 3 * face;
        const float *a = points + 3*ii[0], *b = points + 3*ii[1], *c = points + 3*ii[2];
        float bx=b[0]-a[0], by=b[1]-a[1], cx=c[0]-a[0], cy=c[1]-a[1];
        float area=bx*cy-by*cx;
        if (fabsf(area)<1e-6f) continue;
        int x0=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0]))));
        int x1=fminf(size-1,ceilf(fmaxf(a[0],fmaxf(b[0],c[0]))));
        int y0=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1]))));
        int y1=fminf(size-1,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
        for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
            float dx=x+.5f-a[0], dy=y+.5f-a[1];
            float u=(dx*cy-dy*cx)/area, v=(bx*dy-by*dx)/area, w=1-u-v;
            if (fminf(w,fminf(u,v)) < 0) continue;
            float z=w*a[2]+u*b[2]+v*c[2];
            int k=y*size+x;
            if (z<depth[k]) continue;
            float s=uv[2*ii[0]]*w+uv[2*ii[1]]*u+uv[2*ii[2]]*v;
            float t=uv[2*ii[0]+1]*w+uv[2*ii[1]+1]*u+uv[2*ii[2]+1]*v;
            const uint8_t *pixel=tex+4*((int)((s-floorf(s))*tex_size)%tex_size+
                                 tex_size*((int)((t-floorf(t))*tex_size)%tex_size));
            if (pixel[3]<128) continue;
            depth[k]=z;
            float shade=w*light[ii[0]]+u*light[ii[1]]+v*light[ii[2]];
            for (int ch=0; ch<3; ++ch) rgba[4*k+ch]=(uint8_t)fminf(255,pixel[ch]*shade);
            rgba[4*k+3]=255;
        }
    }
}

// Flight fixed-camera learner. Only the 12-row authenticated fixture uses this program.
#include <metal_stdlib>
using namespace metal;
constant uint N=12, W=64, H=36, P=64*36, TS=16;
struct Row { float4 center, color, diagonal, cross_terms; };
struct Ellipse { float4 meanExtent, conic; };
struct Grad { float4 rgbWeight, shape; };

kernel void project_rows(device const Row *rows [[buffer(0)]],
                         device Ellipse *projection [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    if (i>=N) return;
    Row s = rows[i];
    float z=s.center.z;
    Ellipse e={float4(0.0f),float4(0.0f)};
    if (z>.01f && s.color.w>=1.0f/255.0f) {
        float f=40.0f/z;
        float2 m=s.center.xy*f + float2(31.5f,17.5f);
        float x=-(m.x-31.5f)/z, y=-(m.y-17.5f)/z;
        float4 d=s.diagonal, c=s.cross_terms;
        float a=f*(d.x*f+c.y*x)+x*(c.y*f+d.z*x)+.3f;
        float b=f*(c.x*f+c.z*x)+y*(c.y*f+d.z*x);
        float g=f*(d.y*f+c.z*y)+y*(c.z*f+d.z*y)+.3f;
        float det=a*g-b*b;
        e.meanExtent=float4(m.x,m.y,min(128.0f,3.33f*sqrt(a)),min(128.0f,3.33f*sqrt(g)));
        e.conic=float4(g,-b,a,det);
    }
    projection[i]=e;
}

// One mask per 16x16 tile. Pixel centers on the last tile row are bounded by H.
kernel void cover_tiles(device const Ellipse *projection [[buffer(0)]],
                        device uint *tiles [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    if (t>=12) return;
    float x=float(t%4*TS), y=float(t/4*TS);
    uint mask=0;
    for(uint i=0;i<N;++i) {
        float4 e=projection[i].meanExtent;
        if (projection[i].conic.w>0 && e.x+e.z>=x && e.x-e.z<=x+15 &&
            e.y+e.w>=y && e.y-e.w<=min(y+15,35.0f)) mask|=1u<<i;
    }
    tiles[t]=mask;
}

kernel void forward_rgb(device const Row *rows [[buffer(0)]],
                        device const Ellipse *projection [[buffer(1)]],
                        device const uint *tiles [[buffer(2)]],
                        device const uint *order [[buffer(3)]],
                        device float4 *image [[buffer(4)]],
                        device float4 *rays [[buffer(5)]],
                        device float *support [[buffer(6)]],
                        uint p [[thread_position_in_grid]]) {
    if (p>=P) return;
    uint x=p%W, y=p/W;
    uint mask=tiles[(y/TS)*4+x/TS];
    float3 rgb=float3(0.0f);
    float T=1.0f;
    for(uint j=0;j<N;++j) {
        uint i=order[j], slot=i*P+p;
        rays[slot]=float4(0.0f);
        support[slot]=0;
        if (T<.002f || !(mask & (1u<<i))) continue;
        float4 e=projection[i].meanExtent, c=projection[i].conic;
        float u=float(x)-e.x, v=float(y)-e.y;
        if(abs(u)>e.z || abs(v)>e.w) continue;
        float qx=(c.x*u+c.y*v)/c.w, qy=(c.y*u+c.z*v)/c.w;
        float q=u*qx+v*qy;
        if (q>3.33f*3.33f) continue;
        float4 color=rows[i].color;
        float alpha=color.w*exp(-.5f*q);
        if (alpha<1.0f/255.0f) continue;
        float weight=alpha*T;
        rgb+=color.xyz*weight;
        T*=1.0f-alpha;
        rays[slot]=float4(alpha,weight,q-.3f*(qx*qx+qy*qy),0);
        support[slot]=1;
    }
    image[p]=float4(rgb.x,rgb.y,rgb.z,T);
}

// Each (row,pixel) has a unique writer. Preserve prefix subtraction from learn.cpp.
kernel void pullback(device const Row *rows [[buffer(0)]],
                     device const uint *order [[buffer(1)]],
                     device const float4 *image [[buffer(2)]],
                     device const float4 *rays [[buffer(3)]],
                     device const float *target [[buffer(4)]],
                     device Grad *partial [[buffer(5)]],
                     uint p [[thread_position_in_grid]]) {
    if (p>=P) return;
    float3 rest=image[p].xyz;
    float3 error=rest-float3(target[3*p],target[3*p+1],target[3*p+2]);
    for(uint j=0;j<N;++j) {
        uint i=order[j], slot=i*P+p;
        float4 r=rays[slot];
        Grad g={float4(0.0f),float4(0.0f)};
        if (r.x>0) {
            float3 layer=rows[i].color.xyz*r.y;
            rest-=layer;
            float3 influence=layer-(r.x/(1-r.x))*rest;
            float da=dot(influence,error);
            float3 dc=error*r.y;
            g.rgbWeight=float4(dc.x,dc.y,dc.z,r.y);
            g.shape=float4(da,da*r.z,dot(influence,influence),0);
        }
        partial[slot]=g;
    }
}

kernel void accumulate_rows(device const Grad *partial [[buffer(0)]],
                            device Grad *sum [[buffer(1)]],
                            constant uint &step [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i>=N) return;
    Grad g={float4(0.0f),float4(0.0f)};
    if (step%5!=1) g=sum[i];
    for(uint p=0;p<P;++p) {
        Grad add=partial[i*P+p];
        g.rgbWeight+=add.rgbWeight;
        g.shape+=add.shape;
    }
    sum[i]=g;
}

kernel void optimize_rows(device Row *rows [[buffer(0)]],
                          device const Grad *sum [[buffer(1)]],
                          constant uint &step [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i>=N || step%5 || sum[i].rgbWeight.w<.002f) return;
    float4 g=sum[i].rgbWeight, h=sum[i].shape;
    float rate=1.0f-.65f*float(step-1)/10.0f;
    float damp=.012f+.07f*g.w+h.z;
    float logAlpha=clamp(-h.x/damp,-1.35f,.5f);
    float logSize=clamp(-.15f*h.y/damp,-.33f,.19f);
    float variance=exp(2*logSize*rate);
    Row s=rows[i];
    for(uint channel=0;channel<3;channel++) {
        s.color[channel]=clamp(s.color[channel]-.55f*rate*g[channel]/(g.w+.03f),0.0f,1.0f);
        s.diagonal[channel]*=variance;
        s.cross_terms[channel]*=variance;
    }
    s.color.w=clamp(s.color.w*exp(rate*logAlpha),.006f,.975f);
    rows[i]=s;
}

"""Opt-in first-order MLX/Metal training compositor for validated tile lists."""
from functools import lru_cache

import mlx.core as mx


INPUTS = ["means", "conics", "opacity", "colors", "ids", "offsets", "bg", "spec"]
HEADER = """
inline float alpha_for(int id, float2 pixel, device const float* means,
                       device const float* conics, device const float* opacity) {
    float2 d = pixel - float2(means[2*id], means[2*id+1]);
    device const float* q = conics + 4*id;
    float p = -0.5f*(q[0]*d.x*d.x + (q[1]+q[2])*d.x*d.y + q[3]*d.y*d.y);
    return p > 0.0f ? 0.0f : 1.0f-exp(-exp(p)*opacity[id]);
}
"""
PIXEL = """
    uint p = thread_position_in_grid.x;
    uint width = spec[0], height = spec[1], tile = spec[2];
    if (p >= width*height) return;
    uint x = p%width, y = p/width;
    uint t = (y/tile)*((width+tile-1)/tile)+x/tile;
    int start = offsets[t], stop = offsets[t+1];
    float2 pixel = float2(x,y);
    float T = 1.0f;
"""
FORWARD = PIXEL + """
    float3 accumulated = float3(0.0f);
    for (int j=start; j<stop; ++j) {
        int id = ids[j];
        float a = alpha_for(id,pixel,means,conics,opacity);
        if (a < 1.0f/255.0f) continue;
        float next = T*(1.0f-a);
        if (next < 0.0001f) break;
        float3 c = float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
        accumulated += (T*a)*c;
        T = next;
    }
    accumulated += T*float3(bg[0],bg[1],bg[2]);
    image[3*p] = accumulated.x;
    image[3*p+1] = accumulated.y;
    image[3*p+2] = accumulated.z;
"""
BACKWARD = PIXEL + """
    int end = stop;
    for (int j=start; j<stop; ++j) {
        float a = alpha_for(ids[j],pixel,means,conics,opacity);
        if (a < 1.0f/255.0f) continue;
        float next = T*(1.0f-a);
        if (next < 0.0001f) { end=j; break; }
        T = next;
    }
    float3 upstream = float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);
    float3 suffix = float3(bg[0],bg[1],bg[2]);
    for (uint k=0; k<3; ++k)
        atomic_fetch_add_explicit(gbg+k,T*upstream[k],memory_order_relaxed);
    for (int j=end-1; j>=start; --j) {
        int id = ids[j];
        float a = alpha_for(id,pixel,means,conics,opacity);
        if (a < 1.0f/255.0f) continue;
        float survive = 1.0f-a;
        T /= survive;
        float3 c = float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
        float d_alpha = T*dot(upstream,c-suffix);
        float2 d = pixel - float2(means[2*id],means[2*id+1]);
        device const float* q = conics+4*id;
        float cross = 0.5f*(q[1]+q[2]);
        float power = -0.5f*(q[0]*d.x*d.x + (q[1]+q[2])*d.x*d.y + q[3]*d.y*d.y);
        float d_opacity = d_alpha*survive*exp(power);
        float d_power = d_opacity*opacity[id];
        float2 d_mean = d_power*float2(q[0]*d.x+cross*d.y,cross*d.x+q[3]*d.y);
        float4 d_conic = -0.5f*d_power*float4(d.x*d.x,d.x*d.y,d.x*d.y,d.y*d.y);
        for (uint k=0; k<2; ++k)
            atomic_fetch_add_explicit(gmeans+2*id+k,d_mean[k],memory_order_relaxed);
        for (uint k=0; k<4; ++k)
            atomic_fetch_add_explicit(gconics+4*id+k,d_conic[k],memory_order_relaxed);
        atomic_fetch_add_explicit(gopacity+id,d_opacity,memory_order_relaxed);
        for (uint k=0; k<3; ++k)
            atomic_fetch_add_explicit(gcolors+3*id+k,T*a*upstream[k],memory_order_relaxed);
        suffix = a*c+survive*suffix;
    }
"""


@lru_cache(maxsize=1)
def kernels():
    make = mx.fast.metal_kernel
    return (
        make("splat_training_forward", INPUTS, ["image"], FORWARD, header=HEADER),
        make("splat_training_backward", INPUTS+["cotangent"],
             ["gmeans","gconics","gopacity","gcolors","gbg"], BACKWARD,
             header=HEADER, atomic_outputs=True),
    )


def composite(means, conics, opacity, colors, ids, offsets, bg, height, width, tile):
    """Composite a private, valid stable tile list; gradient is local to that list."""
    n = means.shape[0]
    if not (0 < height <= 1024 and 0 < width <= 1024 and 0 < tile <= 32):
        raise ValueError("Unsupported experimental render dimensions")
    if (means.shape != (n,2) or conics.shape != (n,2,2) or opacity.shape != (n,1)
            or colors.shape != (n,3) or bg.shape != (3,) or ids.ndim != 1
            or offsets.shape != (((width+tile-1)//tile)*((height+tile-1)//tile)+1,)):
        raise ValueError("Unexpected projected argument shape")
    if (any(a.dtype != mx.float32 for a in (means,conics,opacity,colors,bg))
            or ids.dtype != mx.int32 or offsets.dtype != mx.int32):
        raise TypeError("Projected compositor requires float32 values and int32 tile lists")
    if ids.size == 0:
        return mx.broadcast_to(bg,(height,width,3)) + (
            mx.sum(means)+mx.sum(conics)+mx.sum(opacity)+mx.sum(colors))*0
    forward,backward = kernels()
    spec = mx.array([width,height,tile],dtype=mx.uint32)
    grid = (height*width,1,1)
    group = (min(height*width,128),1,1)

    @mx.custom_function
    def raster(m,q,o,c,b):
        return forward(inputs=[m,q,o,c,ids,offsets,b,spec],output_shapes=[(height,width,3)],
                       output_dtypes=[mx.float32],grid=grid,threadgroup=group)[0]

    @raster.vjp
    def raster_vjp(primals,cotangent,_output):
        m,q,o,c,b = primals
        return tuple(backward(inputs=[m,q,o,c,ids,offsets,b,spec,cotangent],
                              output_shapes=[x.shape for x in primals],
                              output_dtypes=[mx.float32]*5,grid=grid,threadgroup=group,init_value=0))

    return raster(means,conics,opacity,colors,bg)

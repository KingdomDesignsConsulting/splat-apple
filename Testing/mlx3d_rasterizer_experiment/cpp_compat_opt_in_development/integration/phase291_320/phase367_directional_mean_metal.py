"""Isolated native factors and directional mean derivative for one retained tile."""

from phase363_reduced_mean_metal import HEADER as REDUCED_HEADER
from phase363_reduced_mean_metal import SOURCE as REDUCED_SOURCE

FACTOR_SIZE = 36


def factor_source():
    """Retain the qualified selection and factor arithmetic before the reduced contraction."""
    guard, _, tail = REDUCED_SOURCE.partition("result[3] = eligible ? 1.0f : 0.0f;")
    frame, boundary, _ = tail[tail.index("float2 focal"):].partition("float2 u0 = basis * inv0;")
    if not boundary or guard.count("auto result = output + 4 * index;") != 1:
        raise ValueError("Archived Phase 363 factor boundaries differ")
    guard = guard.replace("auto result = output + 4 * index;", "auto result = output + 36 * index;")
    return guard + """
for (uint i=0; i<36; ++i) result[i]=0.0f;
result[0] = eligible ? 1.0f : 0.0f;
if (!eligible) return;
""" + frame + """
result[1]=basis.x; result[2]=basis.y;
result[3]=inv0; result[4]=ratio; result[5]=inv1;
for (uint j=0; j<3; ++j) {
    result[6+j]=mx[j]; result[9+j]=my[j];
}
for (uint k=0; k<3; ++k) {
    float2 a=whiten(basis,axes[k],inv0,ratio,inv1);
    result[12+2*k]=a.x; result[13+2*k]=a.y;
}
for (uint j=0; j<3; ++j) {
    float3 dx=df.x * (rz[j]*vx + vx[j]*rz);
    float3 dy=df.y * (rz[j]*vy + vy[j]*rz);
    for (uint k=0; k<3; ++k) {
        float2 d=whiten(basis,float2(dot(dx,world[k]),dot(dy,world[k])),inv0,ratio,inv1);
        result[18+6*j+2*k]=d.x; result[19+6*j+2*k]=d.y;
    }
}
"""


def factors(mx):
    return mx.fast.metal_kernel("phase367_directional_factors", ["inputs", "camera", "count"], ["output"],
                                factor_source(), header=REDUCED_HEADER)


TILE_SOURCE = """
uint lane=thread_index_in_threadgroup;
uint width=spec[0], height=spec[1], tile_id=spec[2], conditioned=spec[3], location=spec[4];
uint columns=(width+15)/16;
uint x=16*(tile_id%columns)+lane%16;
uint y=16*(tile_id/columns)+lane/16;
int start=offsets[tile_id], stop=offsets[tile_id+1];
float2 pixel=float2(x,y);
float values[4]={};
float alpha_at_row=0.0f, power_at_row=0.0f, d_power=0.0f;
if (frame[0] == 1.0f && x<width && y<height && start<=int(location)
        && int(location)<stop && ids[location]==int(conditioned)) {
    float T=1.0f;
    int end=stop;
    for (int j=start; j<stop; ++j) {
        float a=alpha_for(ids[j],pixel,means,conics,opacity);
        if (a<1.0f/255.0f) continue;
        float next=T*(1.0f-a);
        if (next<0.0001f) { end=j; break; }
        T=next;
    }
    if (int(location)<end) {
        float3 suffix=float3(0.0f);
        for (int j=end-1; j>int(location); --j) {
            int id=ids[j];
            float a=alpha_for(id,pixel,means,conics,opacity);
            if (a<1.0f/255.0f) continue;
            float survive=1.0f-a;
            T/=survive;
            float3 color=float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
            suffix=a*color+survive*suffix;
        }
        alpha_at_row=alpha_for(conditioned,pixel,means,conics,opacity);
        if (alpha_at_row>=1.0f/255.0f) {
            float survive=1.0f-alpha_at_row;
            T/=survive;
            uint p=y*width+x;
            float3 upstream=float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);
            float3 color=float3(colors[3*conditioned],colors[3*conditioned+1],colors[3*conditioned+2]);
            float d_alpha=T*dot(upstream,color-suffix);
            float2 d=pixel-float2(means[2*conditioned],means[2*conditioned+1]);
            auto q=conics+4*conditioned;
            float cross=0.5f*(q[1]+q[2]);
            power_at_row=-0.5f*(q[0]*d.x*d.x+(q[1]+q[2])*d.x*d.y+q[3]*d.y*d.y);
            d_power=(d_alpha*survive*exp(power_at_row))*opacity[conditioned];
            float2 dmu=d_power*float2(q[0]*d.x+cross*d.y,cross*d.x+q[3]*d.y);
            float2 z=whiten(float2(frame[1],frame[2]),d,frame[3],frame[4],frame[5]);
            float along[3];
            for (uint k=0; k<3; ++k) along[k]=dot(z,float2(frame[12+2*k],frame[13+2*k]));
            for (uint j=0; j<3; ++j) {
                float directional=0.0f;
                for (uint k=0; k<3; ++k) {
                    uint p=18+6*j+2*k;
                    directional+=along[k]*dot(z,float2(frame[p],frame[p+1]));
                }
                values[j]=frame[6+j]*dmu.x+frame[9+j]*dmu.y+d_power*directional;
            }
            values[3]=1.0f;
        }
    }
}
uint simd_id=simdgroup_index_in_threadgroup;
uint simd_lane=thread_index_in_simdgroup;
threadgroup float subtotals[8][4];
for (uint j=0; j<4; ++j) {
    observed[7*lane+j]=values[j];
    float value=simd_sum(values[j]);
    if (simd_lane==0) subtotals[simd_id][j]=value;
}
observed[7*lane+4]=alpha_at_row;
observed[7*lane+5]=power_at_row;
observed[7*lane+6]=d_power;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane==0) {
    for (uint j=0; j<4; ++j) {
        float value=0.0f;
        for (uint group=0; group<8; ++group) value+=subtotals[group][j];
        output[j]=value;
    }
}
"""


def tile(mx, alpha_header):
    return mx.fast.metal_kernel(
        "phase367_directional_mean_tile",
        ["means", "conics", "opacity", "colors", "ids", "offsets", "cotangent", "frame", "spec"],
        ["output", "observed"], TILE_SOURCE, header=alpha_header+REDUCED_HEADER,
    )

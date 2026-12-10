"""Opt-in world-mean pullback for the near-plane conditioned subset."""

from functools import lru_cache

import numpy as np


_ELIGIBILITY_SOURCE = """
uint row=thread_position_in_grid.x;
if (row>=count[0]) return;
auto cov=covariance+4*row;
float z=depths[row];
float trace=cov[0]+cov[3];
bool eligible=z>0.01f && z<=0.02f && !clamped[row] && isfinite(trace) && trace>0.0f;
if (eligible) {
    float4 scaled=float4(cov[0],cov[1],cov[2],cov[3])/trace;
    float rho=scaled.x*scaled.w-scaled.y*scaled.z;
    eligible=rho>0.0f && rho<=0.000030517578125f;
}
selected[row]=eligible;
"""

_FRAME_SIZE = 35

_FACTOR_HEADER = """
inline float wedge(float2 a, float2 b) {
    float rounded = a.y*b.x;
    return fma(a.x,b.y,-rounded)+fma(-a.y,b.x,rounded);
}

inline float2 local_coordinates(float2 e, float2 v) {
    return float2(wedge(e,float2(-v.y,v.x)),wedge(e,v));
}

inline float2 whiten(float2 e, float2 v, float inv0, float ratio, float inv1) {
    float2 p=local_coordinates(e,v);
    return float2(p.x*inv0,fma(-ratio,p.x,p.y)*inv1);
}

inline float3 apply_rotation(float4 q, float3 axis) {
    return axis+2.0f*(q.x*cross(q.yzw,axis)+cross(q.yzw,cross(q.yzw,axis)));
}
"""

_FACTOR_SOURCE = """
uint index=thread_position_in_grid.x;
if (index>=count[0] || !selected[index]) return;
auto row=inputs+10*index;
auto result=frames+35*index;
float z=row[2];
float2 focal=float2(camera[16],camera[17]);
float2 center=float2((row[0]-camera[18])/focal.x,(row[1]-camera[19])/focal.y);
float3 rz=float3(camera[8],camera[9],camera[10]);
float3 vx=float3(camera[0],camera[1],camera[2])-center.x*rz;
float3 vy=float3(camera[4],camera[5],camera[6])-center.y*rz;
float3 mx=focal.x*vx/z;
float3 my=focal.y*vy/z;
float2 df=-focal/(z*z);
float4 q=float4(row[6],row[7],row[8],row[9]);
q/=sqrt(dot(q,q)+1e-12f);
float3 scales=exp(float3(row[3],row[4],row[5]));
float3 world[3];
float2 axes[3];
uint longest=0;
for (uint k=0; k<3; ++k) {
    float3 unit=float3(0.0f);
    unit[k]=1.0f;
    world[k]=apply_rotation(q,unit)*scales[k];
    axes[k]=float2(dot(mx,world[k]),dot(my,world[k]));
    if (dot(axes[k],axes[k])>dot(axes[longest],axes[longest])) longest=k;
}
float magnitude=length(axes[longest]);
float2 basis=magnitude>0.0f ? axes[longest]/magnitude : float2(1.0f,0.0f);
float c00=0.3f,c10=0.0f,determinant=0.09f;
for (uint k=0; k<3; ++k) {
    float2 p=local_coordinates(basis,axes[k]);
    c00+=p.x*p.x;
    c10+=p.x*p.y;
    determinant+=0.3f*dot(axes[k],axes[k]);
    for (uint j=0; j<k; ++j) {
        float area=wedge(axes[k],axes[j]);
        determinant+=area*area;
    }
}
float inv0=1.0f/sqrt(c00),ratio=c10/c00,inv1=1.0f/sqrt(determinant/c00);
result[0]=basis.x; result[1]=basis.y; result[2]=inv0; result[3]=ratio; result[4]=inv1;
for (uint j=0; j<3; ++j) {
    result[5+j]=mx[j]; result[8+j]=my[j];
}
for (uint k=0; k<3; ++k) {
    float2 a=whiten(basis,axes[k],inv0,ratio,inv1);
    result[11+2*k]=a.x; result[12+2*k]=a.y;
}
for (uint j=0; j<3; ++j) {
    float3 dx=df.x*(rz[j]*vx+vx[j]*rz);
    float3 dy=df.y*(rz[j]*vy+vy[j]*rz);
    for (uint k=0; k<3; ++k) {
        float2 d=whiten(basis,float2(dot(dx,world[k]),dot(dy,world[k])),inv0,ratio,inv1);
        result[17+6*j+2*k]=d.x; result[18+6*j+2*k]=d.y;
    }
}
"""

# The worklist assigns one threadgroup to each selected row/tile interaction.
# Keep the projected renderer's exact alpha and prefix/suffix arithmetic.
_TILE_SOURCE = """
uint request=threadgroup_position_in_grid.x;
uint lane=thread_index_in_threadgroup;
uint tile_id=worklist[2*request], location=worklist[2*request+1];
uint conditioned=ids[location];
auto frame=frames+35*conditioned;
uint width=size[0], height=size[1], columns=(width+15)/16;
uint x=16*(tile_id%columns)+lane%16;
uint y=16*(tile_id/columns)+lane/16;
int start=offsets[tile_id], stop=offsets[tile_id+1];
float2 pixel=float2(x,y);
float3 values=float3(0.0f);
if (x<width && y<height) {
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
        float a=alpha_for(conditioned,pixel,means,conics,opacity);
        if (a>=1.0f/255.0f) {
            float survive=1.0f-a;
            T/=survive;
            uint p=y*width+x;
            float3 upstream=float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);
            float3 color=float3(colors[3*conditioned],colors[3*conditioned+1],colors[3*conditioned+2]);
            float d_alpha=T*dot(upstream,color-suffix);
            float2 d=pixel-float2(means[2*conditioned],means[2*conditioned+1]);
            auto q=conics+4*conditioned;
            float cross=0.5f*(q[1]+q[2]);
            float power=-0.5f*(q[0]*d.x*d.x+(q[1]+q[2])*d.x*d.y+q[3]*d.y*d.y);
            float d_power=(d_alpha*survive*exp(power))*opacity[conditioned];
            float2 dmu=d_power*float2(q[0]*d.x+cross*d.y,cross*d.x+q[3]*d.y);
            float2 z=whiten(float2(frame[0],frame[1]),d,frame[2],frame[3],frame[4]);
            float along[3];
            for (uint k=0; k<3; ++k) along[k]=dot(z,float2(frame[11+2*k],frame[12+2*k]));
            for (uint j=0; j<3; ++j) {
                float directional=0.0f;
                for (uint k=0; k<3; ++k) {
                    uint p=17+6*j+2*k;
                    directional+=along[k]*dot(z,float2(frame[p],frame[p+1]));
                }
                values[j]=frame[5+j]*dmu.x+frame[8+j]*dmu.y+d_power*directional;
            }
        }
    }
}
uint simd_id=simdgroup_index_in_threadgroup;
uint simd_lane=thread_index_in_simdgroup;
threadgroup float subtotals[8][3];
for (uint j=0; j<3; ++j) {
    float value=simd_sum(values[j]);
    if (simd_lane==0) subtotals[simd_id][j]=value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane==0) {
    for (uint j=0; j<3; ++j) {
        float value=0.0f;
        for (uint group=0; group<8; ++group) value+=subtotals[group][j];
        partials[3*request+j]=value;
    }
}
"""

_REDUCE_SOURCE = """
uint column=thread_position_in_grid.x;
if (column>=3*count[0]) return;
uint row=column/3, field=column%3;
float result=0.0f;
for (uint i=row_offsets[row]; i<row_offsets[row+1]; ++i)
    result+=partials[3*ordered[i]+field];
gradient[column]=result;
"""


@lru_cache(maxsize=1)
def _eligibility_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        "splat_directional_mean_eligibility", ["covariance", "depths", "clamped", "count"], ["selected"],
        _ELIGIBILITY_SOURCE,
    )


@lru_cache(maxsize=1)
def _pullback_kernels():
    import mlx.core as mx

    from mlx_gs.renderer.projected_metal import HEADER as alpha_header

    return (
        mx.fast.metal_kernel(
            "splat_directional_mean_factors", ["inputs", "camera", "selected", "count"], ["frames"], _FACTOR_SOURCE,
            header=_FACTOR_HEADER,
        ),
        mx.fast.metal_kernel(
            "splat_directional_mean_tiles",
            ["means", "conics", "opacity", "colors", "ids", "offsets", "cotangent", "frames", "worklist", "size"],
            ["partials"], _TILE_SOURCE, header=alpha_header+_FACTOR_HEADER,
        ),
        mx.fast.metal_kernel(
            "splat_directional_mean_reduce", ["partials", "ordered", "row_offsets", "count"], ["gradient"],
            _REDUCE_SOURCE,
        ),
    )


def eligibility(covariance, depths, clamped):
    """Return the native near-plane condition gate without reading back tile lists."""
    import mlx.core as mx

    n = depths.size
    if (covariance.shape != (n, 2, 2) or depths.shape != (n,) or clamped.shape != (n,)
            or covariance.dtype != mx.float32 or depths.dtype != mx.float32 or clamped.dtype != mx.bool_):
        raise ValueError("Unexpected directional mean eligibility inputs")
    if not n:
        return mx.zeros((0,), dtype=mx.bool_)
    selected, = _eligibility_kernel()(
        inputs=[covariance, depths, clamped.astype(mx.uint32), mx.array([n], dtype=mx.uint32)],
        output_shapes=[(n,)], output_dtypes=[mx.uint32], grid=(n, 1, 1), threadgroup=(min(n, 64), 1, 1),
    )
    return selected == 1


def _selected_worklist(ids, offsets, selected, max_visits):
    """Return increasing eligible positions and stable row groups, with a checked visit budget."""
    n = selected.size
    if (ids.ndim != 1 or offsets.ndim != 1 or selected.shape != (n,) or selected.dtype != np.bool_
            or ids.dtype.kind not in "iu" or offsets.dtype.kind not in "iu"
            or not offsets.size or offsets[0] != 0 or offsets[-1] != ids.size
            or ids.size > max_visits or np.any(offsets[1:] < offsets[:-1])
            or np.any(ids < 0) or np.any(ids >= n)):
        raise ValueError("Invalid directional mean interaction list")
    positions = np.flatnonzero(selected[ids])
    tiles = np.searchsorted(offsets[1:], positions, side="right")
    per_tile = np.diff(offsets.astype(np.int64, copy=False))
    visits = int(per_tile[tiles].sum(dtype=np.int64))
    if visits > max_visits:
        raise MemoryError(
            f"Directional mean replay needs {visits:,} tile visits, above the {max_visits:,} budget"
        )
    rows = ids[positions].astype(np.int64, copy=False)
    order = np.argsort(rows, kind="stable")
    row_offsets = np.empty(n+1, dtype=np.uint32)
    row_offsets[0] = 0
    row_offsets[1:] = np.cumsum(np.bincount(rows, minlength=n), dtype=np.uint32)
    work = np.column_stack((tiles, positions)).astype(np.uint32, copy=False)
    return work, order.astype(np.uint32, copy=False), row_offsets, visits


def pullback(projected, cotangent, camera, ids, offsets, covariance, depths, clamped, *, selected=None):
    """Evaluate bounded direct world gradients for the selected mean rows."""
    import mlx.core as mx

    from mlx_gs.training.bounded_tiles import MAX_INTERACTIONS

    selected = eligibility(covariance, depths, clamped) if selected is None else selected
    if selected.shape != depths.shape or selected.dtype != mx.bool_:
        raise ValueError("Unexpected directional mean selection")
    activated = np.asarray(selected)
    n = len(activated)
    if not activated.any():
        return selected, mx.zeros((n, 3), dtype=mx.float32)
    width, height = camera.W, camera.H
    expected_slots = ((width+15)//16)*((height+15)//16)+1
    if not (0 < width <= 1024 and 0 < height <= 1024 and offsets.shape == (expected_slots,)):
        raise ValueError("Directional mean raster exceeds prepared bounds")
    work, order, row_offsets, _ = _selected_worklist(
        np.asarray(ids), np.asarray(offsets), activated, MAX_INTERACTIONS,
    )
    interactions = len(work)
    if not interactions:
        return selected, mx.zeros((n, 3), dtype=mx.float32)

    means, conics, opacity, colors, scales, quaternions = projected
    factor, tile, reduce = _pullback_kernels()
    inputs = mx.concatenate((means, depths[:, None], scales, quaternions), axis=1)
    intrinsics = mx.array([camera.fx, camera.fy, camera.cx, camera.cy], dtype=mx.float32)
    camera_values = mx.concatenate((camera.W2C.reshape(-1), intrinsics))
    count = mx.array([n], dtype=mx.uint32)
    frames, = factor(
        inputs=[inputs, camera_values, selected.astype(mx.uint32), count], output_shapes=[(n, _FRAME_SIZE)],
        output_dtypes=[mx.float32], grid=(n, 1, 1), threadgroup=(min(n, 64), 1, 1), init_value=0,
    )
    if not bool(mx.all(mx.isfinite(frames)).item()):
        raise FloatingPointError("Selected directional mean factors are nonfinite")
    size = mx.array([width, height], dtype=mx.uint32)
    partials, = tile(
        inputs=[means, conics, opacity, colors, ids, offsets, cotangent, frames, mx.array(work), size],
        output_shapes=[(interactions, 3)], output_dtypes=[mx.float32],
        grid=(interactions*256, 1, 1), threadgroup=(256, 1, 1),
    )
    gradient, = reduce(
        inputs=[partials, mx.array(order), mx.array(row_offsets), count],
        output_shapes=[(n, 3)], output_dtypes=[mx.float32],
        grid=(n*3, 1, 1), threadgroup=(min(n*3, 128), 1, 1),
    )
    if not bool((mx.all(mx.isfinite(partials)) & mx.all(mx.isfinite(gradient))).item()):
        raise FloatingPointError("Directional mean replay produced nonfinite gradients")
    return selected, gradient

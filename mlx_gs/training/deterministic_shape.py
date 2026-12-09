"""Opt-in SH0 training VJP with bounded deterministic tile reductions.

The forward projection and compositor are the selected training implementation.
Only the backward path is experimental. As in the selected VJP, tile membership,
alpha clipping and transmittance termination are treated as fixed decisions.
"""
from functools import lru_cache

import mlx.core as mx

from mlx_gs.renderer.projected_metal import HEADER, kernels as forward_kernels
from mlx_gs.renderer.rasterizer import TILE_SIZE
from mlx_gs.training.adaptive_session import AdaptiveSession
from mlx_gs.training.bounded_tiles import MAX_INTERACTIONS, MAX_POINTS, tile_plan
from mlx_gs.training.differentiable import FIELDS, inverse, project
from mlx_gs.training.practical_session import PracticalSession
from mlx_gs.training.separable_loss import loss_for

_PARTIAL_FIELDS = 17
_FACTOR_FIELDS = 36
_TILE_PIXELS = 256

# The projected-axis basis is aligned to the longest axis, avoiding a nearly
# singular determinant subtraction. A Cauchy–Binet determinant gives the small
# Cholesky pivot as a sum of nonnegative terms.
_FACTOR_HEADER = """
inline float wedge(float2 a, float2 b) {
    float product = a.y * b.x;
    return fma(a.x, b.y, -product) + fma(-a.y, b.x, product);
}

inline float2 rotated_coordinates(float2 e, float2 v) {
    return float2(wedge(e, float2(-v.y, v.x)), wedge(e, v));
}

inline float2 whiten(float2 v, float inv0, float ratio, float inv1) {
    return float2(v.x*inv0, fma(-ratio, v.x, v.y)*inv1);
}

inline float3 rotate_column(float4 q, float3 axis) {
    return axis + 2.0f*(q.x*cross(q.yzw,axis)+cross(q.yzw,cross(q.yzw,axis)));
}

inline float3 rotation_tangent(float4 q, float4 dq, float3 axis) {
    float3 a = cross(q.yzw,axis);
    float3 da = cross(dq.yzw,axis);
    return 2.0f*(dq.x*a+q.x*da+cross(dq.yzw,a)+cross(q.yzw,da));
}

inline float2 screen_axis(float3 m0, float3 m1, float3 direction) {
    return float2(dot(m0,direction),dot(m1,direction));
}
"""

_FACTOR_SOURCE = """
    uint id=thread_position_in_grid.x;
    if (id>=spec[0]) return;
    auto out=factors+36*id;
    if (centers[4*id+2]<=0.01f) {
        for (uint k=0;k<36;++k) out[k]=0.0f;
        return;
    }

    float z=centers[4*id+2];
    float iz=1.0f/z, iz2=iz*iz;
    float tx=-(focal[0]*centers[4*id])*iz2;
    float ty=-(focal[1]*centers[4*id+1])*iz2;
    float3 camera_z=float3(pose[8],pose[9],pose[10]);
    float3 m0=(focal[0]*iz)*float3(pose[0],pose[1],pose[2])+tx*camera_z;
    float3 m1=(focal[1]*iz)*float3(pose[4],pose[5],pose[6])+ty*camera_z;

    float4 q=float4(quaternions[4*id],quaternions[4*id+1],
                    quaternions[4*id+2],quaternions[4*id+3]);
    float inverse_length=1.0f/sqrt(dot(q,q)+1e-12f);
    q*=inverse_length;
    float3 lengths=exp(float3(scales[3*id],scales[3*id+1],scales[3*id+2]));
    float2 axes[3];
    uint longest=0;
    for (uint k=0;k<3;++k) {
        float3 unit=float3(0.0f);
        unit[k]=1.0f;
        axes[k]=screen_axis(m0,m1,rotate_column(q,unit))*lengths[k];
        if (dot(axes[k],axes[k])>dot(axes[longest],axes[longest])) longest=k;
    }
    float2 e=float2(1.0f,0.0f);
    float magnitude=length(axes[longest]);
    if (magnitude>0.0f) e=axes[longest]/magnitude;

    float c00=0.3f, c10=0.0f, determinant=0.09f;
    float2 local_axes[3];
    for (uint k=0;k<3;++k) {
        float2 c=rotated_coordinates(e,axes[k]);
        local_axes[k]=c;
        c00+=c.x*c.x;
        c10+=c.x*c.y;
        determinant+=0.3f*dot(c,c);
        for (uint previous=0;previous<k;++previous) {
            float area=wedge(axes[k],axes[previous]);
            determinant+=area*area;
        }
    }
    float inv0=1.0f/sqrt(c00), ratio=c10/c00, inv1=1.0f/sqrt(determinant/c00);
    out[0]=e.x; out[1]=e.y; out[2]=inv0; out[3]=ratio; out[4]=inv1;

    for (uint k=0;k<3;++k) {
        float2 axis=whiten(local_axes[k],inv0,ratio,inv1);
        out[5+2*k]=axis.x;
        out[6+2*k]=axis.y;
        float3 unit=float3(0.0f);
        unit[k]=1.0f;
        for (uint component=0;component<4;++component) {
            float4 tangent=-q*q[component];
            tangent[component]+=1.0f;
            tangent*=inverse_length;
            float2 derivative=screen_axis(m0,m1,rotation_tangent(q,tangent,unit))*lengths[k];
            derivative=whiten(rotated_coordinates(e,derivative),inv0,ratio,inv1);
            out[11+6*component+2*k]=derivative.x;
            out[12+6*component+2*k]=derivative.y;
        }
    }
    out[35]=0.0f;
"""

_TILE_SOURCE = """
    uint tile_id=threadgroup_position_in_grid.x;
    uint lane=thread_index_in_threadgroup;
    uint simd_id=simdgroup_index_in_threadgroup;
    uint simd_lane=thread_index_in_simdgroup;
    threadgroup float subtotals[8][17];
    uint w=spec[0], h=spec[1], columns=(w+15)/16;
    uint x=16*(tile_id%columns)+lane%16;
    uint y=16*(tile_id/columns)+lane/16;
    bool in_image=x<w && y<h;
    float2 pixel=float2(x,y);
    int start=offsets[tile_id], stop=offsets[tile_id+1], end=stop;
    float transmittance=1.0f;
    float3 upstream=float3(0.0f);
    float3 suffix=float3(0.0f);
    if (in_image) {
        uint p=y*w+x;
        upstream=float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);
        for (int j=start;j<stop;++j) {
            float alpha=alpha_for(ids[j],pixel,means,conics,opacity);
            if (alpha<1.0f/255.0f) continue;
            float next=transmittance*(1.0f-alpha);
            if (next<0.0001f) { end=j; break; }
            transmittance=next;
        }
    }

    // All lanes traverse the same list, including inactive lanes on edge tiles.
    // Each interaction has one writer per output after ordered subgroup reduction.
    for (int j=stop-1;j>=start;--j) {
        float values[17]={};
        if (in_image && j<end) {
            int id=ids[j];
            float alpha=alpha_for(id,pixel,means,conics,opacity);
            if (alpha>=1.0f/255.0f) {
                float survive=1.0f-alpha;
                transmittance/=survive;
                float3 color=float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
                float d_alpha=transmittance*dot(upstream,color-suffix);
                float2 d=pixel-float2(means[2*id],means[2*id+1]);
                auto q=conics+4*id;
                float cross=0.5f*(q[1]+q[2]);
                float power=-0.5f*(q[0]*d.x*d.x+(q[1]+q[2])*d.x*d.y+q[3]*d.y*d.y);
                float d_opacity=d_alpha*survive*exp(power);
                float d_power=d_opacity*opacity[id];
                values[0]=d_power*(q[0]*d.x+cross*d.y);
                values[1]=d_power*(cross*d.x+q[3]*d.y);
                float4 d_conic=-0.5f*d_power*float4(d.x*d.x,d.x*d.y,d.x*d.y,d.y*d.y);
                for (uint k=0;k<4;++k) values[2+k]=d_conic[k];
                values[6]=d_opacity;
                for (uint k=0;k<3;++k) values[7+k]=transmittance*alpha*upstream[k];

                if (!clamped[id]) {
                    auto f=factors+36*id;
                    float2 local=whiten(rotated_coordinates(float2(f[0],f[1]),d),f[2],f[3],f[4]);
                    float axis_dot[3];
                    for (uint k=0;k<3;++k) {
                        axis_dot[k]=dot(local,float2(f[5+2*k],f[6+2*k]));
                        values[10+k]=d_power*axis_dot[k]*axis_dot[k];
                    }
                    for (uint component=0;component<4;++component) {
                        float derivative=0.0f;
                        for (uint k=0;k<3;++k) {
                            uint index=11+6*component+2*k;
                            derivative+=axis_dot[k]*dot(local,float2(f[index],f[index+1]));
                        }
                        values[13+component]=d_power*derivative;
                    }
                }
                suffix=alpha*color+survive*suffix;
            }
        }
        for (uint k=0;k<17;++k) {
            float sum=simd_sum(values[k]);
            if (simd_lane==0) subtotals[simd_id][k]=sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane<17) {
            float sum=0.0f;
            for (uint g=0;g<8;++g) sum+=subtotals[g][lane];
            partials[17*j+lane]=sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_REDUCE_SOURCE = """
    uint thread_id=thread_position_in_grid.x;
    uint gaussian=thread_id/17, field=thread_id%17, total=spec[1];
    if (gaussian>=spec[0]) return;

    // Locate this Gaussian's interactions in sorted (Gaussian, tile-list row)
    // order. Sum only sequentially and never combine atomic floating outputs.
    uint first=0, last=total;
    while (first<last) {
        uint middle=first+(last-first)/2;
        if (uint(ids[order[middle]])<gaussian) first=middle+1;
        else last=middle;
    }
    float sum=0.0f;
    for (uint i=first;i<total && uint(ids[order[i]])==gaussian;++i)
        sum+=partials[17*order[i]+field];
    gradients[thread_id]=sum;
"""


@lru_cache(maxsize=1)
def backward_kernels():
    make = mx.fast.metal_kernel
    return (
        make("splat_deterministic_shape_factors",
             ["centers", "pose", "focal", "scales", "quaternions", "spec"],
             ["factors"], _FACTOR_SOURCE, header=_FACTOR_HEADER),
        make("splat_deterministic_shape_tiles",
             ["means", "conics", "opacity", "colors", "ids", "offsets",
              "cotangent", "factors", "clamped", "spec"],
             ["partials"], _TILE_SOURCE, header=HEADER + _FACTOR_HEADER),
        make("splat_deterministic_shape_reduce", ["ids", "order", "partials", "spec"],
             ["gradients"], _REDUCE_SOURCE),
    )


def _backward(projected, cotangent, projection_input, camera, ids, offsets, spec, clamped):
    means, conics, opacity, colors, scales, quaternions = projected
    n, total = means.shape[0], ids.size
    if not 0 < total <= MAX_INTERACTIONS:
        raise MemoryError("Unexpected deterministic shape interaction count")
    factors_kernel, tiles_kernel, reduce_kernel = backward_kernels()
    # Match the selected projection's float32 camera-space center calculation.
    world_means = mx.stop_gradient(projection_input["means"])
    homogeneous = mx.concatenate([world_means, mx.ones((n, 1), dtype=mx.float32)], axis=1)
    centers = (camera.W2C @ homogeneous.T).T
    focal = mx.array([float(camera.fx), float(camera.fy)], dtype=mx.float32)
    reduce_spec = mx.array([n, total], dtype=mx.uint32)
    factors = factors_kernel(
        inputs=[centers, camera.W2C, focal, scales, quaternions, reduce_spec],
        output_shapes=[(n, _FACTOR_FIELDS)], output_dtypes=[mx.float32],
        grid=(n, 1, 1), threadgroup=(min(n, 128), 1, 1),
    )[0]
    partials = tiles_kernel(
        inputs=[means, conics, opacity, colors, ids, offsets, cotangent, factors, clamped, spec],
        output_shapes=[(total, _PARTIAL_FIELDS)], output_dtypes=[mx.float32],
        grid=((offsets.size - 1) * _TILE_PIXELS, 1, 1), threadgroup=(_TILE_PIXELS, 1, 1),
    )[0]
    order = mx.argsort((ids.astype(mx.uint64) << 32) | mx.arange(total, dtype=mx.uint64))
    size = n * _PARTIAL_FIELDS
    result = reduce_kernel(
        inputs=[ids, order, partials, reduce_spec],
        output_shapes=[(n, _PARTIAL_FIELDS)], output_dtypes=[mx.float32],
        grid=(size, 1, 1), threadgroup=(min(size, 128), 1, 1),
    )[0]
    d_conics = result[:, 2:6].reshape(n, 2, 2)
    d_scales, d_quaternions = result[:, 10:13], result[:, 13:17]
    if mx.any(clamped).item():
        # The selected inverse clamps its determinant. In that branch the
        # smooth covariance derivative changes, so retain its original VJP
        # with exactly the same fixed-order conic cotangent for affected rows.
        def selected_conics(s, q):
            params = {**projection_input, "means": world_means, "scales": s, "quaternions": q}
            return inverse(project(params, camera)[1])

        clamped_cotangent = mx.where(clamped[:, None, None], d_conics, 0)
        _, fallback = mx.vjp(selected_conics, [scales, quaternions], [clamped_cotangent])
        d_scales += fallback[0]
        d_quaternions += fallback[1]

    return result[:, :2], d_conics, result[:, 6:7], result[:, 7:10], d_scales, d_quaternions


def render(params, camera):
    """Render the frozen SH0 forward image with an opt-in first-order VJP."""
    height, width = camera.H, camera.W
    n = params["means"].shape[0]
    shapes = ((n, 3), (n, 3), (n, 4), (n, 1), (n, 1, 3))
    if not (type(height) is int and type(width) is int and
            0 < height <= 1024 and 0 < width <= 1024 and 0 <= n <= MAX_POINTS):
        raise ValueError("Deterministic VJP exceeds the experimental dimensions or population")
    if set(params) != set(FIELDS) or any(
            params[name].shape != shape or params[name].dtype != mx.float32
            for name, shape in zip(FIELDS, shapes)):
        raise ValueError("Deterministic VJP requires five float32 SH-DC training fields")
    if camera.W2C.shape != (4, 4) or camera.W2C.dtype != mx.float32 or TILE_SIZE != 16:
        raise ValueError("Deterministic VJP requires a float32 4x4 pose and 16x16 tiles")

    def empty_render():
        return mx.zeros((height, width, 3), dtype=mx.float32) + sum(
            mx.sum(value) for value in params.values()) * 0

    if not n:
        return empty_render()

    # World position still receives the ordinary center and conic chain rules.
    # Shape gradients bypass that route and come from the direct pixel derivative.
    projection_input = {
        **params,
        "scales": mx.stop_gradient(params["scales"]),
        "quaternions": mx.stop_gradient(params["quaternions"]),
    }
    means, covariances, radii, visible, depths, colors = project(projection_input, camera)
    ids, offsets = tile_plan(means, radii, visible, depths, height, width)
    if not ids.size:
        return empty_render()
    a, b = covariances[:, 0, 0], covariances[:, 0, 1]
    c, d = covariances[:, 1, 0], covariances[:, 1, 1]
    clamped = mx.stop_gradient(visible & (a * d - b * c <= 1e-6))
    background = mx.zeros((3,), dtype=mx.float32)
    spec = mx.array([width, height, TILE_SIZE], dtype=mx.uint32)
    forward = forward_kernels()[0]
    pixels = height * width

    @mx.custom_function
    def raster(m, q, o, c, scales, quaternions):
        return forward(
            inputs=[m, q, o, c, ids, offsets, background, spec],
            output_shapes=[(height, width, 3)], output_dtypes=[mx.float32],
            grid=(pixels, 1, 1), threadgroup=(min(pixels, 128), 1, 1),
        )[0]

    @raster.vjp
    def raster_vjp(primals, cotangent, _output):
        return _backward(primals, cotangent, projection_input, camera, ids, offsets, spec, clamped)

    return raster(means, inverse(covariances), mx.sigmoid(params["opacities"]), colors,
                  params["scales"], params["quaternions"])


class _DeterministicAdaptiveSession(AdaptiveSession):
    """Supply the experimental render objective to the practical population policy."""

    def step(self, target, camera):
        snapshots = {
            name: {key: dict(value) if isinstance(value, dict) else value
                   for key, value in optimizer.state.items()}
            for name, optimizer in self.optimizers.items()
        }

        def objective(params):
            image = render(params, camera)
            return loss_for(image, target), image

        # Match AdaptiveSession's commit/rollback semantics and leave the selected
        # implementation's source hash intact.
        try:
            (loss, image), gradients = mx.value_and_grad(objective)(self.params)
            updated = {
                name: self.optimizers[name].apply_gradients(
                    {name: gradients[name]}, {name: self.params[name]}
                )[name] for name in FIELDS
            }
            states = [optimizer.state for optimizer in self.optimizers.values()]
            checked = [loss, image, *updated.values(), *gradients.values()]
            checked.extend(optimizer.state[name][moment]
                           for name, optimizer in self.optimizers.items()
                           for moment in ("m", "v"))
            finite = mx.all(mx.stack([mx.all(mx.isfinite(array)) for array in checked]))
            mx.eval(updated, loss, image, gradients, states, finite)
            if not finite.item():
                raise FloatingPointError("Nonfinite deterministic-shape training state")
        except BaseException:
            for name, snapshot in snapshots.items():
                self.optimizers[name].state = snapshot
            raise
        self.params = updated
        self.steps += 1
        return loss, image, gradients


class DeterministicShapeSession(PracticalSession, _DeterministicAdaptiveSession):
    """Use the practical session's existing policy and checkpoint codec."""

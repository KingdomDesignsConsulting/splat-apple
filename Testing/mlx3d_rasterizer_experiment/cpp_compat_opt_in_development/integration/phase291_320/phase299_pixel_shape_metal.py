"""Guarded M4 pilot. Evaluate derivatives of one row in two original captures."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from phase291_320.phase298_pixel_shape_vjp import projected_axes, shape_vjp

PINS = {
    "296": ("aced502b6f91c9a39394785d11e274e4ea088a653f84676197a93d19125ef0a0",
            "a4c080e7abe04b7441be708022fa2f1047675019231b4f533b3a4cb5575a0f3a",4084,5088),
    "287": ("b1f177a975bf91a52762a16c34ba36b4835088614d2b384bd6899fa2abe1e67c",
            "05e071131b2166d57857b50df9425f9428af9325c07676eaedf9d8944abe014c",4136,5150)
}

PIXEL = """
    uint i = thread_position_in_grid.x;
    uint p = pixels[i], width = spec[0], tile = spec[1], row = spec[2];
    uint x=p%width, y=p/width, t=(y/tile)*((width+tile-1)/tile)+x/tile;
    int start=offsets[t], stop=offsets[t+1], end=stop;
    float2 pixel=float2(x,y);
    float T=1.0f;
    float3 accumulated=float3(0.0f);
    for (int j=start;j<stop;++j) {
        int id=ids[j];
        float a=alpha_for(id,pixel,means,conics,opacity);
        if (a<1.0f/255.0f) continue;
        float next=T*(1.0f-a);
        if (next<0.0001f) { end=j; break; }
        float3 c=float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
        accumulated+=(T*a)*c;
        T=next;
    }
    for (int k=0;k<3;++k) rgb[3*i+k]=accumulated[k];
    float3 upstream=float3(cotangent[3*p],cotangent[3*p+1],cotangent[3*p+2]);
    float3 suffix=float3(0.0f);
    float weight=0.0f;
    uint active=0;
    for (int j=end-1;j>=start;--j) {
        int id=ids[j];
        float a=alpha_for(id,pixel,means,conics,opacity);
        if (a<1.0f/255.0f) continue;
        float survive=1.0f-a;
        T/=survive;
        float3 c=float3(colors[3*id],colors[3*id+1],colors[3*id+2]);
        if (id==row) {
            float da=T*dot(upstream,c-suffix);
            float2 d=pixel-float2(means[2*id],means[2*id+1]);
            auto q=conics+4*id;
            float power=-0.5f*(q[0]*d.x*d.x+(q[1]+q[2])*d.x*d.y+q[3]*d.y*d.y);
            weight=(da*survive*exp(power))*opacity[id];
            active=1;
            break;
        }
        suffix=a*c+survive*suffix;
    }
    weights[i]=weight;
    mask[i]=active;
    float2 d=pixel-float2(means[2*row],means[2*row+1]);
    // basis stores U^T for the two left singular vectors of the projected axes.
    float2 local=float2(dot(d,float2(basis[0],basis[1]))*inverse_eigen[0],
                        dot(d,float2(basis[2],basis[3]))*inverse_eigen[1]);
    float cols[3];
    for (int k=0;k<3;++k) {
        cols[k]=local.x*svt[k]+local.y*svt[3+k];
        terms[i*11+k]=weight*cols[k]*cols[k];
    }
    for (int j=0;j<4;++j) {
        float deriv=0;
        for (int k=0;k<3;++k)
            deriv+=cols[k]*(local.x*daxes[j*6+k]+local.y*daxes[j*6+3+k]);
        terms[i*11+3+j]=weight*deriv;
    }
    float4 conic_terms=-0.5f*weight*float4(d.x*d.x,d.x*d.y,d.x*d.y,d.y*d.y);
    for (int k=0;k<4;++k) terms[i*11+7+k]=conic_terms[k];
"""
REDUCE = """
    uint c=thread_position_in_grid.x;
    float total=0;
    for (uint i=0;i<count[0];++i) total+=terms[i*11+c];
    reduced[c]=total;
"""


def execute(mx,np,data,arrays,row,upstream,settings,operators):
    from mlx_gs.training.differentiable import project,inverse
    pixel,reduce=operators
    pixels,axes,rotation,geometry,camera=settings
    n=len(pixels)
    h,w=data["rgb"].shape[:2]
    saved=[mx.array(data[k]) for k in ("means","conics","opacity","colors","ids","offsets")]
    params={f:mx.array(arrays["parameter_"+f]) for f in ("means","quaternions","scales","opacities","sh_coeffs")}
    inputs=[*saved,mx.array(upstream),mx.array(pixels),mx.array([w,int(data["tile_size"]),row],mx.uint32),
            *[mx.array(np.ascontiguousarray(a,np.float32)) for a in geometry]]
    def ordinary_adjoint(conic_vjp):
        def conic(scale,quat):
            return inverse(project({**params,"scales":scale,"quaternions":quat},camera)[1])[row]
        _,grads=mx.vjp(conic,[params["scales"],params["quaternions"]],[conic_vjp])
        return mx.concatenate([g[row] for g in grads])
    hashes=[]
    for _ in range(4):
        terms,weights,mask,rgb=pixel(inputs=inputs,output_shapes=[(n,11),(n,),(n,),(n,3)],
                output_dtypes=[mx.float32,mx.float32,mx.uint32,mx.float32],grid=(n,1,1),
                threadgroup=(min(n,128),1,1))
        reduced=reduce(inputs=[terms,mx.array([n],mx.uint32)],output_shapes=[(11,)],
                       output_dtypes=[mx.float32],grid=(11,1,1),threadgroup=(11,1,1))[0]
        ordinary=ordinary_adjoint(reduced[7:].reshape(2,2))
        mx.eval(weights,mask,rgb,reduced,ordinary)
        layers=[np.asarray(x) for x in (weights,mask,rgb,reduced,ordinary)]
        hashes.append(sha256(b"".join(a.tobytes() for a in layers)).hexdigest())
    weights,mask,rgb,reduced,ordinary=layers
    xy=np.stack((pixels%w,pixels//w),axis=1).astype(float)-data["means"][row]
    observed=reduced[:7].astype(float)
    contributions=np.array([shape_vjp(v[None],np.array([g]),axes,rotation)
                            for v,g in zip(xy,weights)])
    reference=contributions.sum(axis=0)
    allowed=2e-12+4e-4*np.abs(contributions).sum(axis=0)
    rgb_reference=data["rgb"].reshape(-1,3)[pixels]
    report=dict(gates=dict(bitwise_repeat=len(set(hashes))==1,
                           touched_rgb_exact=np.array_equal(rgb,rgb_reference),
                           has_support=bool(mask.any()),
                           finite=bool(np.isfinite(layers[0]).all() and np.isfinite(reduced).all()
                                       and np.isfinite(ordinary).all()),
                           shape_accuracy=bool(np.all(np.abs(reference-observed)<=allowed))),
                dispatch_sha256=hashes,upstream_sha256=sha256(upstream.tobytes()).hexdigest(),
                weights_sha256=sha256(weights.tobytes()).hexdigest(),mask_sha256=sha256(mask.tobytes()).hexdigest(),
                active_pixels=int(mask.sum()),rgb_max_abs=float(abs(rgb-rgb_reference).max()),
                direct_shape=observed.tolist(),cpu_reference=reference.tolist(),allowed_errors=allowed.tolist(),
                fixed_conic_existing_adjoint=ordinary.tolist(),
                reduced_conic=reduced[7:].tolist())
    return report, weights, mask


def run_case(mx,np,case,capture,checkpoint,identity,row,out):
    from mlx_gs.training import practical_checkpoint
    from mlx_gs.renderer.projected_metal import HEADER
    dump_sha,checkpoint_sha,expected_row,expected_id=PINS[case]
    if (sha256(Path(capture).read_bytes()).hexdigest()!=dump_sha or
            sha256(Path(checkpoint).read_bytes()).hexdigest()!=checkpoint_sha or row!=expected_row):
        raise ValueError("Capture or checkpoint identity differs")
    _,arrays=practical_checkpoint.load(checkpoint,identity)
    if int(arrays["ids"][row])!=expected_id:
        raise ValueError("Diagnostic row lineage differs")
    operators=(mx.fast.metal_kernel(name="phase299_shape_pixel",
               input_names=["means","conics","opacity","colors","ids","offsets","cotangent","pixels","spec",
                            "basis","inverse_eigen","svt","daxes"],
               output_names=["terms","weights","mask","rgb"],source=PIXEL,header=HEADER),
               mx.fast.metal_kernel(name="phase299_shape_sum",input_names=["terms","count"],
                                     output_names=["reduced"],source=REDUCE))
    with np.load(capture,allow_pickle=False) as data:
        h,w=data["rgb"].shape[:2]
        tile=int(data["tile_size"]); ids=data["ids"]; offsets=data["offsets"]
        if (h,w)!=(192,256) or tile!=16 or len(ids)>2_000_000:
            raise ValueError("Capture exceeds bounded pilot envelope")
        tiles=np.flatnonzero(np.diff(np.r_[0,np.cumsum(ids==row)][offsets]))
        if not 1<=len(tiles)<=4:
            raise ValueError("Pilot requires one to four touched tiles")
        yy,xx=np.mgrid[:h,:w]
        pixels=np.flatnonzero(np.isin((yy//tile)*((w+tile-1)//tile)+xx//tile,tiles)).astype(np.uint32)
        mean,scale,quat=[arrays["parameter_"+f][row].astype(float) for f in ("means","scales","quaternions")]
        pose=data["W2C"].astype(float); intr=data["intrinsics"].astype(float)
        axes,rotation=projected_axes(mean,scale,quat,pose,intr[:2])
        basis,s,vt=np.linalg.svd(axes,full_matrices=False)
        geometry=(basis.T,1/(s*s+.3),s[:,None]*vt,np.array([basis.T@dr for dr in rotation]))
        fx,fy,cx,cy=map(float,intr)
        camera=SimpleNamespace(W=w,H=h,W2C=mx.array(data["W2C"]),fx=fx,fy=fy,cx=cx,cy=cy)
        settings=(pixels,axes,rotation,geometry,camera)
        loss=data["cotangent"]
        signed=np.random.default_rng(299).uniform(-1e-4,1e-4,size=loss.shape).astype(np.float32)
        results={}
        private=dict(pixels=pixels)
        for name,up in (("loss",loss),("arbitrary_signed",signed)):
            results[name],private[name+"_weights"],private[name+"_mask"]=execute(mx,np,data,arrays,row,up,settings,operators)
        with Path(out).open("xb") as file:
            np.savez(file,**private)
        pixel_sha=sha256(Path(out).read_bytes()).hexdigest()
        loss_result=results["loss"]
        fields=("scales","quaternions")
        initial=np.concatenate([arrays["parameter_"+f][row] for f in fields]).astype(float)
        moments=[np.concatenate([arrays[prefix+f][row] for f in fields]).astype(float)
                 for prefix in ("m_","v_")]
        if any(np.any(m) for m in moments):
            raise ValueError("Pilot requires original zero-moment child")
        rates=np.r_[np.full(3,.005),np.full(4,.001)]
        def adam(gradient):
            g=np.asarray(gradient)
            return initial-rates*(.1*g)/(np.sqrt(.001*g*g)+1e-8)
        reference=adam(loss_result["cpu_reference"])
        observed=adam(loss_result["direct_shape"])
        allowed=8e-6+3e-4*np.abs(reference)
        loss_result["analytical_adam"]=dict(observed=observed.tolist(),reference=reference.tolist(),
                      max_delta=float(np.max(np.abs(observed-reference))),allowed_errors=allowed.tolist(),
                      fixed_conic_existing_adjoint=adam(loss_result["fixed_conic_existing_adjoint"]).tolist())
        loss_result["gates"]["next_shape_parameters"]=bool(np.all(np.abs(observed-reference)<=allowed))
        gates=dict(all_cases=all(all(r["gates"].values()) for r in results.values()),
                   same_support=results["loss"]["mask_sha256"]==results["arbitrary_signed"]["mask_sha256"])
        return dict(case=case,checkpoint_sha256=checkpoint_sha,capture_sha256=dump_sha,
                    native_pixel_sha256=pixel_sha,gaussian=expected_id,row=row,touched_pixels=len(pixels),field_order=["scales","quaternions"],
                    partial_cpu_preprocessed_geometry=True,cases=results,gates=gates,contract_pass=all(gates.values()))

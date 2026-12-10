"""CPU-only census of the Phase 362 eligibility gate on two trained endpoints."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from mlx_gs.preview_checkpoint import CHECKPOINT_LIMIT, read_verified, unique_object
from mlx_gs.prepared_train_streamed import read_geometry
from mlx_gs.training import gradient_reference, practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND, checkpoint_identity

LOW, HIGH, FLOOR, RHO = map(np.float32, (.01, .02, 1e-6, 2**-15))
DOC = ROOT / "Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320"
EVIDENCE = {
    "phase353": "phase353_full_budget_readback.json",
    "phase341": "phase341_streamed_fixture_readback.json",
    "phase358_cpu": "phase358_room_cpu_readback.json",
    "phase358_m4": "phase358_room_native_readback.json",
}
METHOD_SOURCES = (
    "mlx_gs/core/gaussians.py", "mlx_gs/renderer/projection.py", "mlx_gs/renderer/projected_metal.py",
    "mlx_gs/training/bounded_tiles_keyfix.py", "mlx_gs/training/gradient_reference.py",
)
SCENES = {
    "kitchen": dict(views=255, size=[640, 480], step=600,
        descriptor="5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb",
        storage="058ee0ed729c53efb467ffa0e2eafc35dce89f208d0984edde3a9123c8718f53",
        geometry="cedf42432bf56285bf09a3d736db61a9b152d81effc04d2656e4125cbc6215da",
        checkpoint="569e2a43216bd8971ad47ee858620b23cd74aa1bc12dd5c4182b2300dfb560ca",
        source_evidence=dict(phase353="70a1771ee6037a1b7284aef0a6b2fd73f3763f3e1e8bc1e40270fb0f9994e48a",
                             phase341="d96f7d282d86cd1a1a84a718cdf0a6c3ebeafb78b116a25c434497de549434ac")),
    "room": dict(views=251, size=[384, 256], step=121,
        descriptor="a6d0903b63a589e461f2010b4ab60e93fdd92a4c8610ac2e2c4d03f1502dba5d",
        storage="3d04af37103db7f298f23bafa8c0928a069ffe964ff1e71a9d300680af3311b7",
        geometry="70930de0270be3ef793aedd791a83b27d95f9ddec65c6426108694a54daf2d8e",
        checkpoint="4880844e568b0db37c264179eb87a17d2728956fcc10406a6ae40f36977369d2",
        source_evidence=dict(phase358_cpu="1a0f9c4290270700915e756f71347e2a157efea8ff2275b7ab7aca628e30a9b1",
                             phase358_m4="920a082f7c3359e890dd36f238293edd4396bffacdd65990222657f5f2de579c")),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def authenticate(spec, descriptor, storage, checkpoint, protocol):
    evidence = {name: json.loads(read_verified(DOC / EVIDENCE[name], checksum, 64 * 2**20),
                                object_pairs_hook=unique_object) for name,checksum in spec["source_evidence"].items()}
    if "phase353" in evidence:
        proof, fixture = evidence["phase353"], evidence["phase341"]
        require(proof["exact_checkpoint"] and proof["endpoint_checkpoint_sha256"] == spec["checkpoint"] and
                proof["descriptor_sha256"] == spec["descriptor"] and fixture["prepared_sha256"] == spec["storage"] and
                fixture["geometry_sha256"] == spec["geometry"], "Kitchen evidence chain differs")
    else:
        proof, fixture = evidence["phase358_m4"], evidence["phase358_cpu"]
        require(proof["comparison"]["exact_checkpoint"] and
                proof["comparison"]["exact_checkpoint_sha256"] == spec["checkpoint"] and
                fixture["corrected_descriptor_sha256"] == spec["descriptor"] and
                fixture["storage_manifest_sha256"] == spec["storage"] and fixture["geometry_sha256"] == spec["geometry"],
                "Room evidence chain differs")
    manifest = json.loads(read_verified(descriptor, spec["descriptor"], 32_768), object_pairs_hook=unique_object)
    store = json.loads(read_verified(storage / "manifest.json", spec["storage"], 16_384), object_pairs_hook=unique_object)
    require(manifest["version"] == 3 and manifest["backend"] == BACKEND and manifest["size"] == spec["size"] and
            len(manifest["views"]) == spec["views"] and all(row["role"] == "train" for row in manifest["views"]) and
            manifest["prepared_sha256"] == spec["storage"] and store["geometry_sha256"] == spec["geometry"],
            "Descriptor roles or geometry chain differs")
    geometry = read_geometry(read_verified(storage / "geometry.npz", spec["geometry"], 64 * 2**20), spec["views"])
    model = read_verified(checkpoint, spec["checkpoint"], CHECKPOINT_LIMIT)
    with TemporaryDirectory(prefix="phase364-authenticated-") as folder:
        snapshot = Path(folder) / "checkpoint.splat"
        snapshot.write_bytes(model)
        header, arrays = codec.load(snapshot, checkpoint_identity(spec["descriptor"]))
    require(header["steps"] == spec["step"] and header["population"] == 4096 and
            header["runtime"]["sampler_order"] == manifest["sampler_order"], "Checkpoint endpoint or sampler differs")
    serialized_order = (json.dumps(manifest["sampler_order"],separators=(",", ":"))+"\n").encode()
    protocol_sha = manifest["protocol_sha256"]
    lineage = json.loads(read_verified(protocol, protocol_sha, 2**20), object_pairs_hook=unique_object)
    if "phase353" in evidence:
        require(protocol_sha == fixture["protocol_sha256"], "Kitchen source protocol differs")
        relevant = sorted((row for row in lineage["views"] if row["role"] == "train"),key=lambda row: row["name"])
        staged = [dict(file=row["name"],role=row["role"],sha256=row["sha256"]) for row in relevant]
    else:
        require(protocol_sha == fixture["protocol_sha256"], "Room source protocol differs")
        relevant = lineage["ordered_training_source"]
        require([row["id"] for row in relevant] == [row["id"] for row in manifest["views"]],
                "Room staged source order differs")
        staged = [dict(file=row["file"],role=row["role"],sha256=row["sha256"]) for row in relevant]
    require(len(staged) == spec["views"] and all(row["role"]=="train" for row in staged),
            "Staged training-role assignment differs")
    target_index_sha = store["target_index_sha256"]
    target_index = read_verified(storage / "target-index.bin", target_index_sha, 32 * spec["views"])
    require(len(target_index)==32*spec["views"], "Target digest count differs")
    return geometry, arrays, sha256(serialized_order).hexdigest(), manifest, staged, target_index



def world_factor(scales, quaternions):
    f = scales.dtype.type
    r, x, y, z = (quaternions / np.sqrt(np.sum(quaternions**2, axis=1, keepdims=True) + f(1e-12))).T
    q = np.stack([1-2*(y*y+z*z), 2*(x*y-r*z), 2*(x*z+r*y), 2*(x*y+r*z), 1-2*(x*x+z*z), 2*(y*z-r*x),
                  2*(x*z-r*y), 2*(y*z+r*x), 1-2*(x*x+y*y)], axis=1).reshape(-1, 3, 3)
    return q * np.exp(scales)[:, None, :]


def projection(homogeneous, pose, k, gaussians, *, stable):
    """Selected native-order FP32 projection or a factored FP64 check."""
    f = homogeneous.dtype.type
    x, y, z = (pose @ homogeneous.T).T[:, :3].T
    visible = z > f(.01)
    dz = np.where(visible, z, f(1))
    fx, fy, cx, cy = k.astype(f)
    centers = np.stack((fx*(x/dz)+cx, fy*(y/dz)+cy), axis=-1)
    inv = f(1) / dz
    inv2 = inv * inv
    jac = np.zeros((len(z), 2, 3), dtype=f)
    jac[:,0,0], jac[:,0,2] = fx * inv, -(fx*x)*inv2
    jac[:,1,1], jac[:,1,2] = fy * inv, -(fy*y)*inv2
    mat = jac @ pose[:3,:3]
    result = mat @ gaussians
    cov = result @ (result if stable else mat).swapaxes(1,2) + np.eye(2,dtype=f)*f(.3)
    return z, centers, cov


def metrics(cov):
    a,b,c,d = cov.reshape(-1,4).T
    trace = a+d
    determinant = a*d-b*c
    e,f,g,h = (cov / trace[:, None, None]).reshape(-1,4).T
    return trace, determinant, e*h-f*g


def near_selection(z, trace, det, rho, lower, upper, floor, rho_lo, rho_hi):
    return ((z>lower)&(z<=upper)&np.isfinite(trace)&(trace>0)&(det>floor)&(rho>rho_lo)&(rho<=rho_hi))


def ulp(v, sign):
    return np.nextafter(np.float32(v), np.float32(sign)*np.float32(np.inf))


def tile_boxes(centers, radius, width, height):
    tile_limit = np.array([(width-1)//16,(height-1)//16])
    first = np.clip(np.floor((centers-radius[:,None])/16),0,tile_limit).astype(np.int64)
    last = np.clip(np.floor((centers+radius[:,None])/16),0,tile_limit).astype(np.int64)
    return first, last


def alpha_at(x, y, center, conic, opacity):
    x = x - center[0]
    y = y - center[1]
    q = conic
    power = np.float32(-.5)*(q[0]*x*x + (q[1]+q[2])*x*y + q[3]*y*y)
    power = np.where(power<=0, power, -np.inf)
    return np.float32(1)-np.exp(-np.exp(power)*opacity)


def pixel_grid(first, last, width, height):
    x,y = [np.arange(a*16, min((b+1)*16, size), dtype=np.float32)
           for a,b,size in zip(first,last,(width,height),strict=True)]
    return x[None,:],y[:,None]


def visible_contributions(z, centers, conics, opacities, first, last, chosen, width, height):
    """Replay actual clipped tile membership, saturated depth order, and early termination."""
    counts = np.zeros(len(z), dtype=np.int64)
    before = np.zeros(len(z),dtype=np.int64)
    tiles = {}
    for row in np.flatnonzero(chosen):
        for ty in range(first[row,1],last[row,1]+1):
            for tx in range(first[row,0],last[row,0]+1):
                tiles.setdefault((tx,ty), set()).add(row)
    z_min, z_max = z.min(), z.max()
    bins = (((z-z_min)/(z_max-z_min+np.float32(1e-6)))*np.float32(0xffffffff)).astype(np.uint64)
    bins = np.minimum(bins, np.uint64(0xffffffff))
    eligible_depth = z>LOW
    for (tx,ty), targets in tiles.items():
        eligible = eligible_depth & (first[:,0]<=tx)&(last[:,0]>=tx)&(first[:,1]<=ty)&(last[:,1]>=ty)
        members = np.flatnonzero(eligible)
        ordered = members[np.argsort(bins[members], kind="stable")]
        positions = {row: index for index,row in enumerate(ordered) if row in targets}
        for row, index in positions.items():
            before[row] += index
        cutoff = max(positions.values())
        x,y = pixel_grid((tx,ty), (tx,ty), width,height)
        transmittance = np.ones((y.size,x.size),dtype=np.float32)
        live = np.ones(transmittance.shape,dtype=bool)
        for row in ordered[:cutoff+1]:
            if not np.any(live):
                break
            a = alpha_at(x,y,centers[row],conics[row],opacities[row])
            above = live & (a>=np.float32(1/255))
            next_t = transmittance*(np.float32(1)-a)
            accepted = above & (next_t>=np.float32(.0001))
            if row in targets:
                counts[row] += int(accepted.sum())
            transmittance = np.where(accepted,next_t,transmittance)
            live &= ~above | accepted
    return counts,before


def histogram(tallies):
    unique, count = np.unique(tallies, return_counts=True)
    return dict(total=sum(map(int,tallies)), positive_views=int(np.count_nonzero(tallies)),
                max_per_view=int(max(tallies)), histogram={str(k): int(v) for k,v in zip(unique,count,strict=True)},
                min=int(min(tallies)), p50=float(np.median(tallies)), p95=float(np.percentile(tallies,95)))


def scene(spec, descriptor, storage, checkpoint, protocol):
    geometry, arrays, order, manifest, staged, target_index = authenticate(spec, descriptor, storage, checkpoint, protocol)
    means, scales, quats, opacity, sh = [arrays["parameter_"+name] for name in codec.FIELDS]
    world32 = world_factor(scales, quats)
    sigma32 = world32 @ world32.swapaxes(1,2)
    world64 = world_factor(scales.astype(np.float64), quats.astype(np.float64))
    homogeneous = np.column_stack((means,np.ones(len(means),dtype=np.float32)))
    homogeneous64 = homogeneous.astype(np.float64)
    width,height = spec["size"]
    rows, selected_rows = [], []
    oracle_max = 0.
    for i,(pose,k) in enumerate(zip(geometry["W2C"], geometry["intrinsics"], strict=True)):
        z, m, cov = projection(homogeneous,pose,k,sigma32,stable=False)
        z64,m64,cov64 = projection(homogeneous64,pose.astype(np.float64),k,world64,stable=True)
        trace,det,rho = metrics(cov)
        t64,d64,r64 = metrics(cov64)
        require(np.isfinite(z).all() and np.isfinite(m).all() and np.isfinite(cov).all() and np.isfinite(rho).all(),
                "Endpoint projection is nonfinite")
        indices = np.unique(np.r_[0, len(means)-1, np.flatnonzero((z>LOW)&(z<=HIGH))])
        values = [value[indices].astype(np.float64) for value in (means,scales,quats,opacity,sh)]
        oracle_xy, oracle_conic, _, _ = gradient_reference.project(values,pose.astype(np.float64),k)
        conic = np.linalg.inv(cov64[indices])
        error = float(np.max(np.abs(conic-oracle_conic)/(1+np.abs(oracle_conic))))
        oracle_max = max(oracle_max,error)
        require(np.allclose(m64[indices],oracle_xy,rtol=1e-12,atol=1e-9) and error < 1e-8,
                "Independent FP64 projection formula differs")
        valid = z>LOW
        mid = trace*np.float32(.5)
        radii = np.ceil(np.float32(3)*np.sqrt(np.maximum(np.float32(1e-10),
                         mid+np.sqrt(np.maximum(np.float32(1e-10),mid*mid-det))))).clip(0,1000)
        first,last = tile_boxes(m,radii,width,height)
        footprint = (m[:,0]+radii>=0)&(m[:,0]-radii<=width-1)&(m[:,1]+radii>=0)&(m[:,1]-radii<=height-1)
        half_pixel_overlap = ((m[:,0]+radii>=-.5)&(m[:,0]-radii<=width-.5)&
                              (m[:,1]+radii>=-.5)&(m[:,1]-radii<=height-.5))
        outside_gap = np.maximum.reduce((-m[:,0]-radii, m[:,0]-radii-(width-1),
                                         -m[:,1]-radii, m[:,1]-radii-(height-1)))
        near = valid&(z<=HIGH)
        chosen = near_selection(z,trace,det,rho, LOW,HIGH,FLOOR,0,RHO)
        low = near_selection(z,trace,det,rho,ulp(LOW,1),ulp(HIGH,-1),ulp(FLOOR,1),ulp(0,1),ulp(RHO,-1))
        high = near_selection(z,trace,det,rho,ulp(LOW,-1),ulp(HIGH,1),ulp(FLOOR,-1),ulp(0,-1),ulp(RHO,1))
        fp64 = near_selection(z64,t64,d64,r64,.01,.02,1e-6,0,2**-15)
        alpha_alive = np.zeros(len(means),bool)
        a,b,c,d = cov.reshape(-1,4).T
        conics = np.stack((d,-b,-c,a),axis=1)/np.maximum(det,FLOOR)[:,None]
        opacities = np.float32(1)/(np.float32(1)+np.exp(-opacity[:,0]))
        for j in np.flatnonzero(near):
            x,y = pixel_grid(first[j],last[j],width,height)
            alpha_alive[j] = np.any(alpha_at(x,y,m[j],conics[j],opacities[j])>=np.float32(1/255))
        contributed, preceding = visible_contributions(z,m,conics,opacities,first,last,chosen,width,height)
        require(np.all(~(contributed>0)|alpha_alive), "Replay passed a lane without pre-occlusion alpha")
        tile_counts = np.prod(last-first+1,axis=1)*valid
        counters = dict(visible_depth=int(valid.sum()), all_planner_interactions=int(tile_counts.sum()),
                        near_band=int(near.sum()), near_raster_overlap=int((near&footprint).sum()),
                        near_pixel_alpha=int((near&alpha_alive).sum()), near_det_floor=int((near&(det<=FLOOR)).sum()),
                        near_nonpositive_rho=int((near&(rho<=0)).sum()),
                        visible_positive_conditioned_unfloored=int((valid&(det>FLOOR)&(rho>0)&(rho<=RHO)).sum()),
                        selected=int(chosen.sum()), selected_raster_overlap=int((chosen&footprint).sum()),
                        selected_half_pixel_overlap=int((chosen&half_pixel_overlap).sum()),
                        selected_pixel_alpha=int((chosen&alpha_alive).sum()), selected_clipped_tiles=int(tile_counts[chosen].sum()),
                        selected_contributed_rows=int(np.count_nonzero(contributed)),
                        selected_contributed_pixels=int(contributed.sum()),
                        selected_plus_minus_ulp_inner=int(low.sum()), selected_plus_minus_ulp_outer=int(high.sum()),
                        selected_fp64=int(fp64.sum()), fp32_fp64_mask_differences=int(np.count_nonzero(chosen!=fp64)),
                        selected_rho_2e_5=int((chosen&(rho<=np.float32(2e-5))).sum()),
                        wider_003_conditioned=int((valid&(z<=np.float32(.03))&(det>FLOOR)&(rho>0)&(rho<=RHO)).sum()))
        rows.append(counters)
        for j in np.flatnonzero(chosen|fp64|high):
            selected_rows.append(dict(view_index=i,array_row=int(j),gaussian_id=int(arrays["ids"][j]),depth=float(z[j]),
                rho=float(rho[j]),rho_fp64=float(r64[j]),raster_overlap=bool(footprint[j]),pixel_alpha=bool(alpha_alive[j]),
                minimum_extent_gap_px=float(outside_gap[j]),
                clipped_tiles=int(tile_counts[j]), contributed_pixels=int(contributed[j]),
                preceding_tile_memberships=int(preceding[j]),
                fp32=bool(chosen[j]),fp64=bool(fp64[j]),ulp_outer=bool(high[j])))
    omit_histogram = {"all_planner_interactions", "visible_depth", "selected_contributed_pixels"}
    totals = {key:histogram([row[key] for row in rows]) for key in rows[0]}
    for key in omit_histogram:
        del totals[key]["histogram"]
    exact = [row for row in selected_rows if row["fp32"]]
    locations = [[row["view_index"],row["array_row"],row["gaussian_id"],row["contributed_pixels"]] for row in exact]
    candidate_fingerprint = sha256(json.dumps(selected_rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    best = min((r for r in exact if r["contributed_pixels"]>0),
               key=lambda r:(-r["contributed_pixels"],r["rho"],r["view_index"],r["array_row"]),default=None)
    if best is not None:
        i = best["view_index"]
        best = dict(best, camera=manifest["views"][i], staged_source_metadata=staged[i], view_total_planner_interactions=
                    rows[i]["all_planner_interactions"],
                    source_protocol_sha256=manifest["protocol_sha256"],
                    trained_checkpoint_sha256=spec["checkpoint"],
                    authenticated_target_frame=dict(shard=i//16,slot=i%16,sha256=target_index[32*i:32*(i+1)].hex()))
    return dict(views=spec["views"], reference_step=spec["step"], population=len(means),
                camera_row_pairs=spec["views"]*len(means), verified_inputs=spec, distribution=totals,
                ordered_camera_columns=["near_band", "selected", "selected_pixel_alpha", "selected_contributed_rows"],
                ordered_camera_counts=[[row[field] for field in
                    ("near_band", "selected", "selected_pixel_alpha", "selected_contributed_rows")] for row in rows],
                selected_location_columns=["view_index","array_row","stable_id","accepted_pixel_count"],
                ordered_selected_locations=locations, full_candidate_diagnostics_sha256=candidate_fingerprint,
                fp64_oracle_max_scaled_conic_error=oracle_max, checkpoint_sampler_sha256=order,
                cameras_over_interaction_cap=sum(row["all_planner_interactions"]>2_000_000 for row in rows),
                highest_selected_array_row=max((r["array_row"] for r in exact),default=None),
                unique_selected_gaussian_ids=len(set(row["gaussian_id"] for row in exact)),
                minimum_selected_extent_gap_px=min((r["minimum_extent_gap_px"] for r in exact),default=None),
                selected_real_validation_case=best)



if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in SCENES:
        for key in ("descriptor","storage","checkpoint","protocol"):
            cli.add_argument(f"--{name}-{key}", type=Path, required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    results = {n:scene(spec,*[getattr(args,n+"_"+key) for key in ("descriptor","storage","checkpoint","protocol")])
               for n,spec in SCENES.items()}
    report = dict(phase=364,status="PASS",source_image_reads=0,target_pixel_reads=0,training_updates=0,
                  depth_bounds=[.01,.02],determinant_floor=1e-6,rho_bound=2**-15,covariance_ridge=.3,
                  decision_arithmetic="NumPy CPU FP32 emulation with independent factorized FP64 projection",
                  numpy_version=np.__version__,
                  method_source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in METHOD_SOURCES},
                  pixel_support="integer pixels in clipped allocated tiles with alpha>=1/255, before and after CPU occlusion replay",
                  planner_mode="clipped footprint, saturated uint32 bins, stable row order ties",
                  validation_case_selection=["positive accepted pixels","maximum accepted pixels","least normalized determinant",
                                             "least camera index","least checkpoint array row"],
                  transmittance_termination=0.0001, alpha_threshold=1/255,
                  selected_scenes=sum(bool(r["distribution"]["selected"]["total"]) for r in results.values()),
                  scenes=results)
    with args.out.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(sha256(args.out.read_bytes()).hexdigest())

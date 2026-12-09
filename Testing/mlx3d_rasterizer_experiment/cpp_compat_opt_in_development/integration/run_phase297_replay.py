"""Replay two original failures at step 601, with four independent restore pairs each."""
import json
import os
from pathlib import Path
import sys
from time import sleep
from types import SimpleNamespace

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import memory_pressure_gate
from run_phase231_foundation import campaign, real, selected
from run_phase256_practical import exact_state
from run_phase261_integrated import SOURCES
from run_phase295_control import PIN, PROTOCOL, verify_sources

CONTROL = HERE / "phase291_320"
EVIDENCE = ROOT / "results"
CASES = {
    "296": ("phase291-320/phase296-20261208-233755_artifacts/real_bonsai_4096x256x192_2_constrained-shuffle",
            "a4c080e7abe04b7441be708022fa2f1047675019231b4f533b3a4cb5575a0f3a",
            "65a01539393b4bb222c064e0120f98d810d7b6fe4151b6614461a98aadac8182", 4084, 5088, 3793, "scales", 90),
    "287": ("phase261-290/phase287-appearance-1_artifacts/real_bonsai_4096x256x192_1_sh0",
            "05e071131b2166d57857b50df9425f9428af9325c07676eaedf9d8944abe014c",
            "32a5ca772f367322dfd723fb8e1790fe1ad8149904cfd926d3f73f3f374b3da2", 4136, 5150, 974, "quaternions", 0),
}
PAIRS = 4


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def jobs(stage):
    verify_sources()
    check(stage == "297" and digest(PROTOCOL) == PIN, "Unexpected experiment or protocol")
    return [dict(stage=stage, kind="real", workload="bonsai", density="4096x256x192",
                 block=i, mode=case, seed=20404 if case == "296" else 20403, gpu_ceiling=35, checkpoint_sha256=spec[1], pairs=PAIRS)
            for i, (case, spec) in enumerate(CASES.items())]


def inputs(mx, np, case):
    from PIL import Image
    views = json.loads(PROTOCOL.read_text())["views"]
    if case == "287":
        config, sparse, rows, files = selected("bonsai", 20)
        final = {r["name"] for r in views if r["role"] == "final"}
        check(not final.intersection(f.name for f in files), "Legacy fixture touches final split")
        origin = dict(views=20, w=256, h=192, mode="native", workload="bonsai", seed=20403,
                      n=4096, asset_sha="dbfacb792fa6653d83c6ea8dfa4a59602e9d678bc07bf4852bd85dd9f097d815")
        params, cameras, targets, _ = real(mx, np, origin)
        identity = digest_arrays(np, [*params.values(), *targets, *[c.W2C for c in cameras]])
        check(identity == CASES[case][2], "Original Phase 287 complete fixture identity differs")
        return targets[0], cameras[0], files[0].name

    bundle = EVIDENCE / "phase291-320/prepared-inputs/p295-center-20404"
    arrays = bundle / "initial_state.npz"
    receipt = bundle / "receipt.json"
    check(digest(arrays) == "2f8a7b911417d326162b948cc2cbeaa97df6ea4077d00793c7983a100e5f7ebd"
          and digest(receipt) == "1a4dc023714b4de553a802516c2363502f74ab57fe2b2959c8f322e04fbcb8b4",
          "Prepared camera bundle differs")
    train = sorted((v for v in views if v["role"] == "train"), key=lambda v:v["name"])
    row = train[90]
    check(json.loads(receipt.read_text())["camera_order"][90] == row["name"] == "DSCF5668.JPG",
          "Continuation camera name differs")
    image = Path(os.environ["BONSAI_IMAGES_2"]) / row["name"]
    check(digest(image) == row["sha256"], "Target digest differs")
    with np.load(arrays, allow_pickle=False) as data:
        fx, fy, cx, cy = map(float, data["intrinsics"][90])
        cam = SimpleNamespace(W=256,H=192,W2C=mx.array(data["W2C"][90]),fx=fx,fy=fy,cx=cx,cy=cy)
    with Image.open(image) as src:
        target = np.asarray(src.convert("RGB").resize((256,192),Image.Resampling.LANCZOS),np.float32)/255
    return mx.array(target), cam, row["name"]


def state(s):
    result = dict(s.params)
    for name, opt in s.optimizers.items():
        result["step_"+name] = opt.state["step"]
        for moment in ("m","v"):
            result[moment+"_"+name] = opt.state[name][moment]
    result.update(ids=s.ids, parents=s.parents, score=s.score, observations=s.observations)
    return result


def difference(np, left, right):
    a, b = np.asarray(left), np.asarray(right)
    check(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
          "Pair contains nonfinite or incompatible tensors")
    diff = np.abs(a.astype(np.float64)-b.astype(np.float64))
    allowed = 8e-6 + 3e-4*np.abs(b.astype(np.float64)) if a.dtype.kind == "f" else 0.
    return dict(exact=bool(np.array_equal(a,b)), violations=int(np.sum(diff > allowed)), max_abs=float(diff.max()))


def resource(mx):
    free = memory_pressure_gate()
    rc, thermal, _ = command(["pmset","-g","therm"],timeout=10)
    check(free >= 20 and not rc and thermal.strip() and not any(w in thermal.lower() for w in ("critical","severe")),
          "Replay resource gate failed")
    return dict(free_pct=free, thermal=thermal.strip(), allocator=memory(mx))


def reference_dump(mx, np, s, camera, target, path):
    # Separate forward/backward dispatch after all ordinary comparisons.
    from mlx_gs.training.differentiable import project, inverse
    from mlx_gs.training.bounded_tiles import tile_plan
    from mlx_gs.training.separable_loss import loss_for
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.renderer.rasterizer import TILE_SIZE
    means,cov,radii,visible,depth,colors = project(s.params,camera)
    ids,offsets = tile_plan(means,radii,visible,depth,camera.H,camera.W)
    conics = inverse(cov)
    opacity = mx.sigmoid(s.params["opacities"])
    def raster(q):
        return composite(means,q,opacity,colors,ids,offsets,mx.zeros((3,),mx.float32),
                         camera.H,camera.W,TILE_SIZE)
    rgb = raster(conics)
    cotangent = mx.grad(lambda im:loss_for(im,target))(rgb)
    _, conic_vjp = mx.vjp(raster,[conics],[cotangent])
    items = dict(means=means,cov=cov,conics=conics,opacity=opacity,colors=colors,ids=ids,offsets=offsets,
                 rgb=rgb,cotangent=cotangent,conic_vjp=conic_vjp[0],tile_size=TILE_SIZE,
                 W2C=camera.W2C,intrinsics=[camera.fx,camera.fy,camera.cx,camera.cy])
    np.savez(path, **{k:np.asarray(v) for k,v in items.items()})
    return digest(path)


def replay(mx,np,case,out):
    from mlx_gs.training.practical_session import PracticalSession
    base, sha, identity, row, stable_id, parent, field, view = CASES[case]
    checkpoint = (EVIDENCE/base).with_suffix(".private.splat")
    check(digest(checkpoint) == sha, "Original checkpoint hash differs")
    target,cam,name = inputs(mx,np,case)
    def restore():
        session = PracticalSession.load(checkpoint,identity)
        check(session.steps == 600 and session.next_view() == view and
              (int(session.ids[row]),int(session.parents[row])) == (stable_id,parent), "Replay lineage or view differs")
        return session
    pairs = []
    resources = [resource(mx)]
    for _ in range(PAIRS):
        a,b = restore(),restore()
        exact_state(mx,np,a,b)
        before = {k:np.asarray(v)[row].tolist() for k,v in state(a).items() if k in (field,"m_"+field,"v_"+field)}
        outputs = [s.step(target,cam) for s in (a,b)]
        check(a.steps == b.steps == 601, "Wrong continuation step")
        left,right = state(a),state(b)
        reads = []
        for s,(loss,rgb,grad) in zip((a,b),outputs):
            st = state(s)
            reads.append(dict(loss=float(loss.item()), rgb_sha=digest_arrays(np,[rgb]),
                              gradient_sha=digest_arrays(np,list(grad.values())), state_sha=digest_arrays(np,list(st.values())),
                              grad=np.asarray(grad[field])[row].tolist(), after=np.asarray(st[field])[row].tolist(),
                              m=np.asarray(st["m_"+field])[row].tolist(),v=np.asarray(st["v_"+field])[row].tolist()))
        gradient = {k:difference(np,outputs[0][2][k],outputs[1][2][k]) for k in outputs[0][2]}
        delta = {k:difference(np,left[k],right[k]) for k in left}
        pairs.append(dict(before=before,reads=reads,gradient_differences=gradient,state_differences=delta,
                          rgb_exact=reads[0]["rgb_sha"] == reads[1]["rgb_sha"]))
        resources.append(resource(mx))
    dump = out.with_suffix(".private.npz")
    dump_sha = reference_dump(mx,np,restore(),cam,target,dump)
    resources.append(resource(mx))
    return dict(case=case, field=field,row=row,id=stable_id,parent=parent,checkpoint_sha=sha,
                camera_index=view,camera_name=name,target_sha=digest_arrays(np,[target]),
                camera_sha=digest_arrays(np,[cam.W2C,np.array([cam.fx,cam.fy,cam.cx,cam.cy])]),
                rtol=3e-4,atol=8e-6,pairs=pairs,resources=resources,reference_dump_sha=dump_sha)


def worker(args):
    require_inherited_lease()
    job=json.loads(args.worker)
    check(job in jobs("297"),"Unexpected replay job")
    check(json.loads((args.out.parent/"wheel_cache_manifest.json").read_text()) ==
          json.loads((CONTROL/"wheels.json").read_text()),"Wheel inventory differs")
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    mx.set_cache_limit(6*2**30)
    try:
        result=replay(mx,np,job["mode"],args.out)
    finally:
        sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums=dict(private_reference=result["reference_dump_sha"])))
    return 0


def summarize(rows,stage):
    return [dict(case=r["result"]["case"], state_contract_pass=all(
                 p["rgb_exact"] and all(v["violations"]==0 for v in p["state_differences"].values())
                 for p in r["result"]["pairs"])) for r in indexed(rows,jobs(stage)).values()]


if __name__ == "__main__":
    args=parser().parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.exit(worker(args) if args.worker else campaign(args,"297",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase295_control.py","run_phase164_dense.py","run_phase181_matched_capacity.py",
         "phase291_320/bonsai_protocol.json","phase291_320/control_pins.json","phase291_320/wheels.json")))

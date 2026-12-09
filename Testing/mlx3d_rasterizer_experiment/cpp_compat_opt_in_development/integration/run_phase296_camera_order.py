"""Paired Phase 296 schedule experiment derived from the immutable Phase 295 runner.

The training/evaluation loop mirrors the pinned control. Schedule construction,
verification, and evidence are explicit here to preserve the original runner.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, inventory, invariants, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import memory_pressure_gate
from run_phase231_foundation import campaign
from run_phase256_practical import exact_state, state
from run_phase261_integrated import SOURCES

from run_phase295_control import PIN, PROTOCOL, verify_sources

BASE_RUNNER = "9e28e2d01a6d3c9a863b066f02c771fb5f308d209b10467c24a5f7b8dee80348"
WHEEL_MANIFEST = "3e1c62a4cb6c69e84db877b446644b01cb79286f4240422dd6dc1d4d175005c9"
SORTED = "sorted"
SHUFFLED = "constrained-shuffle"


def schedule_digest(values):
    return hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()


def schedule(np, train_indices, mode, seed):
    if train_indices != list(range(255)) or seed not in (20402,20403,20404):
        raise ValueError("Unexpected frozen training indices or block seed")
    if mode == SORTED:
        return train_indices.copy()
    if mode != SHUFFLED:
        raise ValueError("Unknown sampler")
    rng = np.random.default_rng(seed)
    # Two full cycles plus 90 views run before checkpoint. Fix the continuation
    # view and shuffle within exposure strata to keep all 601 view counts equal.
    order = rng.permutation(train_indices[:90]).tolist() + [train_indices[90]]
    order.extend(rng.permutation(train_indices[91:]).tolist())
    if (sorted(order) != train_indices or set(order[:90]) != set(train_indices[:90])
            or order[90] != train_indices[90] or order == train_indices):
        raise ValueError("Sampler violates exposure or continuation contract")
    return order


def jobs(stage):
    verify_sources()
    if (stage != "296" or digest(PROTOCOL) != PIN
            or digest(HERE/"run_phase295_control.py") != BASE_RUNNER
            or digest(HERE/"phase291_320/wheels.json") != WHEEL_MANIFEST):
        raise ValueError("Unexpected phase, reference runner, protocol or dependencies")
    rows = []
    for block, seed in enumerate((20402,20403,20404)):
        modes = (SHUFFLED,SORTED) if block == 1 else (SORTED,SHUFFLED)
        for position, mode in enumerate(modes):
            rows.append(dict(stage=stage,kind="real",workload="bonsai",density="4096x256x192",
                             block=block,mode=mode,position=position,gpu_ceiling=35,
                             seed=seed,steps=600,protocol_sha256=PIN))
    return rows


def train(mx, np, job, out):
    from PIL import Image
    from mlx_gs.training.practical_session import PracticalSession, PopulationPolicy
    from mlx_gs.training.bounded_tiles import render, tile_plan
    from mlx_gs.training.differentiable import project
    from mlx_gs.training.losses import ssim
    from phase295_prepare_sh0 import prepare

    clock_start = perf_counter()
    resources = []
    def sample_resources(stage):
        free = memory_pressure_gate()
        rc, thermal, _ = command(["pmset","-g","therm"],timeout=10)
        if rc or not thermal.strip() or any(x in thermal.lower() for x in ("critical","severe")):
            raise RuntimeError("Cannot establish acceptable thermal status")
        if free < 20:
            raise MemoryError("Free system memory below 20 percent")
        resources.append(dict(stage=stage,free_pct=free,thermal=thermal.strip(),allocator=memory(mx)))

    sample_resources("start")
    images = Path(os.environ["BONSAI_IMAGES_2"])
    sparse = Path(os.environ["TRAIN_ONLY_SPARSE"])
    with TemporaryDirectory(prefix="p295-input-") as folder:
        folder = Path(folder)
        prepare(SimpleNamespace(protocol=PROTOCOL, images=images, sparse=sparse, seed=job["seed"]), folder)
        receipt = json.loads((folder / "receipt.json").read_text())
        with np.load(folder / "initial_state.npz", allow_pickle=False) as data:
            params = {k: mx.array(data[k]) for k in ("means","quaternions","scales","opacities","sh_coeffs")}
            cameras = [SimpleNamespace(W=256,H=192,W2C=mx.array(m),fx=float(k[0]),fy=float(k[1]),
                                       cx=float(k[2]),cy=float(k[3])) for m,k in zip(data["W2C"],data["intrinsics"])]
            cloud_sha = digest_arrays(np,[data["landmark_ids"],data["means"]])
    records = [r for r in json.loads(PROTOCOL.read_text())["views"] if r["role"] != "final"]
    records.sort(key=lambda r: (r["role"] != "train",r["name"]))
    if receipt["camera_order"] != [r["name"] for r in records] or len(cameras) != len(records):
        raise ValueError("Camera and target order differ")
    targets = []
    target_hash = hashlib.sha256()
    for r in records:
        path = images / r["name"]
        if digest(path) != r["sha256"]:
            raise ValueError("Target identity changed")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB").resize((256,192),Image.Resampling.LANCZOS),dtype=np.float32)/255
        target_hash.update(rgb.tobytes())
        targets.append(mx.array(rgb))
    mx.eval(*targets)
    sample_resources("targets_loaded")
    identity = hashlib.sha256((PIN + cloud_sha + target_hash.hexdigest() +
                               digest_arrays(np,[*params.values(),*[c.W2C for c in cameras]])).encode()).hexdigest()
    train_indices = [i for i,r in enumerate(records) if r["role"] == "train"]
    order = schedule(np,train_indices,job["mode"],job["seed"])
    train_names = [records[i]["name"] for i in train_indices]
    ordered_names = [records[i]["name"] for i in order]
    session = PracticalSession(params,identity,PopulationPolicy(max_points=6144),order,job["seed"])

    def evaluate():
        rows = []
        for i in range(len(order),len(records)):
            camera = cameras[i]
            rgb = render(session.params,camera)
            mse = mx.mean(mx.square(rgb-targets[i]))
            similarity = ssim(rgb[None],targets[i][None])
            means,_,radii,visible,depths,_ = project(session.params,camera)
            ids,_ = tile_plan(means,radii,visible,depths,192,256)
            mx.eval(mse,similarity)
            psnr = -10*np.log10(max(float(mse.item()),1e-10))
            if not np.isfinite([psnr,similarity.item()]).all():
                raise FloatingPointError("Nonfinite development metrics")
            rows.append(dict(name=records[i]["name"],psnr=float(psnr),ssim=float(similarity.item()),
                             interactions=len(ids)))
            memory(mx)
        return dict(per_view=rows,psnr=float(np.mean([v["psnr"] for v in rows])),
                    ssim=float(np.mean([v["ssim"] for v in rows])))

    initial = evaluate()
    setup_seconds = perf_counter()-clock_start
    steps, curve, events = [], [], []
    start = perf_counter()
    for step in range(1,job["steps"]+1):
        view = session.next_view()
        if view != order[(step-1)%len(order)]:
            raise ValueError("Sampler departed from training schedule")
        tick = perf_counter()
        loss,_,_ = session.step(targets[view],cameras[view])
        loss = float(loss.item())
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        steps.append(dict(step=step,view=records[view]["name"],ms=(perf_counter()-tick)*1000,
                          loss=loss,population=len(session.ids),memory=memory(mx)))
        if session.last_edit and session.last_edit["step"] == step:
            events.append(session.last_edit)
        if step%60 == 0:
            sample_resources(step)
            before_eval = perf_counter()-start
            metrics = evaluate()
            curve.append(dict(step=step,model_ready_seconds=before_eval,
                              observed_seconds=perf_counter()-start,metrics=metrics))
    elapsed = perf_counter()-start
    sample_resources("checkpoint")
    counts = Counter(row["view"] for row in steps)
    baseline_counts = Counter(train_names[i%len(train_names)] for i in range(600))
    if counts != baseline_counts:
        raise ValueError("Actual view exposure differs from the matched control")
    sampler = dict(indices=order,names=ordered_names,
                   indices_sha256=schedule_digest(order),names_sha256=schedule_digest(ordered_names),
                   counts_through_600=counts,step601_view=train_names[90])
    path = out.with_suffix(".private.splat")
    endpoint = dict(sampler=sampler,setup_seconds=setup_seconds,resource_samples=resources,identity=identity,cloud_sha256=cloud_sha,elapsed_seconds=elapsed,initial=initial,curve=curve,
                    steps=steps,events=events,step600_state_sha256=digest_arrays(np,state(session)))
    write_report(out.with_suffix(".endpoint.json"),endpoint)
    session.save(path)
    restored = PracticalSession.load(path,identity)
    exact_state(mx,np,session,restored)
    sample_resources("restored")
    if (session.steps != 600 or restored.steps != 600
            or session.sampler_order != tuple(order) or restored.sampler_order != tuple(order)):
        raise ValueError("Restored training schedule differs")
    view = session.next_view()
    if restored.next_view() != view or view != train_indices[90]:
        raise ValueError("Continuation view differs")
    results = [s.step(targets[view],cameras[view]) for s in (session,restored)]
    np.testing.assert_array_equal(np.asarray(results[0][1]),np.asarray(results[1][1]))
    deltas = []
    for a,b in zip(state(session),state(restored)):
        deltas.append(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
        if np.asarray(a).dtype.kind in "iu":
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        else:
            np.testing.assert_allclose(np.asarray(a),np.asarray(b),rtol=3e-4,atol=8e-6,equal_nan=False)
    if session.steps != 601 or restored.steps != 601:
        raise ValueError("Continuation step count differs")
    return dict(**endpoint,checkpoint_sha256=digest(path),continuation_max_deltas=deltas,
                step601_state_sha256=digest_arrays(np,state(session)))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    if job not in jobs("296"):
        raise ValueError("Unexpected worker")
    expected = json.loads((HERE/"phase291_320/wheels.json").read_text())
    actual = json.loads((args.out.parent/"wheel_cache_manifest.json").read_text())
    if actual != expected or actual["missing"]:
        raise ValueError("Isolated worker wheel inventory differs from CPU-verified control")
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    mx.set_cache_limit(6*2**30)
    try:
        result = train(mx,np,job,args.out)
    finally:
        sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums={k:result[k] for k in ("checkpoint_sha256","step600_state_sha256","step601_state_sha256")}))


def summarize(rows,stage):
    results = indexed(rows,jobs(stage))
    pairs = {}
    for row in results.values():
        job, result = row["job"],row["result"]
        modes = pairs.setdefault(job["seed"],{})
        modes[job["mode"]] = result
    summary = []
    for seed, pair in pairs.items():
        a,b = pair[SORTED],pair[SHUFFLED]
        if (a["identity"] != b["identity"] or a["cloud_sha256"] != b["cloud_sha256"]
                or a["sampler"]["counts_through_600"] != b["sampler"]["counts_through_600"]
                or a["sampler"]["step601_view"] != b["sampler"]["step601_view"]
                or a["sampler"]["indices_sha256"] == b["sampler"]["indices_sha256"]):
            raise ValueError("Pair lost its controlled input, exposure or treatment")
        summary.append(dict(seed=seed,sorted_endpoint=a["curve"][-1]["metrics"],
                            shuffled_endpoint=b["curve"][-1]["metrics"],
                            sorted_seconds=a["elapsed_seconds"],shuffled_seconds=b["elapsed_seconds"]))
    return summary


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        worker(args)
    else:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        sys.exit(campaign(args,"296",Path(__file__).name,jobs,summarize,
                          (*SOURCES,"run_phase295_control.py","run_phase164_dense.py","run_phase181_matched_capacity.py","run_phase261_integrated.py",
                           "phase295_prepare_sh0.py","phase291_320/bonsai_protocol.json",
                           "phase291_320/control_pins.json","phase291_320/wheels.json")))

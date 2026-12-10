"""Compare two actual optimizer steps with the isolated projection fork."""
import json
from pathlib import Path
import sys
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase369_directional_restart import FIXTURE, checkpoint_identity, codec, inputs
from run_phase375_integrated_directional_vjp import FIELDS, PINS

STAGE = "382"
VIEWS = ("train-0049", "train-0000")
FORK = "phase291_320/phase381_projection_fork.py"
FORK_SHA = "a5e49297acd6d3d328ab29f833c50494d26add545ef96fdc80925ddf3b0e5423"


def jobs(stage):
    _, _, spec, evidence = inputs()
    check(stage == STAGE and GPU_CEILING == 15 and digest(HERE/FORK) == FORK_SHA and all(digest(HERE/path) == sha for path, sha in PINS.items()),
          "Frozen native baseline differs")
    return [dict(stage=stage, kind="real", workload="fork-optimizer", density="4096x640x480", block=0,
                 mode="two-fresh-v4-updates", seed=spec["seed"], gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=evidence["descriptor_sha256"], prepared_sha256=evidence["prepared_sha256"])]


def equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def run(mx, directory):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.training import directional_mean
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy

    sys.path.insert(0, str(HERE/"phase291_320"))
    from phase381_projection_fork import render

    class ForkSession(DirectionalShapeSession):
        def _render(self, params, camera):
            return render(params, camera, directional=True)

    descriptor, storage, spec, evidence = inputs()
    raw = evidence["descriptor_sha256"]
    identity = checkpoint_identity(raw)
    traces, arrays, receipts = {}, {}, {}
    real_pullback = directional_mean.pullback
    with open_prepared(descriptor, raw, storage) as (_, prepared):
        frames = [mx.array(prepared["targets"][i].astype(np.float32)/np.float32(255)) for i in (0, 1)]
        width, height = spec["size"]
        for role, session_cls in (("v4", DirectionalShapeSession), ("fork", ForkSession)):
            session = session_cls({field: mx.array(prepared[field]) for field in FIELDS}, identity,
                                  PopulationPolicy(**POLICY), spec["sampler_order"], spec["seed"])
            traces[role], receipts[role] = [], []
            for index in (0, 1):
                k = prepared["intrinsics"][index]
                camera = SimpleNamespace(W=width, H=height, W2C=mx.array(prepared["W2C"][index]),
                                         fx=float(k[0]), fy=float(k[1]), cx=float(k[2]), cy=float(k[3]))
                calls = []

                def observe(*args, **kwargs):
                    result = real_pullback(*args, **kwargs)
                    calls.append(result[0])
                    return result

                check(session.next_view() == index and spec["views"][index]["id"] == VIEWS[index], "Sampler order differs")
                with patch.object(directional_mean, "pullback", side_effect=observe):
                    loss, rgb, gradients = session.step(frames[index], camera)
                check(session.steps == index + 1 and session.last_edit is None, "Unexpected step or scheduled edit")
                traces[role].append([np.flatnonzero(np.asarray(mask)).tolist() for mask in calls])
                tensors = dict(loss=loss, rgb=rgb, **gradients)
                arrays[role, index] = {name: np.asarray(value) for name, value in tensors.items()}
                out = directory / f"phase382-{role}-step{index+1}.splat"
                session.save(out)
                header, saved = codec.load(out, identity)
                check(len(saved) == 19 and header["steps"] == index + 1, "Unexpected saved state")
                receipts[role].append((out, header, saved))
                check(mx.get_active_memory() + mx.get_cache_memory() <= 13*2**30, "Optimizer diagnostic exceeded memory cap")
    results = []
    for index in (0, 1):
        fields = {key: equal(value, arrays["fork", index][key]) for key, value in arrays["v4", index].items()}
        a, ah, at = receipts["v4"][index]
        b, bh, bt = receipts["fork"][index]
        tensors = {key: equal(value, bt[key]) for key, value in at.items()}
        results.append(dict(step=index+1, camera=VIEWS[index], exact_fields=fields, exact_tensors=tensors,
                            exact_checkpoint=a.read_bytes()==b.read_bytes() and ah==bh,
                            checkpoints={"v4": digest(a), "fork": digest(b)},
                            loss={role: float(arrays[role, index]["loss"]) for role in traces}))
    path = directory/"phase382_optimizer_outputs.npz"
    with path.open("xb") as stream:
        np.savez(stream, **{f"{role}_{i}_{field}": value for (role, i), step in arrays.items() for field, value in step.items()})
    passed = traces["v4"] == traces["fork"] == [[[713]], []] and all(
        item["exact_checkpoint"] and all(item["exact_fields"].values()) and all(item["exact_tensors"].values()) for item in results)
    return dict(optimizer_exact_gate=passed, steps=results, pullback_masks=traces,
                outputs_sha256=digest(path), prepared_target_reads=2, raw_reads=0, dev_reads=0, final_reads=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected native optimizer worker")
    expected = json.loads((HERE/"phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent/"wheel_cache_manifest.json").read_bytes())
    check(actual==expected and not actual["missing"], "Unexpected optimizer dependencies")
    import mlx.core as mx

    mx.set_cache_limit(6*2**30)
    before=resource(mx)
    try:
        with mx.stream(mx.gpu):
            result=run(mx,args.out.parent)
        result["resources"]=[before,resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums={"native_outputs":result["outputs_sha256"]}))
    return 0


def summarize(rows, stage):
    result,=indexed(rows,jobs(stage)).values()
    return result["result"]


def main():
    cli=parser()
    cli.add_argument("--cpu-preflight",action="store_true")
    args=cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out,dict(status="PASS",jobs=jobs(STAGE),views=VIEWS,pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None,"Optimizer probe requires one fresh worker")
    sources=(*PINS,FIXTURE,"run_phase369_directional_restart.py",FORK,
             "phase291_320/PHASE382_FORK_OPTIMIZER_CONTRACT.md","phase291_320/phase382_cpu_preflight.json",
             "phase291_320/wheels.json","run_phase334_kitchen_final.py",
             "../../../../mlx_gs/training/practical_session.py","../../../../mlx_gs/training/practical_checkpoint.py",
             "../../../../mlx_gs/prepared_train.py","../../../../mlx_gs/prepared_train_streamed.py")
    with (patch.object(admission,"CEILING",GPU_CEILING),patch.object(training_lease,"stable_gate",shared_admission)):
        return campaign(args,STAGE,Path(__file__).name,jobs,summarize,sources)


if __name__=="__main__":
    sys.exit(main())

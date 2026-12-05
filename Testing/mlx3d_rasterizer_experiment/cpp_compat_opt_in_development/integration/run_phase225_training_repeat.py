"""Order-balanced repeats and diagnostic stages for the integrated trainer."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase201_foundation import probe,synthetic
from run_phase226_integrated import run


def jobs(_):
    return [dict(kind="integrated",workload="4096x256x256",density="s.035",mode=mode,
                 block=block,seed=20106,gpu_ceiling=35,n=4096,w=256,h=256,footprint=.035,steps=40)
            for block,modes in enumerate((("candidate","native"),("native","candidate")))
            for mode in modes]


def stages(mx,np,job):
    from mlx_gs.training import differentiable
    from mlx_gs.training.adaptive_session import AdaptiveSession
    from mlx_gs.training.bounded_tiles import render as bounded
    from mlx_gs.training.separable_loss import loss_for as separable
    from mlx_gs.training.training_session import Session
    p,cameras,_,_=synthetic(mx,np,job)
    camera=cameras[0]
    t=mx.full((camera.H,camera.W,3),.19)
    use_candidate=job["mode"]=="candidate"
    session=(AdaptiveSession if use_candidate else Session)(p,"stage-probe")
    _,_,g=session.step(t,camera)
    p=session.params
    loss=separable if use_candidate else differentiable.loss_for
    renderer=bounded if use_candidate else differentiable.render
    ms=[]
    with patch.object(differentiable,"loss_for",loss):
        for _ in range(6):
            row=probe(mx,p,t,camera,"bounded" if use_candidate else "native")
            tick=perf_counter()
            image=renderer(p,camera)
            mx.eval(image)
            row["full_render_ms"]=(perf_counter()-tick)*1000
            tick=perf_counter()
            loss_value,grad=mx.value_and_grad(lambda v:loss(renderer(v,camera),t))(p)
            mx.eval(loss_value,grad)
            row["full_objective_vjp_ms"]=(perf_counter()-tick)*1000
            tick=perf_counter()
            updated={k:o.apply_gradients({k:g[k]},{k:p[k]})[k] for k,o in session.optimizers.items()}
            mx.eval(updated,[o.state for o in session.optimizers.values()])
            row["adam_ms"]=(perf_counter()-tick)*1000
            row["memory"]=memory(mx)
            ms.append(row)
    return ms


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("225"):
        raise ValueError("Unexpected repetition")
    mx.set_cache_limit(6*2**30)
    r=run(mx,np,job)
    r["stages"]=stages(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=r,
        output_checksums={k:r[k] for k in ("initial_rgb_sha","state_sha")}))
    return 0


def summarize(rows,phase):
    trials={}
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        trials.setdefault(str(j["block"]),{})[j["mode"]]=dict(
            identity=r["identity"],initial_rgb_sha=r["initial_rgb_sha"],
            first_ms=r["steps"][0]["ms"],warm_ms=median(s["ms"] for s in r["steps"][2:]),
            final=r["final"],elapsed_ms=r["elapsed_ms"],
            stage_ms={k:median(s[k] for s in r["stages"][1:]) for k in r["stages"][0]
                      if k not in ("memory","interactions")},
            interaction_counts=[s["interactions"] for s in r["stages"]])
    for pair in trials.values():
        a,b=pair["native"],pair["candidate"]
        if (a["identity"],a["initial_rgb_sha"])!=(b["identity"],b["initial_rgb_sha"]):
            raise AssertionError("Repeated pair changed inputs")
        pair["warm_speedup"]=a["warm_ms"]/b["warm_ms"]
    return trials


if __name__=="__main__":
    args=parser().parse_args()
    sources=("phase191_training_lease.py","run_phase201_foundation.py","run_phase226_integrated.py",
             "run_phase192_training.py","run_phase200_training.py",
             *("../../../../mlx_gs/"+name for name in ("training/adaptive_session.py",
                 "training/bounded_tiles.py","training/separable_loss.py","training/differentiable.py",
                 "training/training_session.py","training/losses.py","renderer/projected_metal.py",
                 "renderer/renderer.py","renderer/projection.py","renderer/rasterizer.py","core/gaussians.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"225",Path(__file__).name,jobs,summarize,sources))

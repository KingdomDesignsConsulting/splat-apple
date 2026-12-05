"""Compare one bounded, stable-ID clone edit against identical fixed training."""
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase192_training import digest_arrays
from run_phase201_foundation import assets,real
from run_phase226_integrated import run


def jobs(_):
    return [dict(kind="real",workload=name,density="one_edit",mode=mode,block=i,seed=20401+i,
                 n=2048,w=128,h=96,steps=360,gpu_ceiling=35,asset_sha=assets(name)[0],initializer="native")
            for i,name in enumerate(("fern","bonsai"))
            for mode in (("fixed","growth") if i==0 else ("growth","fixed"))]


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.differentiable import FIELDS
    from mlx_gs.training.population_remap import plan,remap
    job=json.loads(args.worker)
    if job not in jobs("218"):
        raise ValueError("Unexpected population worker")
    mx.set_cache_limit(6*2**30)
    events=[]
    sessions=[]
    cls=adaptive_session.AdaptiveSession

    class Tracked(cls):
        def __init__(self,params,identity):
            super().__init__(params,identity)
            self.ids=np.arange(job["n"],dtype=np.int64)
            self.score=mx.zeros((job["n"],),dtype=mx.float32)
            sessions.append(self)

        def step(self,target,camera):
            loss,image,g=super().step(target,camera)
            if 113<=self.steps<=120:
                self.score=self.score+mx.sum(mx.square(g["means"]),axis=1)
            if self.steps==120:
                values=np.asarray(self.score)
                parents=np.argsort(-values,kind="stable")
                parents=parents[values[parents]>0][:256]
                if job["mode"]=="growth":
                    self.clone(parents)
            return loss,image,g

        def clone(self,parents):
            n=len(self.ids)
            edit=plan(self.ids,np.zeros(n,dtype=bool),parents,n,n+256)
            states={name:self.optimizers[name].state[name] for name in FIELDS}
            params,changed=remap(mx,self.params,states,edit)
            # Two colocated contributions start from half the original optical density.
            index=mx.array(parents.astype(np.int32))
            half=mx.sigmoid(self.params["opacities"][index])*.5
            logits=mx.log(half/(1-half))
            opacity=mx.concatenate((params["opacities"][:n].at[index].add(
                logits-params["opacities"][index]),logits))
            params["opacities"]=opacity
            mx.eval(params,changed)
            for name in FIELDS:
                for moment in ("m","v"):
                    np.testing.assert_array_equal(np.asarray(changed[name][moment][:n]),np.asarray(states[name][moment]))
                    if np.asarray(changed[name][moment][n:]).any():
                        raise AssertionError("New clone moments must be zero")
            assert len(parents)>0 and np.array_equal(edit.ids[:n],self.ids)
            for name in FIELDS:
                self.optimizers[name].state={**self.optimizers[name].state,name:changed[name]}
            self.params,self.ids=params,edit.ids
            events.append(dict(step=self.steps,before=n,after=len(edit.ids),id_sha=digest_arrays(np,[edit.ids]),
                               parent_sha=digest_arrays(np,[parents]),survivor_moments_exact=True,child_moments_zero=True))

    with patch.object(adaptive_session,"AdaptiveSession",Tracked):
        result=run(mx,np,dict(job,mode="candidate"))
    result["population_events"]=events
    _,cameras,targets,_=real(mx,np,dict(job,mode=job["initializer"]))
    private=Path(mkdtemp(prefix=f"splat-{job['workload']}-{job['mode']}-review-"))
    panels=[]
    for i in (3,7,11):
        rendered=np.asarray(render(sessions[0].params,cameras[i]))
        reference=np.asarray(targets[i])
        panels.append(np.concatenate((reference,rendered),axis=1))
    pixels=np.round(np.clip(np.concatenate(panels,axis=0),0,1)*255).astype(np.uint8)
    visual=private/"heldout_target_left_render_right.png"
    Image.fromarray(pixels).save(visual)
    result["private_preview_rgb_sha"]=digest_arrays(np,[pixels])
    print("LOCAL_RECONSTRUCTION",visual,flush=True)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={key:result[key] for key in ("initial_rgb_sha","state_sha")}))
    return 0


def summarize(rows,phase):
    trials={}
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        trials.setdefault(j["workload"],{})[j["mode"]]={key:r[key] for key in
            ("identity","initial_rgb_sha","initial","final","curve","elapsed_ms","population_events")}
    for pair in trials.values():
        a,b=pair["fixed"],pair["growth"]
        if (a["identity"],a["initial_rgb_sha"])!=(b["identity"],b["initial_rgb_sha"]):
            raise AssertionError("Population trials start from different states")
        if a["population_events"] or len(b["population_events"])!=1:
            raise AssertionError("Unexpected count of population events")
    return trials


if __name__=="__main__":
    args=parser().parse_args()
    sources=("phase191_training_lease.py","run_phase201_foundation.py","run_phase226_integrated.py",
             "phase166_scene_inputs.py","run_phase192_training.py","run_phase200_training.py",
             *("../../../../mlx_gs/"+name for name in ("training/adaptive_session.py",
                 "training/population_remap.py","training/bounded_tiles.py","training/separable_loss.py",
                 "training/differentiable.py","training/training_session.py","training/losses.py",
                 "renderer/projected_metal.py","renderer/renderer.py","renderer/projection.py",
                 "renderer/rasterizer.py","core/gaussians.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"218",Path(__file__).name,jobs,summarize,sources))

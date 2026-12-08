"""Trace shared-start Bonsai edit decisions without forcing either trajectory."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard
from run_phase231_foundation import campaign, frame_identity, real, scene_job
from run_phase261_integrated import SOURCES, configured_cache, quality


def jobs(stage):
    return [dict(scene_job(stage,"bonsai","trace",block,4096,256,192,20,600),seed=20402+block)
            for block in range(2)]


def trace(mx, np, job):
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession

    params, cameras, targets, _ = real(mx, np,dict(job,mode=job["initializer"]))
    held = tuple(index for index in range(len(cameras)) if index % 4 == 3)
    train = tuple(index for index in range(len(cameras)) if index not in held)
    initial = digest_arrays(np,[*params.values(),*targets,*[camera.W2C for camera in cameras]])

    class TracedSession(PracticalSession):
        def __init__(self, initial_params):
            super().__init__(initial_params, initial, PopulationPolicy(max_points=6144), train, job["seed"])
            self.decisions=[]

        def apply_edit(self, clone, split, prune, *, validate=None):
            selected = {name:self.ids[np.asarray(rows,dtype=np.int64)].tolist()
                        for name,rows in (("clone",clone),("split",split),("prune",prune))}
            score = np.asarray(self.score) / np.maximum(np.asarray(self.observations),1)
            decision = {"step":self.steps,"selected":selected,"population":len(self.ids),
                        "scores_sha":digest_arrays(np,[score])}
            chosen = np.concatenate([np.asarray(clone,dtype=np.int64),np.asarray(split,dtype=np.int64)])
            if chosen.size:
                decision["weakest_selected_score"] = float(np.min(score[chosen]))
            before = quality(mx,np,self,cameras,targets,{"held":held})["held"]
            edit = super().apply_edit(clone,split,prune,validate=validate)
            after = quality(mx,np,self,cameras,targets,{"held":held})["held"] if edit else before
            self.decisions.append(dict(decision, quality_before=before, quality_after=after, event=edit))
            return edit

    runs={}
    frozen=adaptive_session.loss_for
    for name,objective in (("frozen",frozen),("cache",configured_cache())):
        session=TracedSession(params)
        with patch.object(adaptive_session,"loss_for",objective):
            for step in range(1,job["steps"]+1):
                view=session.next_view()
                session.step(targets[view],cameras[view])
                memory(mx)
                if step % 120 == 0:
                    live_guard()
        runs[name]=dict(events=session.decisions,state_sha=digest_arrays(np,[session.ids,session.parents,*session.params.values()]))
    a,b=(runs[key]["events"] for key in ("frozen","cache"))
    differences=[]
    for left,right in zip(a,b):
        if left["step"]!=right["step"]:
            raise AssertionError("Policy schedule differs")
        same=left["selected"]==right["selected"]
        differences.append(dict(step=left["step"],same_stable_ids=same,same_scores=left["scores_sha"]==right["scores_sha"],
            shared={key:len(set(left["selected"][key])&set(right["selected"][key])) for key in left["selected"]}))
    return dict(initial_sha=initial,runs=runs,differences=differences,
                first_selection_divergence=next((r["step"] for r in differences if not r["same_stable_ids"]),None))


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("267") or frame_identity(job["workload"],job["views"])[0]!=job["asset_sha"]:
        raise ValueError("Unexpected attribution inputs")
    mx.set_cache_limit(6*2**30)
    result=trace(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={name:r["state_sha"] for name,r in result["runs"].items()}))
    return 0


def summarize(rows,stage):
    return [dict(job=row["job"],result=row["result"]) for row in indexed(rows,jobs(stage)).values()]


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,"267",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase261_integrated.py")))

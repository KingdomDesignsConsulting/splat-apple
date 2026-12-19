"""Localize on the quality-audited full training world without modifying the fitted scene."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
import os
from pathlib import Path
import signal
from time import monotonic

import living672bridge as prior
from living672bridge import baseline, digest, receipt, require, write_stage
from living672bridge import SOURCE, CONTROLS, DIRECT, PRIOR, RATIO, NEIGHBORS, MIN_CONTROLS, MIN_SPACING, BRIDGE_MODELS, BRIDGE_DB

PRIOR = "cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b"
BRIDGE_SOURCE = "ab8428688a55193d032927435caa3c22e1bc7c821d947c737f2aa3be813fb7b0"
ATLAS = "84cdd44af385916ffb134e8394d9088b5e0824c8fac5fbf256d4bdf31dea637a"
INDEX = "4cf4d5e06a3d7fcb998ac296f3ef579536674ff2c17a27aa558bc428fec56a2f"


def atlas(np,pc,api,a,train,db):
    require(digest(Path(prior.__file__))==BRIDGE_SOURCE,"Exact bridge implementation")
    banks,support,provenance=prior.atlas(np,pc,api,a,train,db)
    proof=receipt(a.atlas,ATLAS)
    index=a.atlas/"index.json"
    require(proof["index"]==INDEX and digest(index)==INDEX and proof["map"]==a.map_sha
            and proof["test_pixel_reads"]==0 and proof["additional_points"]==20215,
            "Exact audited additional world")
    entries=json.loads(index.read_bytes())
    additional={r["point"]:set(r["views"]) for r in entries}
    full=pc.Reconstruction(str(a.mapping/"models"/"0"))
    require(len(additional)==20215 and not set(additional)&set(support),"Distinct additional world IDs")
    for pid,ids in additional.items():
        p=full.points3D[pid]
        true_ids={int(tr.image_id) for tr in p.track.elements}
        require(ids<=true_ids and len(ids)>=3 and max(banks[i][2] for i in ids)-min(banks[i][2] for i in ids)>=MIN_SPACING,
                "Audited track ancestry")
    for view in train.images.values():
        full_view=full.images[view.image_id]
        require(np.array_equal(view.cam_from_world().matrix(),full_view.cam_from_world().matrix()) and
                np.array_equal(np.asarray([p.xy for p in view.points2D]),np.asarray([p.xy for p in full_view.points2D])),
                "Identical original world camera and feature ordering")
    count=0
    with closing(api.open_db(a.bridge/"training.db")) as bridge_db:
        for view in full.images.values():
            identifier=view.image_id
            desc=api.table_array(bridge_db,"descriptors",identifier,np.uint8,{128})
            keypoints=api.table_array(bridge_db,"keypoints",identifier,np.float32,{2,4,6})[:,:2]
            rows=list(view.points2D)
            require(len(desc)==len(keypoints)==len(rows) and np.array_equal(keypoints,np.asarray([r.xy for r in rows])),
                    "Exact audited observation link")
            keep=[(i,int(r.point3D_id)) for i,r in enumerate(rows)
                  if r.has_point3D() and identifier in additional.get(int(r.point3D_id),())]
            require(len(keep)==len({pid for _,pid in keep}),"One additional observation per image")
            values=banks[identifier]
            image_indices=np.asarray([i for i,_ in keep],dtype=np.int64)
            point_ids=np.asarray([pid for _,pid in keep],dtype=np.uint64)
            count+=len(keep)
            banks[identifier]=(*values[:3],np.concatenate((values[3],desc[image_indices])),
                               np.concatenate((values[4],point_ids)))
    require(count==83637,"Full audited additional observations")
    provenance.update(additional_points=len(additional),additional_observations=count,atlas=ATLAS)
    return banks,support,additional,provenance,full


def hypotheses(api,query,banks,support,additional,exclude):
    originals={i for i,b in banks.items() if b[1] and i!=exclude}
    bridges={i for i,b in banks.items() if not b[1]}
    refs=originals|bridges
    require(len(originals)==(249 if exclude is not None else 250) and len(bridges)==BRIDGE_MODELS,
            "Exact reference population")
    allowed={p for p,v in support.items() if len(v)-(exclude in v)>=2}
    allowed|={p for p,v in additional.items() if len(v)-(exclude in v)>=3 and
              max(banks[i][2] for i in v if i!=exclude)-min(banks[i][2] for i in v if i!=exclude)>=MIN_SPACING}
    votes=defaultdict(dict)
    for i in sorted(refs):
        _,_,_,bank,points=banks[i]
        require(len(bank)<=8192 and len(query)<=8192,"Descriptor tile bounds")
        for q,j,d in api.descriptor_candidates(query,bank):
            pid=int(points[j])
            if pid in allowed:
                v=votes[q,pid]
                v[i]=min(v.get(i,math.inf),d)

    def consensus(pool):
        alternatives=defaultdict(list)
        for (q,p),v in votes.items():
            evidence={i:d for i,d in v.items() if i in pool}
            if not evidence: continue
            original=[i for i in evidence if i in originals]
            bridge=[i for i in evidence if i in bridges]
            if p in additional:
                frames=[banks[i][2] for i in evidence]
                corroborated=len(frames)>=2 and max(frames)-min(frames)>=MIN_SPACING
            else:
                mixed=any(abs(banks[i][2]-banks[j][2])>=MIN_SPACING for i in original for j in bridge)
                corroborated=len(original)>=2 or mixed
            alternatives[q].append((min(evidence.values()),p,len(evidence),corroborated))
        ranked=[]
        for q,candidates in alternatives.items():
            ordered=sorted(candidates)
            best,p,count,corroborated=ordered[0]
            second=ordered[1][0] if len(ordered)>1 else math.inf
            if corroborated and best<RATIO*second:
                ranked.append((-count,best,q,p))
        pairs,new,used_q,used_p=[],set(),set(),set()
        for _,_,q,p in sorted(ranked):
            if q in used_q or p in used_p: continue
            used_q.add(q); used_p.add(p)
            pairs.append((q,p))
            if p in additional: new.add((q,p))
        return pairs,new

    global_pairs,global_new=consensus(refs)
    support_votes=Counter(i for pair in global_pairs for i in votes[pair] if i in originals)
    def score(i):
        return support_votes[i]/math.sqrt(max(len(banks[i][3]),100))
    seeds=sorted(originals,key=lambda i:(-score(i),-support_votes[i],i))[:3]
    candidates,proof=[],[]
    for seed in seeds:
        joint=Counter(i for pair in global_pairs if seed in votes[pair] for i in votes[pair] if i!=seed)
        o=sorted(originals-{seed},key=lambda i:(-joint[i],-score(i),i))[:NEIGHBORS]
        b=sorted(bridges,key=lambda i:(-joint[i],i))[:NEIGHBORS]
        pairs,new=consensus({seed,*o,*b})
        candidates.append((seed,o+b,pairs)); proof.append(new)
    candidates.append((None,[],global_pairs)); proof.append(global_new)
    return candidates,proof,dict(original_views=len(originals),bridge_views=len(bridges),candidate_votes=len(votes),
                                 additional_candidates=[len(x) for x in proof],global_pairs=len(global_pairs))


def mixed_inliers(np,pc,api,camera,pose,quality,uv,xyz,pairs,mixed):
    opts = pc.AbsolutePoseEstimationOptions()
    opts.ransac.max_error = api.MAX_ERROR
    opts.ransac.random_seed = api.SEED
    result = pc.estimate_and_refine_absolute_pose(uv,xyz,camera,opts,pc.AbsolutePoseRefinementOptions())
    require(result is not None and np.allclose(result["cam_from_world"].matrix(),pose.matrix(),atol=1e-9,rtol=0),
            "Deterministic fitted pose replay")
    keep = np.flatnonzero(result["inlier_mask"])
    require(len(keep)==quality["inliers"],"Exact inlier mask cardinality")
    return sum(pairs[i] in mixed for i in keep)


def main(a):
    os.umask(0o077)
    signal.alarm(720)
    clock = monotonic()
    require(all(os.environ.get(k)=="1" for k in baseline.THREADS),"Bounded CPU threads")
    require(digest(Path(baseline.__file__))==SOURCE and digest(Path(baseline.base.__file__))==baseline.BASE,
            "Exact prior matching and map helpers")
    baseline.base.authenticate_pycolmap(a.wheel)
    import numpy as np
    import pycolmap as pc
    import localize_phase326_room_dev as api
    for key in baseline.THREADS:
        os.environ[key] = "1"
    require(digest(Path(api.__file__))==baseline.LOCAL and api.LOWE_RATIO_SQUARED==RATIO and
            pc.__version__=="3.13.0" and not pc.has_cuda,"Original geometric gates and CPU solver")
    pc.set_random_seed(326)
    first = receipt(a.controls,CONTROLS)
    require(first["stage"]=="validate" and first["approved"] and first["evaluation"] is None and
            first["map"]==a.map_sha and first["script"]==SOURCE and len(first["accepted"])==9 and
            all(r["sanity"]["passed"] for r in first["accepted"]),"Keep qualified prior controls")
    map_args = argparse.Namespace(**vars(a))
    map_args.stage = "validate"
    map_args.validation = map_args.evaluation = None
    model,db,_,_,_ = baseline.freeze(map_args)
    baseline.limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    train = pc.Reconstruction(str(model))
    k = first["intrinsics"]
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Original map and calibration")
    camera = pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views = {v.name:v for v in train.images.values()}
    banks,support,extra,provenance,full = atlas(np,pc,api,a,train,db)
    source = digest(Path(__file__))
    training = a.stage=="validate"
    if training:
        require(all(getattr(a,key) is None for key in ("validation","evaluation","prior","direct")),"Train-only mode")
        established,query_db = first,db
        diameter = float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
        require(diameter>0,"Known reference camera extent")
    else:
        control = receipt(a.validation,a.validation_sha)
        require(control["stage"]=="validate" and control["script"]==source and control["approved"] and
                control["evaluation"] is None and control["map"]==a.map_sha and control["controls"]==CONTROLS and
                MIN_CONTROLS<=len(control["accepted"]) and control["new_point_gain"]>=1 and
                all(r["sanity"]["passed"] for r in control["accepted"]),
                "Exact qualified full-world controls")
        original = receipt(a.direct,DIRECT)
        require(original["evaluation"]==baseline.EVAL and original["validation"]==CONTROLS and
                original["map"]==a.map_sha and original["script"]==SOURCE,"Frozen query feature provenance")
        query_db = a.direct/"evaluation.db"
        require(digest(query_db)==original["eval_db"],"Exact held-out descriptor bank")
        established = receipt(a.prior,PRIOR)
        ev = receipt(a.evaluation,baseline.EVAL)
        require(established["evaluation"]==baseline.EVAL and established["map"]==a.map_sha and
                len(established["accepted"])==4 and len(established["rejected"])==20 and original["accepted"][0] in
                established["accepted"] and ev["eval_only"] and not ev["training_use"] and
                established["intrinsics"]==k and ev["size"]==baseline.SIZE,"Exact baseline partition and evaluation")
        for r in established["accepted"]+established["rejected"]:
            require(all(r[key]==ev["photos"][r["name"]][key] for key in ("sha256","source_frame")),
                    "Exact frozen sampled identities")

    accepted,rejected,attempts = list(established["accepted"]),[],[]
    with closing(api.open_db(query_db)) as queries:
        ids = api.database_records(queries)
        for row in established["rejected"]:
            baseline.limit(a.out)
            name = row["name"]
            qid = ids[name][0]
            xy = api.table_array(queries,"keypoints",qid,np.float32,{2,4,6})[:,:2]
            desc = api.table_array(queries,"descriptors",qid,np.uint8,{128})
            require(len(xy)==len(desc),"Frozen query feature dimensions")
            excluded = views[name].image_id if training else None
            if training:
                require(excluded==qid,"Exact original query identity")
            candidates,mixed,votes = hypotheses(api,desc,banks,support,extra,excluded)
            pose,quality,pairs,uv,xyz,selection = baseline.choose_pose(np,api,full,camera,xy,candidates)
            attempt = dict(name=name,quality=quality,votes=votes,selection=selection,pose=pose is not None)
            attempts.append(attempt)
            if pose is None:
                rejected.append(row)
                continue
            mixed_count = mixed_inliers(np,pc,api,camera,pose,quality,uv,xyz,pairs,mixed[selection["selected"]])
            attempt["new_point_inliers"] = int(mixed_count)
            proposal = dict(name=name,quality=quality,w2c=pose.matrix().tolist(),method="additional-world-landmarks",
                            new_point_inliers=int(mixed_count))
            if training:
                sanity = baseline.sanity(np,pc,api,full.images[excluded],pairs,uv,xyz,camera,pose,quality,diameter)
                proposal["sanity"] = sanity
                attempt["sanity"] = sanity
            else:
                proposal.update(ev["photos"][name])
            if not mixed_count:
                rejected.append(row)
                attempt["reason"] = "no_required_mixed_inlier"
                continue
            accepted.append(proposal)
    total = len(accepted)+len(rejected)
    require(total==(12 if training else 24) and camera.params.tolist()==k,"Exact partition and calibration")
    if not training:
        require(digest(query_db)==original["eval_db"],"Held-out descriptors unchanged")
    new_point_gain = sum(r.get("new_point_inliers",0)>0 for r in accepted)
    require(digest(a.bridge/"training.db")==BRIDGE_DB,"Bridge features unchanged")
    write_stage(a.out/"report.json",status="PASS",stage=a.stage,script=source,map=a.map_sha,controls=CONTROLS,
                validation=a.validation_sha,evaluation=None if training else baseline.EVAL,prior=None if training else PRIOR,
                approved=(len(accepted)>=MIN_CONTROLS and new_point_gain>=1 and all(r["sanity"]["passed"] for r in accepted) and
                          all(t.get("sanity",{"passed":True})["passed"] for t in attempts)) if training else None,
                size=baseline.SIZE,intrinsics=k,total=total,accepted=accepted,rejected=rejected,attempts=attempts,
                minimum_controls=MIN_CONTROLS,new_point_gain=new_point_gain,minimum_native_spacing=MIN_SPACING,
                bridge_atlas=provenance,training_use=False,gpu=False,elapsed=monotonic()-clock)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","mapping","match","wheel","out","atlas","bridge","timeline")
    for key in (*required,"validation","prior","direct","evaluation"):
        parser.add_argument("--"+key,type=Path,required=key in required)
    parser.add_argument("--map-sha",required=True)
    parser.add_argument("--validation-sha")
    main(parser.parse_args())

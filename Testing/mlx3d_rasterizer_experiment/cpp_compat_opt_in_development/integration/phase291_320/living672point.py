"""Cross-reference map point ambiguity checks using frozen SIFT banks."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import math
import os
from pathlib import Path
import signal
from time import monotonic

import living668 as baseline
from living668 import digest, receipt, require, write_stage

SOURCE = "46381f169280712e6b43e54c24e457cf26cc9dbe828290638206a5f667282311"
CONTROLS = "45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df"
DIRECT = "633b3e378ff72f3c1ed8975e4a00a4de35b1f1e84765fecb5f86a89e591dbdb2"
PRIOR = "d5681b8e71ae28d679a7328605b822c86a546514c5cb525b6181a7b7abf3b6e2"
RATIO = .64
NEIGHBORS = 12
QUERY_BLOCK = 192
MIN_CONTROLS = 10


def mutual_top2(np, query, ref):
    """Keep two forward candidates at most and enforce reverse nearest rank."""
    require(len(query)<=8192 and len(ref)<=8192,"Bounded frozen feature bank")
    if len(query)<2 or len(ref)<2:
        return []
    query,ref = (x.astype(np.float32) for x in (query,ref))
    qnorm,rnorm = (np.einsum("ij,ij->i",x,x) for x in (query,ref))
    reverse_q = np.full(len(ref),-1)
    reverse_d = np.full(len(ref),np.inf,dtype=np.float32)
    forward = []
    ref_ids = np.arange(len(ref))
    for start in range(0,len(query),QUERY_BLOCK):
        group = query[start:start+QUERY_BLOCK]
        d = qnorm[start:start+len(group),None]+rnorm[None,:]-2*(group@ref.T)
        local_reverse = np.argmin(d,axis=0)
        better = d[local_reverse,ref_ids] < reverse_d
        reverse_q[better] = start+local_reverse[better]
        reverse_d[better] = d[local_reverse[better],ref_ids[better]]
        qids = np.arange(len(group))
        for _ in range(2):
            closest = np.argmin(d,axis=1)
            forward.extend(zip(start+qids,closest,d[qids,closest],strict=True))
            d[qids,closest] = np.inf
    return [(int(q),int(r),float(d)) for q,r,d in forward if q==reverse_q[r]]


def point_hypotheses(np, api, refs, query, views):
    """Apply the descriptor ambiguity ratio only after distinct mapped observations are grouped."""
    ids = {view.image_id for view in views}
    require(len(ids)==len(views)>=24,"Distinct original reference cameras")
    votes,sizes = defaultdict(dict),{}
    for view in views:
        bank,points = api.triangulated(refs,view)
        identifier = view.image_id
        sizes[identifier] = len(bank)
        for q,i,d in mutual_top2(np,query,bank):
            point = int(points[i])
            v = votes[q,point]
            v[identifier] = min(v.get(identifier,math.inf),d)

    def consensus(pool):
        groups = defaultdict(list)
        for (q,p),by_view in votes.items():
            ds = sorted(d for view,d in by_view.items() if view in pool)
            if ds:
                groups[q].append((ds[0],p,len(ds)))
        choices = []
        for q,alternatives in groups.items():
            ordered = sorted(alternatives)
            winner,p,support = ordered[0]
            runner_up = ordered[1][0] if len(ordered)>1 else math.inf
            if support>=2 and winner < RATIO*runner_up:
                choices.append((-support,winner,q,p))
        used_q,used_points = set(),set()
        matches = []
        for _,_,q,p in sorted(choices):
            if q not in used_q and p not in used_points:
                used_q.add(q)
                used_points.add(p)
                matches.append((q,p))
        return matches

    all_pairs = consensus(ids)
    support = Counter(i for pair in all_pairs for i in votes[pair])
    def weight(i):
        return support[i]/math.sqrt(max(sizes[i],100))

    seeds = sorted(ids,key=lambda i:(-weight(i),-support[i],i))[:3]
    pools = []
    for seed in seeds:
        joint = Counter(i for pair in all_pairs if seed in votes[pair] for i in votes[pair] if i!=seed)
        neighbors = sorted(joint,key=lambda i:(-joint[i],-weight(i),i))[:NEIGHBORS]
        pools.append((seed,neighbors,consensus({seed,*neighbors})))
    pools.append((None,[],all_pairs))
    return pools,dict(searched=len(ids),candidates=len(votes),all_reference_consensus=len(all_pairs))


def main(a):
    os.umask(0o077)
    signal.alarm(360)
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
                MIN_CONTROLS<=len(control["accepted"]) and all(r["sanity"]["passed"] for r in control["accepted"]),
                "Exact qualified point-consensus controls")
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
    with closing(api.open_db(db)) as refs, closing(api.open_db(query_db)) as queries:
        ids = api.database_records(queries)
        for row in established["rejected"]:
            baseline.limit(a.out)
            name = row["name"]
            qid = ids[name][0]
            xy = api.table_array(queries,"keypoints",qid,np.float32,{2,4,6})[:,:2]
            desc = api.table_array(queries,"descriptors",qid,np.uint8,{128})
            require(len(xy)==len(desc),"Frozen query feature dimensions")
            pool = [v for v in views.values() if v.name!=name]
            require(len(pool)==(249 if training else 250),"No query self-reference")
            candidates,votes = point_hypotheses(np,api,refs,desc,pool)
            pose,quality,pairs,uv,xyz,selection = baseline.choose_pose(np,api,train,camera,xy,candidates)
            attempt = dict(name=name,quality=quality,votes=votes,selection=selection,pose=pose is not None)
            attempts.append(attempt)
            if pose is None:
                rejected.append(row)
                continue
            proposal = dict(name=name,quality=quality,w2c=pose.matrix().tolist(),method="map-point-consensus")
            if training:
                sanity = baseline.sanity(np,pc,api,views[name],pairs,uv,xyz,camera,pose,quality,diameter)
                proposal["sanity"] = sanity
                attempt["sanity"] = sanity
            else:
                proposal.update(ev["photos"][name])
            accepted.append(proposal)
    total = len(accepted)+len(rejected)
    require(total==(12 if training else 24) and camera.params.tolist()==k,"Exact partition and calibration")
    if not training:
        require(digest(query_db)==original["eval_db"],"Held-out descriptors unchanged")
    write_stage(a.out/"report.json",status="PASS",stage=a.stage,script=source,map=a.map_sha,controls=CONTROLS,
                validation=a.validation_sha,evaluation=None if training else baseline.EVAL,prior=None if training else PRIOR,
                approved=(len(accepted)>=MIN_CONTROLS and all(r["sanity"]["passed"] for r in accepted)) if training else None,
                size=baseline.SIZE,intrinsics=k,total=total,accepted=accepted,rejected=rejected,attempts=attempts,
                minimum_controls=MIN_CONTROLS,training_use=False,gpu=False,elapsed=monotonic()-clock)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","mapping","match","wheel","out")
    for key in (*required,"validation","prior","direct","evaluation"):
        parser.add_argument("--"+key,type=Path,required=key in required)
    parser.add_argument("--map-sha",required=True)
    parser.add_argument("--validation-sha")
    main(parser.parse_args())

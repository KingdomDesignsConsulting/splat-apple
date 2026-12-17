"""Unite separately verified original and point-level matches on one native grid."""
import argparse
from contextlib import closing
import math
import os
from pathlib import Path
import signal
from time import monotonic

import living672point as point
from living672point import SOURCE
from living672point import CONTROLS, DIRECT, PRIOR, RATIO, MIN_CONTROLS, digest, receipt, require, write_stage

baseline = point.baseline

POINT_SOURCE = "db0d30e508c504277669cc32efe2e63c18189b53db39a97c5a2f079658cfd563"
RADIUS = 2.
POOL_PAIRS = ((0,0),(1,1),(2,2),(3,3))


def union(xy, original, landmarks):
    """Keep one image-to-world pair within each original native coordinate site."""
    pools,counts = [],[]
    for i,j in POOL_PAIRS:
        core,extra = original[i][2],landmarks[j][2]
        used_q,used_points,cells = set(),set(),{}
        pairs = []
        retained_extra = 0
        for source,items in enumerate((core,extra)):
            for q,p in items:
                if q in used_q or p in used_points:
                    continue
                u,v = (float(x) for x in xy[q])
                require(math.isfinite(u) and math.isfinite(v),"Finite native coordinate")
                ix,iy = math.floor(u/RADIUS),math.floor(v/RADIUS)
                nearby = (site for cx in range(ix-1,ix+2) for cy in range(iy-1,iy+2)
                          for site in cells.get((cx,cy),()))
                if any((x-u)**2+(y-v)**2 <= RADIUS**2 for x,y in nearby):
                    continue
                pairs.append((q,p))
                used_q.add(q)
                used_points.add(p)
                cells.setdefault((ix,iy),[]).append((u,v))
                retained_extra += source
        pools.append((f"same-grid-{i}",[],pairs))
        counts.append(dict(original=len(core),map_point=len(extra),distinct=len(pairs),map_point_added=retained_extra))
    return pools,counts


def main(a):
    os.umask(0o077)
    signal.alarm(360)
    clock = monotonic()
    require(all(os.environ.get(k)=="1" for k in baseline.THREADS),"Bounded CPU threads")
    require(digest(Path(point.__file__))==POINT_SOURCE and digest(Path(baseline.__file__))==SOURCE and
            digest(Path(baseline.base.__file__))==baseline.BASE,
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
            core,original_stats = baseline.correspondences(api,refs,desc,pool)
            extra,point_stats = point.point_hypotheses(np,api,refs,desc,pool)
            candidates,counts = union(xy,core,extra)
            pose,quality,pairs,uv,xyz,selection = baseline.choose_pose(np,api,train,camera,xy,candidates)
            attempt = dict(name=name,quality=quality,original_votes=original_stats,point_votes=point_stats,
                           pool_counts=counts,selection=selection,pose=pose is not None)
            attempts.append(attempt)
            if pose is None:
                rejected.append(row)
                continue
            proposal = dict(name=name,quality=quality,w2c=pose.matrix().tolist(),method="same-grid-consensus-union")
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
                minimum_controls=MIN_CONTROLS,source_point=POINT_SOURCE,native_dedup_radius=RADIUS,training_use=False,gpu=False,elapsed=monotonic()-clock)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","mapping","match","wheel","out")
    for key in (*required,"validation","prior","direct","evaluation"):
        parser.add_argument("--"+key,type=Path,required=key in required)
    parser.add_argument("--map-sha",required=True)
    parser.add_argument("--validation-sha")
    main(parser.parse_args())

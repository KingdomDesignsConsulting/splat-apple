"""Match actual original and bridge votes on pinned original-world landmarks."""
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
MIN_CONTROLS = 10
MIN_SPACING = 20
BRIDGE_MODELS = 738
MAP = "ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14"
BRIDGE_EXPORT = "e9c9e020832c9ba115f2473e8c7a9ab65abefe5bae924d0304c5f2eb6e65a085"
BRIDGE_RECEIPT = "21716a8b0b903a916b8736cff98bbe338ba13027fb4a9443448f2d3f546c3970"
BRIDGE_DB = "4dbbaf4cfe9c9bd487009edcf43bf41a565b76023aa7a1a3767d7c39de9fbde0"
ORIGINAL_DB = "191dd0664f620dad231f158851db09dd1f27d2a7f7549419084aba4c3659149b"


def atlas(np,pc,api,a,train,db):
    metadata = receipt(a.mapping,MAP)
    matcher = receipt(a.bridge,BRIDGE_RECEIPT)
    timeline = receipt(a.timeline,BRIDGE_EXPORT)
    require(metadata["chosen"]==0 and metadata["source"]==BRIDGE_RECEIPT and metadata["export"]==BRIDGE_EXPORT and
            matcher["stage"]=="bridge" and matcher["export"]==BRIDGE_EXPORT and matcher["database"]==BRIDGE_DB and
            matcher["original"]==ORIGINAL_DB and matcher["test_reads"]==0 and not matcher["gpu"] and
            timeline["evaluation_reads"]==0 and timeline["source_frames"]==5712,"Exact original and bridge lineage")
    source = a.bridge/"training.db"
    require(digest(source)==BRIDGE_DB,"Exact carried bridge observation bank")
    full_path = a.mapping/"models"/"0"
    require({p.name:digest(p) for p in full_path.iterdir() if p.is_file()}==metadata["files"],"Exact bridged map")
    full = pc.Reconstruction(str(full_path))
    original_names = {v.name for v in train.images.values()}
    originals = {r["name"]:r["source_frame"] for r in timeline["originals"]}
    bridges = {r["name"]:r["source_frame"] for r in timeline["frames"]}
    require(len(originals)==286 and len(bridges)==857 and
            len(set(originals.values())|set(bridges.values()))==1143 and original_names<=set(originals),
            "Distinct real training capture indices")
    full_names = {im.name for im in full.images.values()}
    require(len(full_names)==988 and full_names & set(originals)==original_names and
            full_names-original_names<=set(bridges),"Pinned original and bridge membership")
    require(train.num_points3D()==70582 and all(pid in full.points3D and
            full.points3D[pid].xyz.tobytes()==P.xyz.tobytes() for pid,P in train.points3D.items()),
            "Byte-identical map point world and identifiers")
    support = {int(pid):{int(tr.image_id) for tr in p.track.elements} for pid,p in train.points3D.items()}
    banks,adopted = {},set()
    count = 0
    with closing(api.open_db(source)) as bridge_db, closing(api.open_db(db)) as refs:
        inputs = api.database_records(bridge_db)
        old_ids = api.database_records(refs)
        for view in train.images.values():
            require(old_ids[view.name]==(view.image_id,view.camera_id),"Trimmed original descriptor identity")
            values,ids = api.triangulated(refs,view)
            banks[view.image_id] = (view.name,True,originals[view.name],values,ids)
        for view in full.images.values():
            if view.name in original_names:
                continue
            require(view.image_id not in banks and inputs[view.name]==(view.image_id,view.camera_id),
                    "Exact bridge descriptor identity")
            distinct = api.table_array(bridge_db,"descriptors",view.image_id,np.uint8,{128})
            xy = api.table_array(bridge_db,"keypoints",view.image_id,np.float32,{2,4,6})[:,:2]
            rows = list(view.points2D)
            require(len(rows)==len(xy)==len(distinct) and np.array_equal(xy,np.asarray([r.xy for r in rows])),
                    "Native bridge feature indices linked with map observations")
            keep = [(i,int(r.point3D_id)) for i,r in enumerate(rows) if r.has_point3D() and r.point3D_id in support]
            index = np.asarray([i for i,_ in keep],dtype=np.int64)
            ids = np.asarray([p for _,p in keep],dtype=np.uint64)
            adopted.update(int(p) for p in ids)
            count += len(ids)
            banks[view.image_id] = (view.name,False,bridges[view.name],distinct[index],ids)
    require(len(banks)==250+BRIDGE_MODELS and len(adopted)==69129 and count==382032,
            "Exact bridge coverage on retained point IDs")
    return banks,support,dict(originals=250,bridges=BRIDGE_MODELS,bridge_observations=count,supported_points=len(adopted),
                              source=BRIDGE_RECEIPT,database=BRIDGE_DB,timeline=BRIDGE_EXPORT)


def bridge_hypotheses(api,query,banks,support,exclude):
    original = {i for i,b in banks.items() if b[1] and i!=exclude}
    bridges = {i for i,b in banks.items() if not b[1]}
    all_refs = original|bridges
    require(len(original)==(249 if exclude is not None else 250) and len(bridges)==BRIDGE_MODELS,"Exact no-self atlas")
    allowed = {p for p,v in support.items() if len(v)-(exclude in v)>=2}
    votes = defaultdict(dict)
    for i in sorted(all_refs):
        _,_,_,bank,points = banks[i]
        require(len(bank)<=8192 and len(query)<=8192,"Bounded original CPU descriptor tiles")
        for q,j,d in api.descriptor_candidates(query,bank):
            p = int(points[j])
            if p in allowed:
                v = votes[q,p]
                v[i] = min(v.get(i,math.inf),d)

    def consensus(pool):
        alternatives = defaultdict(list)
        for (q,p),v in votes.items():
            evidence = {i:d for i,d in v.items() if i in pool}
            if evidence:
                os = [i for i in evidence if i in original]
                bs = [i for i in evidence if i in bridges]
                mixed = any(abs(banks[i][2]-banks[j][2])>=MIN_SPACING for i in os for j in bs)
                alternatives[q].append((min(evidence.values()),p,len(os),mixed))
        ranked = []
        for q,candidates in alternatives.items():
            ordered = sorted(candidates)
            best,p,no,mixed = ordered[0]
            second = ordered[1][0] if len(ordered)>1 else math.inf
            if (no>=2 or mixed) and best < RATIO*second:
                ranked.append((-(no+int(mixed)),best,q,p,no<2))
        pairs,need_bridge,used_q,used_p = [],set(),set(),set()
        for _,_,q,p,mixed_required in sorted(ranked):
            if q not in used_q and p not in used_p:
                used_q.add(q)
                used_p.add(p)
                pairs.append((q,p))
                if mixed_required:
                    need_bridge.add((q,p))
        return pairs,need_bridge

    global_pairs,global_mixed = consensus(all_refs)
    support_votes = Counter(i for pair in global_pairs for i in votes[pair] if i in original)
    def score(i):
        return support_votes[i]/math.sqrt(max(len(banks[i][3]),100))
    seeds = sorted(original,key=lambda i:(-score(i),-support_votes[i],i))[:3]
    candidates,proof = [],[]
    for seed in seeds:
        joint = Counter(i for pair in global_pairs if seed in votes[pair] for i in votes[pair] if i!=seed)
        o = sorted(original-{seed},key=lambda i:(-joint[i],-score(i),i))[:NEIGHBORS]
        b = sorted(bridges,key=lambda i:(-joint[i],i))[:NEIGHBORS]
        pairs,mixed = consensus({seed,*o,*b})
        candidates.append((seed,o+b,pairs))
        proof.append(mixed)
    candidates.append((None,[],global_pairs))
    proof.append(global_mixed)
    return candidates,proof,dict(original_views=len(original),bridge_views=len(bridges),candidate_votes=len(votes),
                                 mixed_candidates=[len(x) for x in proof],global_pairs=len(global_pairs))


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
    banks,support,provenance = atlas(np,pc,api,a,train,db)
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
                MIN_CONTROLS<=len(control["accepted"]) and control["mixed_gain"]>=1 and
                all(r["sanity"]["passed"] for r in control["accepted"]),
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
            candidates,mixed,votes = bridge_hypotheses(api,desc,banks,support,excluded)
            pose,quality,pairs,uv,xyz,selection = baseline.choose_pose(np,api,train,camera,xy,candidates)
            attempt = dict(name=name,quality=quality,votes=votes,selection=selection,pose=pose is not None)
            attempts.append(attempt)
            if pose is None:
                rejected.append(row)
                continue
            mixed_count = mixed_inliers(np,pc,api,camera,pose,quality,uv,xyz,pairs,mixed[selection["selected"]])
            attempt["mixed_required_inliers"] = int(mixed_count)
            proposal = dict(name=name,quality=quality,w2c=pose.matrix().tolist(),method="independent-bridge-vote",
                            mixed_required_inliers=int(mixed_count))
            if training:
                sanity = baseline.sanity(np,pc,api,views[name],pairs,uv,xyz,camera,pose,quality,diameter)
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
    mixed_gain = sum(r.get("mixed_required_inliers",0)>0 for r in accepted)
    require(digest(a.bridge/"training.db")==BRIDGE_DB,"Bridge features unchanged")
    write_stage(a.out/"report.json",status="PASS",stage=a.stage,script=source,map=a.map_sha,controls=CONTROLS,
                validation=a.validation_sha,evaluation=None if training else baseline.EVAL,prior=None if training else PRIOR,
                approved=(len(accepted)>=MIN_CONTROLS and mixed_gain>=1 and all(r["sanity"]["passed"] for r in accepted) and
                          all(t.get("sanity",{"passed":True})["passed"] for t in attempts)) if training else None,
                size=baseline.SIZE,intrinsics=k,total=total,accepted=accepted,rejected=rejected,attempts=attempts,
                minimum_controls=MIN_CONTROLS,mixed_gain=mixed_gain,minimum_native_spacing=MIN_SPACING,
                bridge_atlas=provenance,training_use=False,gpu=False,elapsed=monotonic()-clock)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","mapping","match","wheel","out","bridge","timeline")
    for key in (*required,"validation","prior","direct","evaluation"):
        parser.add_argument("--"+key,type=Path,required=key in required)
    parser.add_argument("--map-sha",required=True)
    parser.add_argument("--validation-sha")
    main(parser.parse_args())

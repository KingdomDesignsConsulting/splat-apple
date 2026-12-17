"""Bidirectional CPU transport with native-resolution final tracking."""
import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import signal
import subprocess

import living670 as shared
from living670 import digest, receipt, require, write_stage

SHARED = "63021bc88046a8e849e17d1051c41b5678d2b4e0df18e9390e6fedd7779ba2dd"
PRIOR = "3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0"
PRIOR_SCRIPT = "5aa46a552007ea6d31e6332beddfb9479404f8e544aa6be478610a822e2c473c"
PRIOR_CONTROL = "f1823184023ea22e4b7e4621815ba3692c0477c2a5c2159f57eb295a6bcb8805"
AUX_DB = "6096f53c0b5a4d58e465752535dbfab9d1225e92cdd0bc0e22cabd029c9b44ce"
WINDOW = 35
REQUIRED = 4
AUX_OFFSETS = (5, 10)


def frame_ids(windows):
    return sorted({n for lo,hi in windows for n in range(min(lo,hi),max(lo,hi)+1)})


def transport_paths(a,pairs,photos):
    require(digest(a.inventory)==a.inventory_sha,"Exact training transport inventory")
    inv=json.loads(a.inventory.read_bytes())
    native=receipt(a.decoded,shared.NATIVE_CONTROL)
    require(inv["manifest"]==shared.short.TRAIN_MANIFEST and inv["native_receipt"]==shared.NATIVE_CONTROL and
            native["stage"]=="validate" and native["evaluation"] is None and not native["gpu"] and
            native["map"]==a.map_sha and native["transport"]=="consecutive-native-frames","Train ancestry")
    paths={}
    windows=pairs+[(first-max(AUX_OFFSETS),first) for first,_ in pairs]
    for index in frame_ids(windows):
        entry=inv["frames"][str(index)]
        name=entry["name"]
        p=a.decoded/"train-tracking-only"/name
        require(name.startswith("Train_") and Path(name).name==name and not p.is_symlink() and
                digest(p)==entry["sha256"],"Immutable training frame")
        paths[index]=p
    for first,last in pairs:
        for i in (first,last):
            require(digest(paths[i])==photos[i]["sha256"],"Exact training endpoint")
    return paths


def decode_eval(a,ev,windows):
    require(digest(a.video)==ev["video_sha256"] and digest(a.ffmpeg)==ev["ffmpeg"],"Frozen capture and decoder")
    indices=frame_ids(windows)
    require(len(indices)<=180 and min(indices)>=0 and max(indices)<509,"Bounded evaluation decode")
    folder=a.out/"tracking-only"
    folder.mkdir(mode=0o700)
    # Encode the union directly so touching windows cannot duplicate decoded frames.
    selection="+".join(f"eq(n\\,{i})" for i in indices)
    vf="select="+selection+",scale="+ev["transform"].split(",scale=",1)[1]
    cmd=[str(a.ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-threads","1","-i",str(a.video),
         "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",vf,"-fps_mode","passthrough",
         "-c:v","mjpeg","-threads","1","-q:v","2","-map_metadata","-1","-n",str(folder/"Track_%04d.jpg")]
    subprocess.run(cmd,check=True,timeout=200)
    return dict(zip(indices,sorted(folder.glob("Track_*.jpg")),strict=True))


def agree(np,x,y,extent):
    p,q=x.matrix(),y.matrix()
    r=p[:,:3]@q[:,:3].T
    angle=math.degrees(math.acos(float(np.clip((np.trace(r)-1)/2,-1,1))))
    separation=float(np.linalg.norm(-p[:,:3].T@p[:,3]+q[:,:3].T@q[:,3])/extent)
    return dict(angle_deg=angle,relative_center=separation,passed=bool(angle<=2 and separation<=.01))



def native_final(cv,np,api,camera,images,anchor):
    """Keep native coordinate precision without changing physical flow tolerances."""
    _,_,uv,xyz,ids,_=anchor
    co=np.asarray(uv-.5,dtype=np.float32)
    first=next(images)
    options=dict(winSize=(81,81),maxLevel=3,criteria=(3,30,.02))
    for target in images:
        if len(co)<api.MIN_INLIERS:
            return None,dict(reason="too_few_surviving_tracks",matches=len(co)),None
        require(first.shape==target.shape==(2160,3840),"Native flow dimensions")
        forward,status,_=cv.calcOpticalFlowPyrLK(first,target,co.reshape(-1,1,2),None,**options)
        require(forward is not None and status is not None,"Native forward flow")
        values=forward[:,0,:]
        keep=(status[:,0]!=0)&np.isfinite(values).all(axis=1)
        keep&=(values[:,0]>=4)&(values[:,0]<3836)&(values[:,1]>=4)&(values[:,1]<2156)
        co,xyz,ids,values=co[keep],xyz[keep],ids[keep],values[keep]
        if len(values):
            reverse,status,_=cv.calcOpticalFlowPyrLK(target,first,values.reshape(-1,1,2),None,**options)
            require(reverse is not None and status is not None,"Native backward flow")
            error=np.linalg.norm(reverse[:,0,:]-co,axis=1)
            keep=(status[:,0]!=0)&np.isfinite(error)&(error<=1.5)
            values,xyz,ids=values[keep],xyz[keep],ids[keep]
        # Deduplicate at the equivalent physical half-resolution sample spacing.
        cells=np.rint((values+.5)*.5-.5).astype(int)
        _,keep=np.unique(cells,axis=0,return_index=True)
        keep.sort()
        co,xyz,ids,first=values[keep],xyz[keep],ids[keep],target
    uv=co.astype(float)+.5
    pose,quality=api.localize(camera,uv,xyz)
    return pose,quality,(uv,xyz,ids)

def main(a):
    os.umask(0o077)
    signal.alarm(520)
    short=shared.short
    hist=short.previous
    require(all(os.environ.get(k)=="1" for k in hist.THREADS),"CPU thread limits")
    require(digest(Path(shared.__file__))==SHARED and digest(Path(short.__file__))==shared.SHORT and
            digest(Path(hist.__file__))==short.SOURCE and digest(Path(hist.base.__file__))==hist.BASE,
            "Frozen source ancestry")
    hist.base.authenticate_pycolmap(a.wheel)
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    import localize_phase326_room_dev as api
    for k in hist.THREADS:
        os.environ[k]="1"
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(digest(Path(api.__file__))==hist.LOCAL and cv.getNumThreads()==1 and not cv.ocl.useOpenCL()
            and cv.__version__=="5.0.0" and pc.__version__=="3.13.0" and not pc.has_cuda,"Pinned CPU runtimes")
    pc.set_random_seed(326)
    previous=receipt(a.previous_controls,PRIOR_CONTROL)
    require(previous["approved"] and previous["script"]==PRIOR_SCRIPT and previous["map"]==a.map_sha and
            previous["evaluation"] is None,"Prior independent qualification")
    map_args=argparse.Namespace(**vars(a))
    map_args.stage="validate"
    map_args.evaluation=map_args.validation=None
    model,db,_,_,_=hist.freeze(map_args)
    k=receipt(a.controls,short.CONTROLS)["intrinsics"]
    train=pc.Reconstruction(str(model))
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Map and lens")
    camera=pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views={v.name:v for v in train.images.values()}
    extent=float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
    require(extent>0,"Training camera extent")
    hist.limit(a.out.parent)
    a.out.mkdir(mode=0o700)

    def pixels(path,native=False):
        with Image.open(path) as image:
            require(image.size==(3840,2160),"Native input dimensions")
            grey=image.convert("L")
            return np.asarray(grey if native else grey.resize((1920,1080),Image.Resampling.LANCZOS))

    def hop(paths,first,last,anchor,precise=False):
        span=abs(last-first)
        require(0<span<=WINDOW,"One bounded hop")
        step=1 if last>first else -1
        if precise:
            p,q,points=native_final(cv,np,api,camera,(pixels(paths[i],native=True) for i in
                                     range(first,last+step,step)),anchor)
            if p is not None:
                uv,xyz,points_ids=points
                mask=short.inliers(np,pc,api,camera,p,q,uv,xyz)
                points=uv[mask],xyz[mask],points_ids[mask]
            return p,q,points
        class Sequence:
            def __len__(self):
                return span+1
            def __iter__(self):
                return (pixels(paths[i]) for i in range(first,last+step,step))
        return shared.transport(cv,np,pc,api,camera,Sequence(),anchor,last)

    if a.stage=="validate":
        require(a.evaluation is None and a.video is None and a.prior is None and a.validation is None,
                "Train-only execution")
        require(digest(a.train_manifest)==short.TRAIN_MANIFEST,"Frozen train timeline")
        photos=json.loads(a.train_manifest.read_bytes())["photos"]
        ids={r["source_frame"]:dict(r,name=name) for name,r in photos.items()}
        pairs=[]
        for order,i in enumerate(short.CONTROL_IDS):
            f=f"LivingRoom_{i-1:04d}.jpg"
            t=f"LivingRoom_{i:04d}.jpg"
            pairs.append((f,t) if order%2==0 else (t,f))
        bounds=[tuple(photos[name]["source_frame"] for name in pair) for pair in pairs]
        paths=transport_paths(a,bounds,ids)
        raw_anchor_ids=sorted({first-offset for first,_ in bounds for offset in AUX_OFFSETS})
        raw_names=sorted({paths[i].name for i in raw_anchor_ids})
        require(len(raw_names)==len(raw_anchor_ids)<=24 and len({paths[i].parent for i in raw_anchor_ids})==1,
                "Bounded auxiliary training features")
        auxiliary=a.out/"train-auxiliary.db"
        hist.extract(pc,paths[raw_anchor_ids[0]].parent,raw_names,camera,auxiliary)
        rows=[]
        with closing(api.open_db(db)) as refs, closing(api.open_db(auxiliary)) as raw:
            identifiers=api.database_records(raw)
            require(set(identifiers)==set(raw_names),"Exact auxiliary training query identities")
            for (first,last),(i,j) in zip(pairs,bounds,strict=True):
                row=dict(anchor=first,target=last,direction=1 if j>i else -1,hop_frames=abs(j-i),
                         attempts=[],passed=False)
                rows.append(row)
                start,end=views.get(first),views.get(last)
                if start is None or end is None:
                    row["reason"]="missing_registered_view"
                    continue
                for offset in AUX_OFFSETS:
                    idx=i-offset
                    excluded={first,last,ids.get(idx,{}).get("name")}
                    pool=[v for n,v in views.items() if n not in excluded]
                    proof=dict(offset=offset)
                    row["attempts"].append(proof)
                    anchor=short.direct_anchor(np,pc,api,train,camera,refs,raw,identifiers[paths[idx].name][0],pool)
                    if anchor is None:
                        proof["reason"]="no_independent_auxiliary_anchor"
                        continue
                    m,q,observed=hop(paths,idx,i,anchor)
                    proof.update(auxiliary_quality=anchor[1],midpoint_quality=q)
                    if m is not None:
                        break
                else:
                    row["reason"]="no_transported_midpoint"
                    continue
                row["anchor_sanity"]=shared.audit_truth(np,start,m,*observed[:2],k,extent)
                if not row["anchor_sanity"]["passed"]:
                    continue
                seed,counts=shared.restart(np,api,train,camera,refs,refs,start.image_id,pool,m,q,observed)
                p,q,points=hop(paths,i,j,seed,precise=True)
                row.update(replenishment=counts,quality=q)
                if p is not None:
                    row["sanity"]=shared.audit_truth(np,end,p,*points[:2],k,extent)
                    row["passed"]=row["sanity"]["passed"]
                print(row,flush=True)
        directions={r["direction"] for r in rows if r["passed"]}
        count=sum(r["passed"] for r in rows)
        checked=all(r.get("anchor_sanity",{"passed":True})["passed"] and
                    r.get("sanity",{"passed":True})["passed"] for r in rows)
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=digest(Path(__file__)),
                    map=a.map_sha,evaluation=None,total=12,required=REQUIRED,accepted=count,
                    approved=count>=REQUIRED and directions=={-1,1} and checked,
                    directions=sorted(directions),route="auxiliary-transport-native-final",offsets=AUX_OFFSETS,trials=rows,training_use=False,gpu=False)
        return

    gate=receipt(a.validation,a.validation_sha)
    require(gate["approved"] and gate["script"]==digest(Path(__file__)) and gate["map"]==a.map_sha and
            gate["stage"]=="validate" and gate["evaluation"] is None and gate["accepted"]>=REQUIRED and
            gate["directions"]==[-1,1] and gate["route"]=="auxiliary-transport-native-final","Bidirectional train gate")
    old=receipt(a.prior,PRIOR)
    one_hop=receipt(a.prior_short,shared.PRIOR)
    direct=receipt(a.direct,short.DIRECT)
    ev=receipt(a.evaluation,hist.EVAL)
    require(old["map"]==a.map_sha and old["script"]==PRIOR_SCRIPT and old["validation"]==PRIOR_CONTROL and
            old["evaluation"]==hist.EVAL and old["accepted"][:2]==one_hop["accepted"] and
            old["accepted"][0]==direct["accepted"][0] and len(old["accepted"])==4 and len(old["rejected"])==20 and
            ev["eval_only"] and not ev["training_use"],"Preserve four accepted poses")
    ids=sorted(ev["photos"],key=lambda n:ev["photos"][n]["source_frame"])
    found={r["name"]:r for r in old["accepted"]}
    missing={r["name"]:r for r in old["rejected"]}
    pairs=[]
    for seed in list(found)[2:]:
        index=ids.index(seed)
        i=found[seed]["source_frame"]
        for other in ids[max(index-1,0):index]+ids[index+1:index+2]:
            if other in missing:
                j=missing[other]["source_frame"]
                require(0<abs(i-j)<=WINDOW,"Nearest sampled neighbor")
                pairs.append((seed,other,i,j))
    attempts= {row["target"]:row for row in old["trials"]}
    prior_seed_index={n:r["source_frame"] for n,r in found.items()}
    for name in list(found)[2:]:
        passed=[x for x in attempts[name]["attempts"] if x.get("pose")]
        require(len(passed)==1 and passed[0]["offset"] in (5,10),"Prior independently accepted auxiliary anchor")
        prior_seed_index[name]-=passed[0]["offset"]
    prior_seed_index[one_hop["accepted"][1]["name"]]=direct["accepted"][0]["source_frame"]
    windows=[(i,j) for _,_,i,j in pairs]+[(prior_seed_index[n],found[n]["source_frame"]) for n in list(found)[2:]]
    paths=decode_eval(a,ev,windows)
    for name in {n for seed,target,_,_ in pairs for n in (seed,target)}:
        r=ev["photos"][name]
        require(digest(paths[r["source_frame"]])==r["sha256"],"Exact heldout endpoints")

    aux_indices=frame_ids([(r["source_frame"]-10,r["source_frame"]) for r in one_hop["rejected"]])
    aux_paths=dict(zip(aux_indices,sorted((a.prior/"tracking-only").glob("Track_*.jpg")),strict=True))
    aux_db=a.prior/"anchors.db"
    query_db=a.direct/"evaluation.db"
    require(digest(aux_db)==AUX_DB and digest(query_db)==direct["eval_db"],"Exact prior query databases")
    for name in list(found)[2:]:
        replay=range(prior_seed_index[name],found[name]["source_frame"]+1)
        require(all(digest(paths[i])==digest(aux_paths[i]) for i in replay),"Exact auxiliary replay frames")
    used={}
    candidates={}
    logs=[]
    with closing(api.open_db(db)) as refs, closing(api.open_db(query_db)) as queries, \
            closing(api.open_db(aux_db)) as aux:
        qid=api.database_records(queries)
        aux_id=api.database_records(aux)
        pool=list(views.values())
        for name in dict.fromkeys(seed for seed,_,_,_ in pairs):
            seed=found[name]
            terminal=seed["source_frame"]
            start=prior_seed_index[name]
            key=aux_paths[start].name
            pre=short.direct_anchor(np,pc,api,train,camera,refs,aux,aux_id[key][0],pool)
            require(pre is not None and pre[1]==next(x["anchor"] for x in attempts[name]["attempts"] if x.get("pose")),
                    "Exact auxiliary anchor repeat")
            p,q,points=hop(paths,start,terminal,pre)
            require(p is not None and q==seed["quality"] and
                    np.allclose(p.matrix(),seed["w2c"],rtol=0,atol=1e-9),"Exact previously accepted anchor repeat")
            used[name]=shared.restart(np,api,train,camera,refs,queries,qid[name][0],pool,p,q,points)
        for seed,target,i,j in pairs:
            anchor,counts=used[seed]
            p,q,points=hop(paths,i,j,anchor,precise=True)
            logs.append(dict(seed=seed,target=target,direction=1 if j>i else -1,hop_frames=abs(j-i),
                             replenishment=counts,pose=p is not None,quality=q))
            if p is not None:
                candidates.setdefault(target,[]).append((seed,p,q))
    accepted=list(old["accepted"])
    rejected=list(old["rejected"])
    consistency={}
    for name,options in candidates.items():
        require(len(options)<=2,"At most two adjacent authorities")
        if len(options)==2:
            consistency[name]=agree(np,options[0][1],options[1][1],extent)
            if not consistency[name]["passed"]:
                continue
        seed,p,q=min(options,key=lambda r:(-r[2]["inliers"],r[2]["p95_error_px"],r[0]))
        accepted.append(dict(name=name,**ev["photos"][name],quality=q,w2c=p.matrix().tolist(),
                             method="single-bidirectional-native-hop",anchor=seed))
        rejected.remove(missing[name])
    require(len(accepted)+len(rejected)==24 and old["accepted"]==accepted[:4] and camera.params.tolist()==k and
            digest(a.video)==ev["video_sha256"],"Fixed scope, calibration and prior poses")
    write_stage(a.out/"report.json",status="PASS",stage="localize",script=digest(Path(__file__)),map=a.map_sha,
                prior=PRIOR,validation=a.validation_sha,evaluation=hist.EVAL,size=hist.SIZE,intrinsics=k,total=24,
                accepted=accepted,rejected=rejected,attempts=logs,consistency=consistency,
                decoded_frames=len(paths),training_use=False,gpu=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("validate","localize"))
    required=("controls","previous-controls","mapping","match","wheel","out")
    for name in (*required,"train-manifest","decoded","inventory","validation","evaluation","prior","prior-short",
                 "direct","video","ffmpeg"):
        cli.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","inventory-sha","validation-sha"):
        cli.add_argument("--"+name,required=name=="map-sha")
    main(cli.parse_args())

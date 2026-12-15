"""Phase 614. CPU geometry pilot, scratch candidates only, no installed assets."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import monotonic
import sweep613 as s
from sweep613 import p,fit,np,check,digest,pin,cKDTree,budget
from PIL import Image

RC=fit.DATA/"phase571-selected-20261214-223506"
RC_PIN="e9ed6a5335a8b43dea111ab428e59bf4088e6761eec4b160f34b65aef5ace6f8"
PILOT=fit.DATA/"phase613-sweep-20261215-052245"
REPORT="5eb819043f7e72515b93fd65513102da1ab2662d6a30a439ca4abfdf723eef40"
SEAL="3f6a421f31d9ba4c1a49d8d84fdbf5339aa54d4acab8fa120b70af061a384497"
SWEEP="3b42d5a58b03950ab5857a8863eb50be1a7ebc4994f084381f90492d44511f1c"


def read(file,expected):
    pin(file,expected)
    return json.loads(file.read_bytes())


def stage(scene,entry,dense,anchors,out):
    pin(RC/(scene+".bin"),entry["binary"])
    pin(RC/(scene+".json"),entry["cameras"])
    a=np.fromfile(RC/(scene+".bin"),"<f4").reshape(350000,16)
    p.validate(a)
    b=a.copy()
    xyz,_,poses,tracks,_=fit.load(scene,False)
    n=len(xyz)
    check(n==dense["sparse"] and np.array_equal(a[:n,:3],xyz),"Sparse registration")
    grid=p.inputs(scene,1024)
    check(np.array_equal(grid[0][:,:12],poses[:,:12]),"Camera consistency")
    ids=np.arange(n,330000)
    changed=set()
    moves=[]
    for item in anchors:
        i=item["anchor"]
        anchor=grid[0][i]
        uv,z=s.project(anchor,a[ids,:3])
        keep=(z>.04)&(a[ids,7]>=.04)
        index=ids[keep]
        tree=cKDTree(uv[keep])
        eligible=np.flatnonzero(np.array(item["accepted"])&(np.array(item["truth"])==0)&
                                (np.array(item["votes"])>=3)&(np.array(item["track_votes"])>=1))
        for k in eligible:
            seed=item["seed"][k]
            estimate=item["depth"][k]
            if seed==estimate:
                continue
            candidates=tree.query_ball_point(item["xy"][k],3.)
            options=[]
            for slot in candidates:
                row=int(index[slot])
                depth=z[row-n]
                if row in changed or abs(depth/seed-1)>.04 or abs(depth/estimate-1)>.06:
                    continue
                distance=float(np.linalg.norm(uv[row-n]-item["xy"][k]))
                options.append((distance,row,depth))
            if not options:
                continue
            distance,row,depth=min(options)
            ratio=float(np.clip(.5*(estimate/depth-1),-.01,.01))
            if abs(ratio)<1e-6:
                continue
            b[row,:3]=a[row,:3]+ratio*(a[row,:3]-anchor[9:12])
            changed.add(row)
            moves.append(dict(anchor=i,index=int(k),row=row,depth=float(depth),
                              reference=estimate,radius=distance,ratio=ratio))
    check(0<len(changed)<=640 and np.array_equal(a[:n],b[:n]) and
          np.array_equal(a[330000:],b[330000:]) and np.array_equal(a[:,3:],b[:,3:]) and
          set(np.flatnonzero(np.any(a!=b,axis=1)))==changed,"Unbounded move or inactive pilot")
    p.validate(b)
    file=out/(scene+".bin")
    with file.open("xb") as f:
        b.tofile(f)
    return dict(scene=scene,parent=entry["binary"],sparse=n,moves=moves,candidate=digest(file))


def witness_depth(a,b,ids,scene):
    # Check how far each moved row lies from a stable local median of
    # withheld P613 sparse landmarks in the anchor camera. Diagnostic only.
    xyz,_,_,tracks,_=fit.load(scene,False)
    seen=np.bincount(np.concatenate([tracks[j] for j in s.TRAIN]),minlength=len(xyz))
    poses=p.inputs(scene,1024)[0]
    pairs=[]
    for anchor in s.ANCHORS[scene]:
        rows=[e["row"] for e in ids if e["anchor"]==anchor]
        if not rows:
            continue
        pose=poses[anchor]
        ctrl=tracks[anchor]
        ctrl=ctrl[(ctrl%5==0)&(seen[ctrl]>=2)]
        uv,z=s.project(pose,xyz[ctrl])
        mask=z>.04
        query,za=s.project(pose,a[rows,:3])
        new,zb=s.project(pose,b[rows,:3])
        check(np.max(np.abs(new-query))<.01 and np.max(np.abs(zb/za-1))<=.01001,"Ray drift")
        dist,k=cKDTree(uv[mask]).query(query,k=3)
        depths=z[mask][k]
        median=np.median(depths,axis=1)
        use=(dist[:,2]<=64)&(np.ptp(depths,axis=1)<=.08*median)
        errors=np.abs(np.column_stack((za,zb))/median[:,None]-1)
        pairs.extend(errors[use].tolist())
    check(len(pairs)>0,"No depth witness")
    values=np.asarray(pairs)
    return dict(count=len(values),mae=values.mean(0).tolist(),p90=np.quantile(values,.9,axis=0).tolist(),
                bad10=(values>.10).sum(0).tolist(),paired=pairs)


def evaluate(scene,stage,views,out,exe):
    pin(RC/(scene+".bin"),stage["parent"])
    pin(out/(scene+".bin"),stage["candidate"])
    a,b=[np.fromfile(d/(scene+".bin"),"<f4").reshape(350000,16) for d in (RC,out)]
    witness=witness_depth(a,b,stage["moves"],scene)
    grid=p.inputs(scene,1024)
    records=[]
    for i in views:
        check(i in s.HELD,"Not reserved")
        pose,photo=p.target(grid,i)
        pos=pose.copy()
        top=(len(photo)-576)/2
        pos[15]-=top
        j=int(top)
        target=(1-top+j)*photo[j:j+576].astype(float)+(top-j)*photo[j+1:j+577]
        mask=np.zeros((576,1024),bool)
        # Identical support mask for both arms. Use the original projection
        # of consensus-backed moved rows. It does not assert visibility.
        rows=[e["row"] for e in stage["moves"]]
        uv,z=s.project(pos,a[rows,:3])
        for x,y in np.rint(uv[z>.04]).astype(int):
            if 0<=x<1024 and 0<=y<576:
                mask[max(0,y-8):y+9,max(0,x-8):x+9]=True
        check(mask.any(),"No local comparison")
        case=dict(camera=i,mask_count=int(mask.sum()),mask=sha256(mask).hexdigest(),
                  target=grid[2]["frames"][i],scores=[])
        for name,model in (("parent",a),("moved",b)):
            rgb,proof=p.ablate.raster(exe,model,1024,576,pos[:9].reshape(3,3),pos[9:12],pos[12:])
            m=p.ablate.ref.metrics(rgb,target)
            error=(rgb-target)/255
            image=out/f"{scene}-{i}-{name}.png"
            with image.open("xb") as f:
                Image.fromarray(rgb).save(f,format="PNG",compress_level=1)
            case["scores"].append(dict(arm=name,psnr=m["psnr"],mse=m["mse"],ssim=m["ssim"],
                    local_abs=float(np.abs(error[mask]).sum()),png=digest(image),**proof))
        records.append(case)
        budget(out)
    mse,ssim,local=[np.array([[score[key] for score in r["scores"]] for r in records]) for key in ("mse","ssim","local_abs")]
    psnr=-10*np.log10(mse.mean(0))
    mean=ssim.mean(0)
    local=local.sum(0)/(3*sum(r["mask_count"] for r in records))
    gates=dict(global_psnr=bool(psnr[1]>=psnr[0]),global_ssim=bool(mean[1]>=mean[0]),
               local_mae=bool(local[1]<local[0]),wins=int(np.sum(mse[:,1]<mse[:,0]))>=3,
               depth=all(witness[k][1]<=witness[k][0] for k in ("mae","p90","bad10")))
    return dict(scene=scene,n=len(stage["moves"]),global_psnr=psnr.tolist(),ssim=mean.tolist(),
                local_mae=local.tolist(),depth=witness,views=records,gates=gates,accepted=all(gates.values()))


def main(out):
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    pin(Path(s.__file__),SWEEP)
    pin(Path(p.__file__),s.PROG)
    pin(p.PACK/"report.json",p.PACK_SHA)
    for name,value in p.SOURCES.items():
        pin(p.ROOT/name,value)
    pack=read(RC/"report.json",RC_PIN)
    source=read(PILOT/"proposals.json",SEAL)
    report=read(PILOT/"report.json",REPORT)
    check(report["status"]=="PASS" and report["proposals"]==SEAL and source["pack"]==pack["pack"]==p.PACK_SHA,"Lineage")
    name,pin_dense=p.ablate.SERIES["dense"]
    dense=read(fit.DATA/name/"report.json",pin_dense)
    stages={}
    for scene in s.ANCHORS:
        anchors=[x for x in source["anchors"] if x["scene"]==scene]
        check([x["anchor"] for x in anchors]==s.ANCHORS[scene],"Anchor identity")
        entry,=[x for x in pack["scenes"] if x["scene"]==scene]
        original,=[x for x in dense["scenes"] if x["scene"]==scene]
        stages[scene]=stage(scene,entry,original,anchors,out)
    file=out/"moves.json"
    fit.write(file,stages)
    seal=digest(file)
    fit.write(out/"seal.json",dict(sha256=seal))
    print("sealed",seal,[len(v["moves"]) for v in stages.values()],flush=True)
    exe=p.ablate.compile_checked(out)
    results=[]
    for scene in s.ANCHORS:
        views=[i for x in report["results"] if x["scene"]==scene for i in x["score_views"]]
        check(len(set(views))==len(views)==4,"Reserved count")
        row=evaluate(scene,stages[scene],views,out,exe)
        results.append(row)
        print(scene,row["global_psnr"],row["ssim"],row["local_mae"],row["gates"],flush=True)
    pin(file,seal)
    check(monotonic()-start<240 and sum(f.stat().st_size for f in out.iterdir())<128<<20,"Pilot limit")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),rc=RC_PIN,pack=p.PACK_SHA,
              pilot=REPORT,geometry=SEAL,seal=seal,renderer=digest(exe),results=results,
              disposition="CONTINUE" if all(r["accepted"] for r in results) else "REJECT",
              dev_reads=0,final_reads=0,raw_reads=0,prepared_reads=8,elapsed=monotonic()-start,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              scope="Reserved training cameras reused after 613. Shared calibration and RC1 saw all cameras."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)


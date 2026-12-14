"""CPU-only 640 asset selection. No photo access, no live sidecars.
Retrospective choice on the same training-only diagnostics, not a new validation set.
"""
from pathlib import Path
import argparse
import os
import numpy as np

import variants as v
from variants import fit, check, digest, verified
from transfer import PACK_SHA

ROOT=fit.DATA/"phase569-replay-640-20261214-222900"
PIN="82c1e96dd9e376a5f7139944874d3e8dafe9ec1f4d30c412c5f152c720a4cb22"
PINS={
    "room":("217cb12b531b0afda7766a7a6c255783aed4290b69cabb3f893f80d0d53e9eb2",
            "018849792ea7dce61270e6aeeba9f2ab615a1d4743458d06f06426a213142c03"),
    "kitchen":("2f069bcca04dcf6ac006ebb10943addbcb9109765efa3da77ab0dbd73f7d4f68",
               "cbefc4b922b5111ff1904022f18d665e4e674d69b31a42d5e9644b1209e8e748")
}


def paired(chosen,reference):
    a,b=[np.array([[row[k] for k in ("mse","ssim","edge_mse")] for row in table])
         for table in (chosen,reference)]
    gains=10*np.log10(b[:,0]/a[:,0])
    wins=int((gains>0).sum())
    pooled=float(10*np.log10(b[:,0].mean()/a[:,0].mean()))
    ssim=float((a[:,1]-b[:,1]).mean())
    edge=float(np.sqrt(a[:,2].mean()/b[:,2].mean()))
    return dict(gain_db=pooled,wins=wins,ssim_change=ssim,edge_ratio=edge,
                paired_db=gains.tolist(),paired_ssim=(a[:,1]-b[:,1]).tolist(),
                accepted=pooled>=.1 and wins>=30 and ssim>=0 and edge<=1.01)


def select(out,scene,parent):
    report,prior=PINS[scene]
    source=fit.DATA/("phase571-combine-20261214-223125-"+scene)
    cur=verified(source/"report.json",report)
    old=verified(fit.DATA/("phase571-transfer-20261214-222930-"+scene)/"report.json",prior)
    check(cur["parent"]==PIN and cur["pack"]==old["pack"]==PACK_SHA and
          old["scoring"]["accepted"] and not cur["scoring"]["accepted"],"Candidate decision")
    for r in (old,cur):
        check(r["scene"]==scene and r["status"]=="PASS" and r["target_size"]==[1024,576] and
              r["top"]==cur["top"] and r["raw_reads"]==r["dev_reads"]==r["final_reads"]==0
              and [x["camera"] for x in r["scoring"]["rows"]]==v.HELD.tolist(),"Sample mismatch")
    entry,=[x for x in parent["scenes"] if x["scene"]==scene]
    binary=ROOT/(scene+".bin")
    cameras=ROOT/(scene+".json")
    check(digest(binary)==cur["model"]==entry["binary"] and digest(cameras)==entry["cameras"],
          "Parent model")
    points=np.fromfile(binary,"<f4").reshape(350000,16)
    key="control" if scene=="room" else "base"
    chosen=[x["models"][key] for x in cur["scoring"]["rows"]]
    comparisons={}
    for name,source_report,kind in (
            ("765",old,"base"),("765_direction",old,"candidate"),("640",cur,"base"),
            ("640_constant",cur,"control"),("640_direction",cur,"candidate")):
        comparisons[name]=paired(chosen,[x["models"][kind] for x in source_report["scoring"]["rows"]])
    check(comparisons["765"]["accepted"] and comparisons["765_direction"]["accepted"]
          and (scene=="kitchen" or comparisons["640"]["accepted"]),"Selection did not qualify")
    result=points.copy()
    side=None
    if scene=="room":
        side=cur["control"]["sha256"]
        file=source/"control.f32"
        check(digest(file)==side,"Constant coefficients changed")
        delta=np.fromfile(file,"<f4").reshape(350000,4,3)
        check(np.isfinite(delta).all() and not delta[:,1:].any(),"Nonconstant")
        # Match tint() exactly: float64 addition followed by float32 storage.
        result[:,4:7]=np.clip(points[:,4:7].astype(float)+np.clip(delta[:,0].astype(float),-.16,.16),0,1)
        check(np.array_equal(result,v.tint(points,delta,np.zeros(3))),"Bake mismatch")
    dest=out/binary.name
    with dest.open("xb") as f:
        result.tofile(f)
    with (out/cameras.name).open("xb") as f:
        f.write(cameras.read_bytes())
    check(np.array_equal(result,np.fromfile(dest,"<f4").reshape(points.shape)) and
          digest(out/cameras.name)==entry["cameras"] and
          bool(digest(dest)==entry["binary"])==(scene=="kitchen"),"Readback")
    return dict(scene=scene,rows=len(points),binary=digest(dest),cameras=entry["cameras"],
                train_targets=255,training_reads=0,raw_reads=0,dev_reads=0,final_reads=0,
                source_model=entry["binary"],baked_dc=side,live_direction=False,
                combined=report,transfer=prior,comparisons=comparisons,
                scores=cur["scoring"]["summary"][key],pixels=[x["pixels"] for x in chosen])


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    out=cli.parse_args().out.resolve()
    out.mkdir(mode=0o700)
    v.budget(out)
    parent=verified(ROOT/"report.json",PIN)
    check(parent["parent"]==v.PIN and parent["pack"]==PACK_SHA and parent["width"]==640
          and parent["status"]=="PASS" and parent["dev_reads"]==parent["final_reads"]==0,"Lineage")
    scenes=[select(out,s,parent) for s in PINS]
    fit.write(out/"report.json",dict(status="PASS",stage="selected",source=digest(Path(__file__)),
              sources=v.sources(),parent=PIN,pack=PACK_SHA,scenes=scenes,raw_reads=0,dev_reads=0,
              final_reads=0,peak_rss=v.budget(out),evaluation=v.HELD.tolist(),
              scope="Retrospective training diagnostics, original and 640 base saw all cameras"))
    print(digest(out/"report.json"),flush=True)

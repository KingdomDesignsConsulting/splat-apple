"""Frozen P571 v0.6 directional sidecars on 1024x576 training crops.
No post-fit on evaluation cameras. The base already used all of them.
"""
import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic
import variants as v
from variants import check, digest, np, fit

PACK=fit.DATA/"phase566-targets-20261214-222327"
PACK_SHA="52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b"
DIRECTION={
    "room":"4fe0a831b8b07e3dcec8c887ac72160eac06f903b5a4249fac874042e01889f2",
    "kitchen":"e6be70de79540254a487bb0de5f44afaf6ae95a1ad2f1cec8700ff7663557572"
}


def grid(scene):
    rec=v.verified(PACK/"report.json",PACK_SHA)["scenes"][scene]
    level=rec["levels"]["1024"]
    w,h=level["size"]
    check((w,h)==(1024,683 if scene=="room" else 768),"Level")
    pose=PACK/(scene+"-1024.npy")
    check(digest(pose)==level["poses"],"Camera hash")
    poses=np.load(pose,allow_pickle=False)
    check(poses.shape==(255,16) and np.isfinite(poses).all(),"Poses")
    rgb=pose.with_suffix(".rgb")
    check(not rgb.is_symlink() and rgb.stat().st_size==255*w*h*3,"RGB shape")
    frames=np.memmap(rgb,dtype="u1",mode="r",shape=(255,h,w,3))
    for i in v.HELD:
        check(hashlib.sha256(frames[i]).hexdigest()==level["frames"][i],"RGB hash")
    # Same optical center and bilinear half-row average as progressive.py.
    offset=(h-576)/2
    poses[:,15]-=offset
    class Crops:
        shape=(255,576,1024,3)
        def __getitem__(self,i):
            check(i in v.HELD,"Not in reserved set")
            j=int(offset)
            return (1-offset+j)*frames[i,j:j+576].astype(float)+(offset-j)*frames[i,j+1:j+577]
    return poses,Crops(),offset


def run(scene,out):
    start=monotonic()
    out.mkdir(mode=0o700)
    v.budget(out)
    src=v.sources()
    parent=fit.DATA/("phase571-direction-20261214-222607-"+scene)
    report=v.verified(parent/"report.json",DIRECTION[scene])
    check(report["stage"]=="direction" and report["baseline"]==v.PIN and
          report["sources"]==src and report["status"]=="PASS" and
          report["evaluation"]==v.HELD.tolist() and report["scoring"]["accepted"],"Direction parent")
    base=v.BASE/(scene+".bin")
    check(digest(base)==report["model"],"Base changed")
    data=np.fromfile(base,"<f4").reshape(v.N,16)
    models={"base":(data,None)}
    for name in ("control","candidate"):
        path=parent/(name+".f32")
        check(digest(path)==report[name]["sha256"],"Sidecar mismatch")
        models[name]=(data,np.fromfile(path,"<f4").reshape(v.N,4,3))
    poses,frames,offset=grid(scene)
    scores=v.score(v.ablate.compile_checked(out),poses,frames,models)
    check(src==v.sources() and "mlx.core" not in v.sys.modules,"Runtime")
    fit.write(out/"report.json",dict(status="PASS",stage="transfer",scene=scene,
              parent=DIRECTION[scene],pack=PACK_SHA,source=digest(Path(__file__)),sources=src,
              evaluation=v.HELD.tolist(),target_size=[1024,576],top=offset,training_frames=51,
              raw_reads=0,dev_reads=0,final_reads=0,peak_rss=v.budget(out),seconds=monotonic()-start,
              scoring=scores,scope=report["scope"]))
    print(scene,scores["summary"],scores["tests"],digest(out/"report.json"),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene",required=True,choices=tuple(DIRECTION))
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    run(args.scene,args.out.resolve())

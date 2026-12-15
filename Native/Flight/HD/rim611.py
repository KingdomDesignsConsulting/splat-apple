"""CPU-only 1080p cutoff ablation. Run from Phases/active with --out NEW."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import resource
import subprocess
import sys
from time import monotonic

BASE=Path("Native/Flight").resolve()
sys.path.insert(0,str(BASE))
if sha256((BASE/"scaling.py").read_bytes()).hexdigest()!="72ef7f853c4c2e1310474a528af341489bf9fa66aa72a1d50f62e38ea4fd4a8f":
    raise ValueError("Scaling source changed")
import scaling as s
from scaling import p,fit,pin,digest,check,np,Image,W,H

OLD = {
    "uniform":("phasehd-uniform-opacity-20261214-225527","8b3d7a43d43d6347bf5a6f2e84ebccc98e7864e5db502abc802f358a8aa0d0d2"),
    "clipped":("phasehd-detail-clipped-20261214-225610","c180f8cfd82dd7799c828dc91348485cc645759d3cdb5a40842d8ea38ce430a1")
}
ARMS = ("uniform","clipped","rim","rim_mass","mass")
PATCH = """
                // Taper only broad visible edges within a 2.5-pixel rim.
                // Width ramps in over half extents of 6..18 pixels.
                if(mode>0) {
                    double strength=std::clamp((std::min(ex,ey)-6.)/12.,0.,1.);
                    double distance=std::min(ex-std::abs(dx),ey-std::abs(dy));
                    double ramp=std::clamp(distance/2.5,0.,1.);
                    double fade=1.-strength*(1.-ramp*ramp*(3.-2.*ramp));
                    if(mode>1) {
                        // Approximate lost area of an axis-aligned constant-density box.
                        double boost=mode==3 ? .18 : 1.25*(1./ex+1./ey);
                        alpha=std::min(.99,alpha*(1.+strength*boost*(1.-alpha)));
                    }
                    alpha*=fade;
                }
"""


def build(out):
    s.build(out)
    text=(out/"audit.cpp").read_text()
    for a,b in [
        ("if (argc != 3)", "if (argc != 4)"),
        ("    const int w", "    int mode=std::atoi(argv[3]); if(mode<0 || mode>3) return 10;\n    const int w"),
        ("const double alpha", "double alpha"),
        ("                const int pixel",PATCH+"                const int pixel"),
    ]:
        check(text.count(a)==1,"Compositor mismatch")
        text=text.replace(a,b)
    src=out/"smooth.cpp"
    src.write_text(text)
    exe=out/"smooth"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",src,"-o",exe],
                   timeout=60,check=True)
    return exe


def aligned(image):
    # Count strong, straight horizontal / vertical transitions. Includes genuine
    # edges as well as box seams. Report as a proxy, not a segmentation mask.
    y=np.asarray(image,dtype=np.float32) @ np.array([.2126,.7152,.0722],np.float32)
    out=[]
    for z in (y,y.T):
        d=np.diff(z,axis=0)
        strong=np.abs(d)>8
        same=(np.signbit(d[:,1:])==np.signbit(d[:,:-1]))
        chain=strong.copy()
        for k in (1,2,4,8):
            chain[:,k:] &= chain[:,:-k] & same[:,:z.shape[1]-k]
            chain[:,:k]=False
        out.append(int(chain.sum()))
    return out


def render(exe,arm,info):
    packet,area,scale=info
    mode={"uniform":0,"clipped":0,"rim":1,"rim_mass":2,"mass":3}[arm]
    proc=subprocess.run([exe,str(W),str(H),str(mode)],input=packet.astype("<f8").tobytes(),
                        timeout=60,capture_output=True,check=True)
    boxes=int(proc.stderr)
    check(0<boxes<=area<=48_000_000 and len(proc.stdout)==W*H*7,"Area")
    alpha=np.frombuffer(proc.stdout,"<f4",offset=W*H*3)
    check(np.isfinite(alpha).all() and alpha.min()>=0 and alpha.max()<=1,"Coverage")
    rgb=Image.frombytes("RGB",(W,H),proc.stdout[:3*W*H])
    return rgb,dict(area=area,scale=scale,boxes=boxes,visible=len(packet),
                    coverage=float(alpha.mean()),holes=float(np.mean(alpha==0)),half=float(np.mean(alpha>=.5)),
                    long_edges=aligned(rgb))


def evaluate(entry,out,exe,old):
    scene=entry["scene"]
    file=s.RC/(scene+".bin")
    pin(file,entry["binary"])
    pin(s.RC/(scene+".json"),entry["cameras"])
    model=np.fromfile(file,"<f4").reshape(-1,16)
    p.validate(model)
    poses=np.array(json.loads((s.RC/(scene+".json")).read_bytes())["poses"])
    grid=p.inputs(scene,1024)
    records=[]
    for i in s.ref.INPUTS[scene][3]:
        pose,target=p.target(grid,i)
        check(np.array_equal(poses[i,:12],pose[:12]),"Calibration mismatch")
        cam=pose.copy()
        cam[12:14]*=W/1024
        cam[14:]=(cam[14:]+.5-[512,len(target)/2])*(W/1024)+[W/2-.5,H/2-.5]
        projection=s.projected(model,cam)
        packets={key:s.allocate(key,*projection) for key in OLD}
        for arm in ARMS:
            packet=packets["uniform" if arm=="uniform" else "clipped"]
            rgb,proof=render(exe,arm,packet)
            score=s.score(rgb,target)
            file=out/f"{scene}-{i}-{arm}.png"
            with file.open("xb") as stream:
                rgb.save(stream,format="PNG",compress_level=1)
            code=digest(file)
            if arm in OLD:
                prev,=[v for v in old[arm] if (v["scene"],v["view"],v["variant"])==(scene,i,arm)]
                check(prev["scores"][0]==score and prev["png"]==code and
                      prev["area_bound"]==proof["area"] and prev["actual_boxes"]==proof["boxes"],
                      "Historical baseline changed")
            rec=dict(scene=scene,view=i,arm=arm,png=code,**proof,**score)
            records.append(rec)
            print(scene,i,arm,*[round(rec[k],6) for k in ("psnr","ssim","edge","coverage","holes")],
                  sum(rec["long_edges"]),flush=True)
        s.budget(out)
    return records


def main(out):
    os.umask(0o077)
    out.mkdir(mode=0o700)
    s.budget(out)
    start=monotonic()
    pin(s.RC/"report.json",s.RC_PIN)
    pin(p.PACK/"report.json",p.PACK_SHA)
    pin(Path(p.__file__),s.PROG)
    for name,value in p.SOURCES.items():
        pin(BASE/name,value)
    rc=json.loads((s.RC/"report.json").read_bytes())
    check(rc["status"]=="PASS" and rc["pack"]==p.PACK_SHA,"Lineage")
    old={}
    for key,(folder,expected) in OLD.items():
        file=fit.DATA/folder/"report.json"
        pin(file,expected)
        old[key]=json.loads(file.read_bytes())["records"]
    exe=build(out)
    rows=[]
    for entry in rc["scenes"]:
        rows.extend(evaluate(entry,out,exe,old))
    check(len(rows)==20 and sum(f.stat().st_size for f in out.iterdir())<192<<20,"Output cap")
    s.budget(out)
    fit.write(out/"report.json",dict(status="PASS",scope="CPU 1080p, four training cameras, centered 1024x576 grid",
              rc=s.RC_PIN,pack=p.PACK_SHA,raw_reads=0,dev_reads=0,final_reads=0,training_reads=4,
              script=digest(Path(__file__)),source=digest(out/"smooth.cpp"),binary=digest(exe),previous=OLD,
              time=monotonic()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,records=rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args().out)

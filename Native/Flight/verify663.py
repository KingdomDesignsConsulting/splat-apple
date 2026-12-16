"""Native 4K matched edge-width gate, no edits to the original sequence."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic
import edge661 as e
from edge661 import check,digest,cv,np,save


BASE="177b868f5a2e4eabbdc66c81d48322c212bad366c679a9b385e18016acb50f14"
MEASURE="55377a0ac93a9d6bc6e58a71dc5c7bfb5a01bbd3a226a4e4330403b2e284b7ba"
PROXY="872fe7b9796eb9efacfcd7c0848f5c683cf5c2ef71a3794a7f623ad0499c2e7f"
EXTRACT="9a5531cae0e6226250109784e87b4ab97b848028899f02aca35c008408998dfb"


def read(folder,pin):
    f=folder/"report.json"
    check(digest(f)==pin,"Receipt identity")
    r=json.loads(f.read_bytes())
    check(r["status"]=="PASS" and r["video"]==e.VIDEO,"Training-only receipt")
    return r


def run(a):
    t=monotonic()
    os.umask(0o077)
    check(digest(Path(e.__file__))==MEASURE,"Edge protocol")
    baseline=read(a.baseline,BASE)
    native=read(a.native,a.native_pin)
    proxy=read(a.proxy,native["selection"])
    check(baseline["script"]==MEASURE and proxy["script"]==PROXY and proxy["baseline"]==BASE and
          native["source"]==EXTRACT and native["bridge"]==proxy["bridge"] and not native["sharpening"]
          and native["evaluation_reads"]==0 and native["size"]==[3840,2160],"Lineage")
    check(cv.__version__==baseline["opencv"] and np.__version__==baseline["numpy"],"Runtime")
    check(e.synthetic()==baseline["synthetic"],"Edge calibration")
    old={x["name"]:x for x in baseline["photos"]}
    check(len(old)==286 and [v["source_frame"]//20 for v in old.values()]==list(range(286)),"Original slots")
    inputs=native["photos"]
    check(len(inputs)==len(set(v["name"] for v in inputs)) and
          sorted((a.native/"images").iterdir())==sorted(a.native/"images"/v["name"] for v in inputs),
          "Candidate files")
    a.out.mkdir(mode=0o700)
    accepted={}
    rows=[]
    for proposed,v in zip(proxy["proposals"],inputs,strict=True):
        name=v["name"]
        check(name in old and Path(name).name==name and v==dict(proposed,sha256=v["sha256"]),"Proposal")
        o=old[name]
        check(o["source_frame"]==v["original_frame"] and o["source_frame"]!=v["source_frame"] and
              v["original_frame"]//20==v["source_frame"]//20 and v["width"]<=.90*v["old_width"],"Proxy")
        file=a.native/"images"/name
        check(not file.is_symlink() and digest(file)==v["sha256"],"Candidate bytes")
        measured=e.measure(cv.imread(str(file),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION))
        new=dict(name=name,sha256=v["sha256"],source_frame=v["source_frame"],**measured)
        ok=measured["grade"]!="ungraded" and o["grade"]!="ungraded"
        gain=1-new["median_px"]/o["median_px"] if ok else None
        keep=ok and new["median_px"]<=.9*o["median_px"]
        if keep:
            accepted[name]=new
        rows.append(dict(name=name,original_frame=o["source_frame"],source_frame=v["source_frame"],
                    original_sha256=o["sha256"],sha256=new["sha256"],original_px=o["median_px"],
                    new_px=new["median_px"],original_grade=o["grade"],grade=new["grade"],
                    improvement_fraction=gain,approved=keep,diagnostics=measured))
    chosen=[accepted.get(k,r) for k,r in old.items()]
    check(len(set(row["sha256"] for row in chosen))==286,"Duplicate photos")
    approved=[r for r in rows if r["approved"]]
    gains=[r["improvement_fraction"] for r in approved]
    metrics=dict(original=e.summary(list(old.values())),proposed=len(rows),accepted=len(approved),
                 insufficient=sum(r["improvement_fraction"] is None for r in rows),
                 improved=sum((r["improvement_fraction"] or 0)>0 for r in rows),
                 median_accepted_gain=float(np.median(gains)) if gains else None,
                 selected=e.summary(chosen),replacements=e.summary(list(accepted.values())))
    report=dict(status="PASS",script=digest(Path(__file__)),measure=MEASURE,
                video=e.VIDEO,native=a.native_pin,selection=native["selection"],baseline=BASE,
                evaluation_reads=0,metrics=metrics,approved=approved,approved_names=list(accepted),
                photos=chosen,sharp_names=[r["name"] for r in chosen if r["grade"]=="sharp"],
                candidates=rows,elapsed=monotonic()-t)
    save(a.out/"report.json",report)
    print(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("baseline","native","proxy","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--native-pin",required=True)
    run(p.parse_args())

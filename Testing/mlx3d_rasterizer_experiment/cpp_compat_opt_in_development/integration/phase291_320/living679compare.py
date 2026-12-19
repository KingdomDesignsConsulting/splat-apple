"""Compare exact closed full-world and prior bridge localization metadata."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import statistics
import os
PINS={
    "phase672-bridge-localize-20261217-115918":"cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b",
    "phase678-full-localize-20261219-113629":"f01105e881817f65697b6f2a56502594abc1da1c169919781eabeb8019f1bba7",
    "phase672-bridge-validate-20261217-115824":"a9204f93fedae5cf978e19bc4b7cbdf93017f6e0ad909c5fd2a575400727a616",
    "phase677-full-control-20261219-113504":"6041cec2c6623a2af923a3c1083dace43bc40c0d797e4dbb92e3b382ba97f1e4",
    "phase670-score-20261217-104215":"7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05",
}
def read(root,name):
    b=(root/name/"report.json").read_bytes()
    if sha256(b).hexdigest()!=PINS[name]: raise ValueError("Receipt drift")
    return json.loads(b)
def statistics_for(t):
    hs=[h["quality"] for h in t["selection"]["hypotheses"]]
    return {"max_pairs":max(h.get("matches",0) for h in hs),
            "max_inliers":max(h.get("inliers",0) for h in hs)}
def main(a):
    os.umask(0o077)
    old,new,tc,tn,score=(read(a.root,n) for n in PINS)
    if new["accepted"]!=old["accepted"] or len(new["accepted"])!=4 or new["rejected"]!=old["rejected"]:
        raise ValueError("Exact sealed population altered")
    original={t["name"]:statistics_for(t) for t in old["attempts"]}
    rows=[]
    for t in new["attempts"]:
        n=t["name"]
        rows.append({"target":n,"bridge":original[n],"full":statistics_for(t),
                     "max_extra_candidates":max(t["votes"]["additional_candidates"])})
    if len(rows)!=20 or {t["target"] for t in rows}!=set(original): raise ValueError("Incomplete outcomes")
    stats={}
    for key in ("max_pairs","max_inliers"):
        old_values=[r["bridge"][key] for r in rows]
        new_values=[r["full"][key] for r in rows]
        stats[key]=dict(increased=sum(n>o for n,o in zip(new_values,old_values,strict=True)),
                        decreased=sum(n<o for n,o in zip(new_values,old_values,strict=True)),
                        equal=sum(n==o for n,o in zip(new_values,old_values,strict=True)),
                        prior_max=max(old_values),new_max=max(new_values),
                        prior_median=statistics.median(old_values),new_median=statistics.median(new_values))
    if score["status"]!="PASS" or score["tested"]!=4: raise ValueError("Preserved score discrepancy")
    a.out.mkdir(mode=0o700)
    details=a.out/"targets.json"
    with details.open("x") as f: json.dump(rows,f,sort_keys=True,indent=2); f.write("\n")
    output=dict(status="PASS",phase=679,source=sha256(Path(__file__).read_bytes()).hexdigest(),
                inputs=PINS,baseline=4,compared=20,coverage_gain=0,stats=stats,
                prior_pairs_floor=sum(r["bridge"]["max_pairs"]>=50 for r in rows),
                full_pairs_floor=sum(r["full"]["max_pairs"]>=50 for r in rows),
                full_inlier_floor=sum(r["full"]["max_inliers"]>=50 for r in rows),
                positive_extra_targets=sum(r["max_extra_candidates"]>0 for r in rows),
                known_control_prior=len(tc["accepted"]),known_control_full=len(tn["accepted"]),
                new_world_inliers=tn["accepted"][-1]["new_point_inliers"],score_preserved=True,
                details=sha256(details.read_bytes()).hexdigest(),training_use=False,gpu=False,test_pixel_reads=0)
    with (a.out/"report.json").open("x") as f: json.dump(output,f,sort_keys=True,indent=2); f.write("\n")
    print(json.dumps(output))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())

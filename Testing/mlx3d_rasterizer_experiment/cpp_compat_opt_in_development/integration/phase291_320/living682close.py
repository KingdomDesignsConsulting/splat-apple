"""Close the full-world localization campaign without reopening heldout pixels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess

PINS={
    "phase674-audit-20261219-113109":"b93ca2b8611f90628d00c71162c9bc6477f32ce491bdbd3cd42e6cfd2f522ae6",
    "phase675-atlas-20261219-113240":"84cdd44af385916ffb134e8394d9088b5e0824c8fac5fbf256d4bdf31dea637a",
    "phase677-full-control-20261219-113504":"6041cec2c6623a2af923a3c1083dace43bc40c0d797e4dbb92e3b382ba97f1e4",
    "phase678-full-localize-20261219-113629":"f01105e881817f65697b6f2a56502594abc1da1c169919781eabeb8019f1bba7",
    "phase679-compare-20261219-113802":"448f7cb88e09b109f8b749f4b3a9627df918cb52e33a188320fc53ab712ea902",
    "phase681-point-control-20261219-113957":"de39e09df28cbf93012241671ffff4bc8e24bdf93a1f59e1fb684ee0791c3957",
    "phase672-bridge-localize-20261217-115918":"cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b",
    "phase670-score-20261217-104215":"7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05",
    "phase662-mapbridge-20261216-035216":"ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14",
    "phase665-living-20261216-041506":"cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207",
}
def digest(p):
    with p.open("rb") as f:
        return sha256(f.read()).hexdigest()
def need(cond,message):
    if not cond: raise ValueError(message)
def main(a):
    os.umask(0o077)
    receipts=[]
    for name,pin in PINS.items():
        path=a.root/name/"report.json"
        need(digest(path)==pin,"Pinned receipt drift")
        r=json.loads(path.read_bytes())
        need(r["status"]=="PASS","Receipt did not close")
        receipts.append(r)
    diagnosis,atlas,train,held,comparison,point,prior,score,world,fit=receipts
    need(len(held["accepted"])==4 and held["accepted"]==prior["accepted"] and
         held["rejected"]==prior["rejected"] and score["tested"]==4,"Preserve paired evaluation")
    need(train["approved"] and len(train["accepted"])==10 and train["new_point_gain"]==1 and
         not point["approved"] and point["accepted"]==train["accepted"] and not point["new_point_gain"]
         and point["evaluation"] is None and train["evaluation"] is None,"Control gate")
    model=a.root/"phase662-mapbridge-20261216-035216"
    need({p.name:digest(p) for p in (model/"models"/"0").iterdir() if p.is_file()}==world["files"]
         and {p.name:digest(p) for p in (model/"originals").iterdir() if p.is_file()}==world["trim_files"],"World immutability")
    index=a.root/"phase675-atlas-20261219-113240"/"index.json"
    need(digest(index)==atlas["index"],"Additional atlas immutability")
    model_root=a.root/"phase665-living-20261216-041506"
    need(digest(model_root/"living-room.bin")==fit["output"] and digest(model_root/"seed.bin")==fit["seed"]
         and digest(model_root/"cameras.json")==fit["cameras"],"Appearance assets drifted")
    need(digest(a.build/"Library"/"living-room.bin")==fit["output"] and
         digest(a.build/"Library"/"living-room.json")==fit["cameras"],"Installed scene drifted")
    subprocess.run(["/usr/bin/codesign","--verify","--deep","--strict",str(a.build/"Splat Apple.app")],
                   check=True,capture_output=True,timeout=30)
    stats=[]
    for row in point["attempts"]:
        qualities=[h["quality"] for h in row["selection"]["hypotheses"]]
        stats.append(dict(max_candidates=max(q.get("matches",0) for q in qualities),
                          max_inliers=max(q.get("inliers",0) for q in qualities)))
    output=dict(status="PASS",phase=682,source=digest(Path(__file__)),receipts=PINS,
                original_world_points=atlas["retained_points"],additional_world_points=atlas["additional_points"],
                qualified_full_controls=len(train["accepted"]),point_control_attempts=len(stats),
                point_control_results=stats,point_qualification="HOLD",heldout_accepted=4,
                heldout_remaining=20,world_unchanged=True,appearance_unchanged=True,signed_preview_verified=True,
                prior_scores_retained=True,heldout_pixel_reads=0,new_renders=0,gpu=False,training_use=False)
    a.out.mkdir(mode=0o700)
    with (a.out/"report.json").open("x") as f: json.dump(output,f,sort_keys=True,indent=2);f.write("\n")
    print(json.dumps(output))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","build","out"): parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())

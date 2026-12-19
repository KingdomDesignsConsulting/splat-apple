"""Audit closed Living Room qualification receipts without reading image data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import statistics

PINS = {
    "phase672-bridge-localize-20261217-115918": "cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b",
    "phase671-resume-localize-20261217-111458": "d5681b8e71ae28d679a7328605b822c86a546514c5cb525b6181a7b7abf3b6e2",
    "phase673-fusion-control-20261217-120446": "d16e7923c343b86d33469343bf9c695512aed4c1f60f1586bdffec2845a6380f",
}
def read(root,name):
    data=(root/name/"report.json").read_bytes()
    if sha256(data).hexdigest()!=PINS[name]: raise ValueError("Receipt changed")
    row=json.loads(data)
    if row["status"]!="PASS" or row["gpu"] or row["training_use"]: raise ValueError("Scope changed")
    return row

def main(a):
    os.umask(0o077)
    bridge,temporal,fusion=(read(a.root,n) for n in PINS)
    if bridge["accepted"]!=temporal["accepted"] or len(bridge["accepted"])!=4: raise ValueError("Baseline drift")
    missing={q["name"] for q in bridge["rejected"]}
    if missing!={q["target"] for q in temporal["trials"]} or missing!={q["name"] for q in bridge["attempts"]}: raise ValueError("Incomplete partition")
    candidates=[]; inliers=[]
    for t in bridge["attempts"]:
        hs=[h["quality"] for h in t["selection"]["hypotheses"]]
        candidates.append(max(h.get("matches",0) for h in hs))
        inliers.append(max(h.get("inliers",0) for h in hs))
    anchors=0; anchored_targets=0; survivors=[]
    for t in temporal["trials"]:
        variants=[v for r in t["attempts"] for v in r["variants"] if "anchor" in v]
        anchors+=len(variants)
        anchored_targets+=bool(variants)
        survivors.extend(v["quality"].get("inliers",v["quality"]["matches"]) for v in variants)
    rejected=[r for r in fusion["trials"] if not r["passed"]]
    if fusion["evaluation"] is not None or fusion["accepted"]!=7 or fusion["complementary"]!=0: raise ValueError("Training gate changed")
    output=dict(status="PASS",phase=674,scope="closed metadata only",source=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=PINS,baseline_accepted=4,rejected=20,below_candidate_floor=sum(v<50 for v in candidates),
        below_inlier_floor=sum(v<50 for v in inliers),maximum_candidates=max(candidates),maximum_inliers=max(inliers),
        median_candidate_count=statistics.median(candidates),median_max_inliers=statistics.median(inliers),
        temporal_anchors=anchors,temporal_anchored_targets=anchored_targets,
        temporal_failed_support_sorted=sorted(survivors),
        fusion_train_rejected=len(rejected),fusion_train_unanchored=sum(not any("anchor" in s for s in r["attempts"]) for r in rejected),
        fusion_approved=fusion["approved"],test_pixel_reads=0,gpu=False,training_use=False)
    a.out.mkdir(mode=0o700)
    with (a.out/"report.json").open("x") as f: json.dump(output,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps(output))
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())

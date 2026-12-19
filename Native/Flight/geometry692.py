"""Independently reconcile the completed full-world localization campaign and its gates."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median


PINS={
    "initial":"phase668-validate-20261216-232744,45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df",
    "bridge":"phase672-bridge-localize-20261217-115918,cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b",
    "baseline":"phase670-independent-localized-20261217-103848,3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0",
    "seal":"phase658-evaluation-20261216-024417,afa5339c36c6f56357a4d2f6ab9ea1f72b2e7b8b356a479e96b705c117193be7",
    "score":"phase670-score-20261217-104215,7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05",
    "audit":"phase674-audit-20261219-113109,b93ca2b8611f90628d00c71162c9bc6477f32ce491bdbd3cd42e6cfd2f522ae6",
    "atlas":"phase675-atlas-20261219-113240,84cdd44af385916ffb134e8394d9088b5e0824c8fac5fbf256d4bdf31dea637a",
    "full_controls":"phase677-full-control-20261219-113504,6041cec2c6623a2af923a3c1083dace43bc40c0d797e4dbb92e3b382ba97f1e4",
    "full_retest":"phase678-full-localize-20261219-113629,f01105e881817f65697b6f2a56502594abc1da1c169919781eabeb8019f1bba7",
    "comparison":"phase679-compare-20261219-113802,448f7cb88e09b109f8b749f4b3a9627df918cb52e33a188320fc53ab712ea902",
    "point_controls":"phase681-point-control-20261219-113957,de39e09df28cbf93012241671ffff4bc8e24bdf93a1f59e1fb684ee0791c3957",
    "closure":"phase682-close-20261219-114103,7bbb546768aeedf73da9b4cf0cca6c5e023f17622e50af02255875978f639535",
}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file")
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def geometry(q):
    return (q.get("inliers",0)>=50 and q.get("inlier_ratio",0)>=.25 and q.get("p95_error_px",1e99)<=4
            and q.get("occupied_cells",0)>=4 and min(q.get("image_span",[0]))>=.15)


def statistics(attempt):
    return {"max_pairs":max(h["quality"].get("matches",0) for h in attempt["selection"]["hypotheses"]),
            "max_inliers":max(h["quality"].get("inliers",0) for h in attempt["selection"]["hypotheses"])}


def main(a):
    os.umask(0o077)
    data={}; pins={}
    for name, item in PINS.items():
        folder,pin = item.split(",")
        path=a.results/folder/"report.json"
        check(digest(path)==pin,"Archived report drift")
        row=json.loads(path.read_bytes())
        check(row["status"]=="PASS" and not row.get("gpu",False) and not row.get("training_use",False), "Scope drift")
        data[name]=row; pins[name]=pin
    old=data["baseline"]
    fixed=data["seal"]["photos"]
    for label in ("baseline","bridge","full_retest"):
        record=data[label]
        check(record["accepted"]==old["accepted"] and record["rejected"]==old["rejected"], "Heldout partition changed")
        all_rows=record["accepted"]+record["rejected"]
        check(len(all_rows)==len(fixed)==24 and set(x["name"] for x in all_rows)==set(fixed),"Fixed roster")
        check(all(all(x[k]==fixed[x["name"]][k] for k in ("sha256","source_frame")) for x in all_rows),"Fixed sample fingerprints")
    for pose in old["accepted"]:
        check(geometry(pose["quality"]),"Baseline pose gates")
    check(data["score"]["poses"]==pins["baseline"] and data["score"]["tested"]==4,"Archived score lineage")
    first,full,point=(data[k] for k in ("initial","full_controls","point_controls"))
    check(len(first["accepted"])==9 and full["accepted"][:9]==first["accepted"] and len(full["accepted"])==10 and
          point["accepted"]==full["accepted"] and point["rejected"]==full["rejected"],"Control preservation")
    for record in (full,point):
        check(record["evaluation"] is None,"Control opened heldout")
        for row in record["accepted"]:
            q,z=row["quality"],row["sanity"]
            check(geometry(q) and z["passed"] and z["precision"]>=.9 and
                  z["degree_error"]<=2 and z["relative_center_error"]<=.01 and
                  z["precision"]==z["exact_inliers"]/q["inliers"],"Control sanity")
        check(all(r["pose"]==geometry(r["quality"]) for r in record["attempts"]),"Control PnP decisions")
    check(full["approved"] and full["new_point_gain"]==1 and full["accepted"][-1]["new_point_inliers"]==4 and
          not point["approved"] and point["new_point_gain"]==0 and point["minimum_controls"]==11,"Qualification branch")
    earlier={r["name"]:statistics(r) for r in data["bridge"]["attempts"]}
    later={r["name"]:statistics(r) for r in data["full_retest"]["attempts"]}
    check(len(earlier)==len(later)==20 and set(later)==set(earlier) and
          all(not r["pose"] and not geometry(r["quality"]) for r in data["full_retest"]["attempts"]),"Closed holdout geometry")
    stats={}
    for key in ("max_pairs","max_inliers"):
        x=[earlier[n][key] for n in sorted(earlier)]
        y=[later[n][key] for n in sorted(earlier)]
        stats[key]=dict(increased=sum(n>o for o,n in zip(x,y)),decreased=sum(n<o for o,n in zip(x,y)),equal=sum(n==o for o,n in zip(x,y)),
                        prior_max=max(x),new_max=max(y),prior_median=median(x),new_median=median(y))
    check(stats==data["comparison"]["stats"],"Independent comparison arithmetic")
    closure=data["closure"]
    check(closure["heldout_accepted"]==4 and closure["heldout_remaining"]==20 and closure["new_renders"]==0 and
          closure["point_qualification"]=="HOLD" and closure["qualified_full_controls"]==10 and
          closure["prior_scores_retained"] and closure["world_unchanged"],"Campaign closure")
    check(all(pins[k] in closure["receipts"].values() for k in ("atlas","full_controls","full_retest","comparison","point_controls")),"Closure lineage")
    a.out.mkdir(mode=0o700)
    path=a.out/"report.json"
    with path.open("x") as stream:
        json.dump(dict(status="PASS",phase=692,source=digest(Path(__file__)),inputs=pins,stats=stats,
                       known_controls=10,known_point_variant="HOLD",heldout_accepted=4,heldout_rejected=20,
                       prior_score=pins["score"],target_files_opened=0,gpu=False),stream,sort_keys=True,indent=2)
        stream.write("\n")
    print(digest(path))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("results","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())

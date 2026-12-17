"""Replay separately pinned Phase 671 negatives without changing fusion selection."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import living672fusion as fusion
from living672fusion import digest, receipt, require, write_stage

FUSION="368aa04a2becc337a8a914f84325ef073183b907acaa17538dd05b5860c2b1ee"


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage")
    for key in ("prior","staged","checkpoint","evaluation","out","map-sha","validation","validation-sha"):
        parser.add_argument("--"+key,required=True,type=str if key.endswith("-sha") else Path)
    args,_=parser.parse_known_args()
    require(args.stage=="localize" and digest(Path(fusion.__file__))==FUSION,"Exact fusion localize")
    gate=receipt(args.validation,args.validation_sha)
    require(gate["script"]==FUSION and gate["stage"]=="validate" and gate["approved"] and
            gate["accepted"]>=fusion.REQUIRED and gate["complementary"]>=fusion.MIN_COMPLEMENTARY and
            gate["map"]==args.map_sha and gate["evaluation"] is None,"Exact train qualification")
    previous=fusion.resume
    short=previous.original.shared.short
    hist=short.previous
    require(digest(Path(short.__file__))==previous.original.shared.SHORT and
            digest(Path(hist.__file__))==short.SOURCE,"Exact independent anchor matcher")
    prior=receipt(args.prior,fusion.PHASE671)
    require(prior["script"]==fusion.RESUME and prior["checkpoint"]==previous.CHECKPOINT and
            prior["evaluation"]==hist.EVAL and prior["map"]==args.map_sha and
            len(prior["accepted"])==4 and len(prior["rejected"])==20,"Complete prior localization")
    ev=receipt(args.evaluation,hist.EVAL)
    previous.cached_inputs(args,ev)
    import localize_phase326_room_dev as api
    require(digest(Path(api.__file__))==hist.LOCAL,"Exact independent PnP")
    frames=sorted({i for row in prior["rejected"] for i in range(max(0,row["source_frame"]-10),
                                                               min(508,row["source_frame"]+10)+1)})
    names=dict(zip(frames,(p.name for p in sorted((args.staged/"tracking-only").glob("Track_*.jpg"))),strict=True))
    banks={"native":args.staged/"anchors.db","clahe":args.staged/"contrast.db"}
    lookup={}
    for variant,p in banks.items():
        with closing(api.open_db(p)) as db:
            lookup[variant]=api.database_records(db)
    trials={row["target"]:row for row in prior["trials"]}
    require(len(trials)==20,"Every target has prior metadata")
    table={}
    for row in prior["rejected"]:
        trial=trials[row["name"]]
        require([r["offset"] for r in trial["attempts"]]==list(previous.original.OFFSETS) and
                not trial.get("anchor_variant"),"Every relevant route was attempted")
        for route in trial["attempts"]:
            frame=row["source_frame"]+route["offset"]
            if frame not in names:
                require(route["reason"]=="outside_native_bounds","Exact bounds across both phases")
                continue
            require([r["method"] for r in route["variants"]]==["native","clahe"],"Complete raw feature variants")
            for record in route["variants"]:
                variant=record["method"]
                n=names[frame] if variant=="native" else Path(names[frame]).stem+".png"
                key=(str(banks[variant].resolve()),lookup[variant][n][0])
                require(key not in table and (record.get("reason") in
                        ("no_direct_anchor","no_direct_anchor_empty_features") or "anchor" in record),
                        "Exact prior independent eligibility")
                table[key]=record
    original=short.direct_anchor
    counts=dict(reused_negative=0,replayed_positive=0)
    seen=set()

    def eligible(np,pc,api,train,camera,refs,queries,qid,pool):
        location=queries.execute("PRAGMA database_list").fetchone()[2]
        key=(str(Path(location).resolve()),qid)
        record=table[key]
        require(key not in seen and len(pool)==250,"Same heldout reference pool")
        seen.add(key)
        if record.get("reason")=="no_direct_anchor":
            counts["reused_negative"]+=1
            return None
        require("anchor" in record,"Paired empty storage handled by exact fusion")
        candidate=original(np,pc,api,train,camera,refs,queries,qid,pool)
        require(candidate is not None and candidate[1]==record["anchor"],"Replay entire prior anchor quality")
        counts["replayed_positive"]+=1
        return candidate

    with patch.object(short,"direct_anchor",eligible):
        runpy.run_path(str(Path(fusion.__file__)),run_name="__main__")
    result=receipt(args.out,digest(args.out/"report.json"))
    require(result["script"]==FUSION and result["validation"]==args.validation_sha and
            result["prior"]==fusion.PHASE671,"Exact fusion result")
    write_stage(args.out/"cache-audit.json",status="PASS",source=digest(Path(__file__)),fusion=FUSION,
                prior=fusion.PHASE671,total_cached_routes=len(table),**counts)


if __name__=="__main__":
    main()

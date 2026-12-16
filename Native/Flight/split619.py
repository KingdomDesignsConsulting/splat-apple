"""P619. Track-supported foreground opacity diagnostic. CPU only."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
from time import monotonic
import coverage618 as h
from coverage618 import c,np,t,m,s,p,fit,pin,digest,check,budget

P617=fit.DATA/"phase617-color-20261216-002337"
HASH617="bb2e6a2f01a8f249aa11ab663f60148b1b5870f5c5213c572363a3961283565f"
PRIOR="196be70266bf7d8dacb1add202d9dd89b05f28c358c4b51fb00b09c1cbf3a51e"
P618=fit.DATA/"phase618-coverage-20261216-011642"
HASH618="87b25f0900fb617a949b9a8f2e20bd800638255a9d81bf53f530f13dc772fc45"
STEP=.0625
LIMIT=4096
SEED=204621


def plan():
    prior=m.read(P617/"report.json",HASH617)
    cases=m.read(P617/"cameras.json",prior["cameras"])
    result={}
    for scene,entry in cases.items():
        fit_ids=entry["train"]
        skip=set(entry["test"]+entry["excluded"])
        path=p.PACK/f"{scene}-1024.npy"
        pin(path,entry["poses"])
        poses=np.load(path,allow_pickle=False)
        reserved=c.spread(poses,s.HELD-skip,12)
        check(len(skip)==16 and skip<=s.HELD and len(set(fit_ids))==16 and
              set(fit_ids)<=set(s.TRAIN) and len(set(reserved))==12 and
              set(reserved)<=s.HELD-skip,"Split")
        result[scene]=dict(train=fit_ids,test=reserved,excluded=sorted(skip),poses=entry["poses"])
    return result


def main(out):
    signal.alarm(180)
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    pin(p.ROOT/"coverage618.py",PRIOR)
    h.verify()
    prior=m.read(P618/"report.json",HASH618)
    check(prior["script"]==PRIOR and prior["status"]=="PASS","Diagnosis")
    cameras=plan()
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),prior=HASH618,
              split=P617.name,source=HASH617,cameras=cameras,
              mask="shell mass >=.25 or transmission >.05 on parent",
              support="Three distinct tracks seen in >=3 fit views each, within 48px, range <=8% median, center within 5% depth",
              treatment=dict(step=STEP,limit=LIMIT,min_views=2,min_gap_mass=.05,
                min_positive_votes=2,positive_pooled_gap=True,positive_pooled_global=True),
              shuffle_seed=SEED,gates=dict(wins=8,delta_psnr=.04,nondecreasing_ssim=True,local_reduction=.03,
                minimum_mask_pixels=128,beat_shuffle_psnr=True,beat_shuffle_local=True),
              prepared_reads=0,raw_reads=0,dev_reads=0,final_reads=0))
    print(cameras)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)


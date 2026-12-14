"""Experimental SIMD-only planner. Run optin.py build or optin.py guard with HD arguments."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import hd
import runner
import simd
from clip import digest, require

PINS={"hd.py":"fbaa92678ac9cf626e82396c32bef24707761df279a681e58c332984398d2284",
      "runner.py":"ea92c89aaad0b0c5933292c4de2dde1250ec84cc70273a3a3f94147fdcd126f5",
      "simd.py":"958b46b5b813e89b87585b4f0c99682bbf428926d1808715569e082c611562a6"}
EXPECTED="7b06a3c3c242f769e79dddcd167877664bef56db875d38eea1c285ae3288fe78"
baseline=hd.sources
inventory=runner.inventory


def sources():
    require({name:digest(HERE/name) for name in PINS}==PINS,"Planner generator changed")
    result=baseline()
    result["Engine.swift"]=simd.optimize(result["Engine.swift"])
    require(sha256(result["Engine.swift"].encode()).hexdigest()==EXPECTED,"Wrong engine")
    return result


def evidence(root):
    return dict(name="simd-only",inputs=PINS,engine=EXPECTED,wrapper=digest(Path(__file__)),
                package=digest(root/"receipt.json"))


def bound(args):
    proof=inventory(args)
    record=evidence(args.package)
    path=args.package/"optin.json"
    require(json.loads(path.read_bytes())==record and proof["package"]==record["package"],"Opt-in identity")
    proof.update(optin=digest(path),variant=record)
    return proof


if __name__=="__main__":
    os.umask(0o077)
    mode=sys.argv.pop(1)
    with patch.object(hd,"sources",sources):
        if mode=="build":
            p=argparse.ArgumentParser()
            for name in ("report","preparation","out"):
                p.add_argument("--"+name,type=Path,required=True)
            a=p.parse_args()
            hd.package(a.report.resolve(strict=True),a.preparation.resolve(strict=True),a.out.absolute())
            path=a.out/"optin.json"
            with path.open("x") as out:
                json.dump(evidence(a.out),out,sort_keys=True,indent=2)
            print(digest(path))
        elif mode=="guard":
            with patch.object(runner,"inventory",bound):
                runner.main()
        else:
            raise ValueError("Use build or guard")

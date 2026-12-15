"""Experimental Clipped-only planner. Run clipped_only.py build or clipped_only.py guard with HD arguments."""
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
import clipped
from clip import digest, require

PINS={"hd.py":"fbaa92678ac9cf626e82396c32bef24707761df279a681e58c332984398d2284",
      "runner.py":"ea92c89aaad0b0c5933292c4de2dde1250ec84cc70273a3a3f94147fdcd126f5",
      "clipped.py":"b66d962094c88a82c27debdef8af039c6b4d859abd61a4628af418c292c0e2ef"}
EXPECTED="8536415b0f57470282b528f20c9f63a33fb09073e3ec4e17f285dcad7320625d"
baseline=hd.sources
inventory=runner.inventory


def sources():
    require({name:digest(HERE/name) for name in PINS}==PINS,"Planner generator changed")
    result=baseline()
    result["Engine.swift"]=clipped.optimize(result["Engine.swift"])
    require(sha256(result["Engine.swift"].encode()).hexdigest()==EXPECTED,"Wrong engine")
    return result


def evidence(root):
    return dict(name="clipped-only",inputs=PINS,engine=EXPECTED,wrapper=digest(Path(__file__)),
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

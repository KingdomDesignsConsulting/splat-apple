"""Matched Phase 656 candidate and control from signed viewport-aware planner sources."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clipped_only as base
from clipped_only import hd, runner, digest, require

PARENT = hd.PIN
REPORT = "43175d0e80ba9873b8baaaa9d30d2604c1415077fa27260f77d18edb4413c43f"
FIT = "489d5579ba58b75bad2b4a358da64280a9eb54eb67f1de07ce21f620eb4cf401"
MODEL = "0751e3a2fc216a0512310656560d990e0c6604a5dbfd8136f29fae4ff01f0ba4"
ANCHORS = [90,49,46,51,53,55]
LIBRARY = {
    "room.bin":"57c20720939d72870155e97ea4d80d0f8b8474312d367a3dbebf4a11168f5d6c",
    "room.json":"2405415aa9274f1e7226bb374a83ca4b48544f56bb3856cf2f010a2e263e6678",
    "kitchen.bin":"96fc09144ec0dbad10326d4b183ab5a0cb861d046f9e9f1f36e6805ab9210c06",
    "kitchen.json":"cbfd073016ca963924911f24059eab66a0f98c8890b2d9fbada03b7602672f52"
}


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()


def sources():
    require(digest(HERE/"clipped_only.py")=="1be2a3e7a798ee22b9556e817da2d7e0e590d980372ebfa03ce54d7819b991cd",
            "Unexpected generator")
    data = base.sources()
    bench = data["Bench.swift"]
    require(sha256(bench.encode()).hexdigest()=="f8f03f308bd79f724b7da0bc4ecf07e42e94c478b760b7d7ff915b1a21633e75",
            "Benchmark drift")
    data["Bench.swift"] = hd.sub(bench,"[90,49]",json.dumps(ANCHORS,separators=(",",":")))
    return data


def report(arm, library):
    return dict(status="PASS",phase=656,arm=arm,parent=PARENT,pack=hd.build.PACK,
                model_source=REPORT if arm=="fit" else PARENT,raw_reads=0,dev_reads=0,final_reads=0,
                prepared_reads_655=19 if arm=="fit" else 0,
                scenes=[dict(scene=s,rows=350000,train_targets=255,binary=library[s+".bin"],
                             cameras=library[s+".json"],raw_reads=0,dev_reads=0,final_reads=0)
                        for s in ("room","kitchen")])


def prepare(a, arm, library):
    parent, layer = a.parent, a.layer
    require(hd.check.verified(parent,PARENT)==LIBRARY,"Parent inputs")
    require(digest(layer/"report.json")==REPORT and digest(layer/"fit.json")==FIT and
            digest(layer/"fit.bin")==MODEL,"Fit provenance")
    results = json.loads((layer/"report.json").read_bytes())
    fit = json.loads((layer/"fit.json").read_bytes())
    require(results["status"]=="PASS" and results["disposition"]=="CONTINUE" and
            results["fit"]==FIT and fit["binaries"]["fit"]==MODEL and results["rc"]==PARENT and
            results["pack"]==hd.build.PACK and all(results["gates"].values()) and
            results["prepared_reads"]==19 and results["raw_reads"]==results["dev_reads"]==results["final_reads"]==0,
            "Training scope")
    x = (parent.parent/"kitchen.bin").read_bytes()
    y = (layer/"fit.bin").read_bytes()
    require(len(x)==len(y)==350000*64 and
            all(x[i::64]==y[i::64] for i in range(64) if not 28<=i<32) and
            sum(x[i:i+4]!=y[i:i+4] for i in range(28,len(x),64))==1511,"Only opacity may differ")
    root = a.out.absolute()
    root.mkdir(mode=0o700)
    for name,pin in library.items():
        src = layer/"fit.bin" if name=="kitchen.bin" and arm=="fit" else parent.parent/name
        shutil.copyfile(src,root/name)
        require(digest(root/name)==pin,"Copy mismatch")
    (root/"report.json").write_bytes(encode(report(arm,library)))
    hd.package(root/"report.json",a.preparation,root/"package")
    path = root/"package"/"layer656.json"
    path.write_bytes(encode(evidence(root/"package",arm)))
    print(arm,digest(path))


def evidence(root,arm):
    return dict(phase=656,arm=arm,parent=PARENT,report655=REPORT,fit655=FIT,engine=base.EXPECTED,
                anchors=ANCHORS,wrapper=digest(Path(__file__)),package=digest(root/"receipt.json"))


def main():
    os.umask(0o077)
    mode,arm=sys.argv[1:3]
    del sys.argv[1:3]
    require(arm in ("parent","fit"),"Unknown arm")
    library = dict(LIBRARY)
    if arm=="fit":
        library["kitchen.bin"]=MODEL
    pin = sha256(encode(report(arm,library))).hexdigest()
    pins = sha256(hd.check.pin_source(library)).hexdigest()

    def bound(args):
        root = args.package
        item = base.inventory(args)
        path = root/"layer656.json"
        record = evidence(root,arm)
        require(path.read_bytes()==encode(record) and digest(root.parent/"report.json")==pin and
                item["package"]==record["package"] and
                all(item["files"]["Library/"+name]==h for name,h in library.items()),"Arm changed")
        item.update(variant=record,optin=digest(path))
        return item

    with patch.object(hd,"PIN",pin), patch.object(hd,"PINS",pins), patch.object(hd,"sources",sources), \
            patch.dict(runner.g.ANCHORS,{"kitchen":ANCHORS}),patch.object(runner,"inventory",bound):
        if mode=="guard":
            runner.main()
        elif mode=="build":
            p=argparse.ArgumentParser()
            for key in ("parent","layer","out","preparation"):
                p.add_argument("--"+key,type=Path,required=True)
            prepare(p.parse_args(),arm,library)
        else:
            raise ValueError("Use build or guard")


if __name__=="__main__":
    main()

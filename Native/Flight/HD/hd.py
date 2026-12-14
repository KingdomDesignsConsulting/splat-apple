"""Build a fresh 0.66(605) package from the pinned scalar RC1 inputs. No GPU calls."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PACING = HERE.parent/"Pacing"
sys.path.insert(0,str(PACING))
import selected
import build
import check
from clip import digest, require, sub, BIN, WIDE

PIN = "e9ed6a5335a8b43dea111ab428e59bf4088e6761eec4b160f34b65aef5ace6f8"
PINS = "7ece2c2a8e6d95335f6b038ea27dcc4e462433be2230c5755f40ede09d2c8e5c"
BASE = {"selected.py":"4c5c1c1eaf789fdfd5a87e0b984fffab7323bbfb849c73d1330e674044103dbc",
        "Probe.swift":"944b1a38013d2c6a896acccb96dc4b53bd1eae12c362e5167d98bce05e639608",
        "Pacing.swift":"78fbb2bb7fb7f21f1381d2e4ed893ae0c61f7fb694ffc8738a4ebca6c5cf2a18",
        "supervise.py":"a0bcd0d4e375250f1482d61276904249950fbc141eea6c69faeb56d48df8cae8"}
DISPLAY = (1920,1280,640)
BENCH = (*DISPLAY,3840)


def sources():
    require(digest(HERE.parent/"clip.py")=="ee693e924e0574c7e9f3485e1e7dd957d080209b7134a44daff1af2c0f9a144f"
            and all(digest(PACING/k)==v for k,v in BASE.items()), "Pacing baseline")
    data = selected.sources(PIN,dict(room=0,kitchen=0))
    data["Engine.swift"] = sub(data["Engine.swift"],"(1...1280).contains(width), (1...720).contains(height)",
        "((width == 64 && height == 36) || ([640,1280,1920,3840].contains(width) && height == width*9/16))")
    bench = sub(data["Bench.swift"],"[640,1280].contains(w)","[640,1280,1920,3840].contains(w)")
    begin = bench.index("        let angle = 0.04*sin(t)")
    data["Bench.swift"] = sub(bench,bench[begin:bench.index("        return p",begin)+len("        return p")],WIDE)
    entry = sub(data["Entry.swift"],"guard args.count == 3,","guard args.count == 4,")
    data["Entry.swift"] = sub(entry,'["1280","640"].contains(args[2])',
                             '["1920","1280","640"].contains(args[2]), ["36","72"].contains(args[3])')
    studio = sub(data["Studio.swift"],"    var width = 1280","    var width = 1920")
    studio = sub(studio,'labels:["720p","360p"]','labels:["1080p","720p","360p"]')
    studio = sub(studio,"sizes.selectedSegment = 1; changeSize()", "sizes.selectedSegment = 2; changeSize()")
    studio = sub(studio,"if let pacing { width = pacing.width }",
                 "if let pacing { width = pacing.width } else if tour { width = 1280 }")
    studio = sub(studio,"seg.setWidth(67,forSegment:0); seg.setWidth(67,forSegment:1)",
                 "for index in 0..<seg.segmentCount { seg.setWidth(59,forSegment:index) }")
    studio = sub(studio,"        window.center()", """        sizes.selectedSegment = [1920,1280,640].firstIndex(of:width)!
        window.center()""")
    studio = sub(studio,"            sizes.selectedSegment = pacing.width == 1280 ? 0 : 1\n","")
    studio = sub(studio,"width = sizes.selectedSegment == 0 ? 1280 : 640",
                 "guard (0...2).contains(sizes.selectedSegment) else { return }\n        width = [1920,1280,640][sizes.selectedSegment]")
    studio = sub(studio,"(tour && pacing == nil ? 1.0/30 : 1.0/36)",
                 "(tour && pacing == nil ? 1.0/30 : 1.0/Double(pacing?.hz ?? 36))")
    studio = sub(studio,"        let sample = pacing", """        guard w == width && h == width*9/16 else {
            if tour { exit(3) }
            flock(lockFD, LOCK_UN)
            return
        }
        let sample = pacing""")
    data["Studio.swift"] = studio
    text = sub(data["Pacing.swift"], "    let width:Int", "    let width:Int\n    let hz:Int")
    text = sub(text,"        width = Self.enabled ? Int(CommandLine.arguments[3])! : 1280",
               """        width = Int(CommandLine.arguments[3])!
        hz = Int(CommandLine.arguments[4])!""")
    text = sub(text, "        var slot =", "        var submitHz = 0\n        var slot =")
    data["Pacing.swift"] = sub(text, "        row.slot = i", "        row.slot = i\n        row.submitHz = hz")
    sh = sub(data["build.sh"],"<string>0.65</string>","<string>0.66</string>")
    data["build.sh"] = sub(sh,"<string>600</string>","<string>605</string>")
    return data


def package(report, preparation, root):
    require(digest(report)==PIN and digest(preparation)==build.PACK,"Training receipt")
    inputs = check.verified(report,PIN)
    metadata = json.loads(report.read_bytes())
    prep = json.loads(preparation.read_bytes())
    require(metadata["pack"]==build.PACK and prep["status"]=="PASS" and prep["phase"]==566 and
            prep["dev_reads"]==prep["final_reads"]==0 and
            all(row["training_photo_reads"]==row["anchor_matches"]==255 for row in prep["scenes"].values()),
            "Preparation")
    root.mkdir(mode=0o700)
    src, dest = root/"src", root/"Build"
    src.mkdir(mode=0o700)
    generated = sources()
    for name, text in generated.items():
        (src/name).write_text(text)
    (root/"Pins.swift").write_bytes(check.pin_source(inputs))
    require(digest(root/"Pins.swift")==PINS,"Changed models")
    with (root/"build.log").open("xb") as log:
        for argv in (["bash",src/"build.sh",report.parent,dest,root/"Pins.swift"],
                     [sys.executable,"-IB",src/"check.py","--report",report,"--report-sha256",PIN,
                      "--build",dest,"--out",root/"check.json"]):
            subprocess.run(argv,check=True,timeout=120,stdout=log,stderr=subprocess.STDOUT)
    checked = json.loads((root/"check.json").read_bytes())
    inv = checked["inventory"]
    require((inv["version"],inv["build"],inv["library"])==("0.66","605",inputs) and
            checked["navigation"] and len(checked["rejections"])==6,"Package")
    rec = dict(status="PASS", generator=digest(Path(__file__)), base=BASE, training=PIN, preparation=build.PACK,
               sources={k:digest(src/k) for k in generated}, library=inputs,
               binary=digest(dest/BIN), inventory=digest(dest/"Checks/sha256.txt"),
               checks=digest(root/"check.json"), pins=digest(dest/"Checks/Pins.swift"))
    (root/"receipt.json").write_text(json.dumps(rec,sort_keys=True,indent=2)+"\n")
    print(rec["binary"],digest(root/"receipt.json"))


def verify(root,pin,target):
    require(digest(root/"receipt.json")==pin,"Unreviewed package")
    r=json.loads((root/"receipt.json").read_bytes())
    require(r["status"]=="PASS" and r["generator"]==digest(HERE/"hd.py")
            and r["training"]==PIN and r["preparation"]==build.PACK and r["base"]==BASE
            and r["checks"]==digest(root/"check.json"),"Package receipt")
    require({k:sha256(v.encode()).hexdigest() for k,v in sources().items()}==r["sources"]==
            {p.name:digest(p) for p in (root/"src").iterdir()},"Code drift")
    require(r["inventory"]==digest(target/"Checks/sha256.txt") and r["binary"]==digest(target/BIN)
            and digest(target/"Checks/Pins.swift")==PINS==r["pins"]
            and sha256(check.pin_source(r["library"])).hexdigest()==PINS
            and {p.name:digest(p) for p in (target/"Library").iterdir()}==r["library"],"Model drift")
    return r


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("report","preparation","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    package(a.report.resolve(strict=True),a.preparation.resolve(strict=True),a.out.absolute())

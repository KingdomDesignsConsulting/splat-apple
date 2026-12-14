"""Build a separate signed 0.65 using only explicitly selected private inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from clip import SOURCE, BIN, sub, require, digest


def instrument(name, text):
    if name == "Engine.swift":
        text = sub(text, "    private var scratch:", """    private(set) var projectionMS = 0.0
    private(set) var sortMS = 0.0
    private var scratch:""")
        text = sub(text, "        visible = 0", """        let start = DispatchTime.now().uptimeNanoseconds
        visible = 0""")
        text = sub(text, "        if visible < 2", """        let split = DispatchTime.now().uptimeNanoseconds
        projectionMS = Double(split-start)/1e6
        defer { sortMS = Double(DispatchTime.now().uptimeNanoseconds-split)/1e6 }
        if visible < 2""")
        text = sub(text, "    var lastVisible:", """    var projectionMS:Double { plan.projectionMS }
    var sortMS:Double { plan.sortMS }
    var lastVisible:""")
    if name == "Entry.swift":
        text = sub(text, '            let tour = args == ["--tour"]', """            if Pacing.enabled {
                guard args.count == 3, ["room","kitchen"].contains(args[1]),
                      ["1280","640"].contains(args[2]) else { throw FlightError.invalidArguments }
            }
            let tour = args == ["--tour"] || Pacing.enabled""")
        text = sub(text, 'scene:Scene("room")', 'scene:Scene(Pacing.enabled ? args[1] : "room")')
    if name == "Studio.swift":
        text = sub(text, 'let tour = CommandLine', 'let pacing:Pacing?\n    let tour = Pacing.enabled || CommandLine')
        text = sub(text, '        self.device = device', '''        self.pacing = Pacing.enabled ? Pacing(scene) : nil
        self.device = device''')
        text = sub(text, '        let menu = NSMenu()', '''        if let pacing { width = pacing.width }
        let menu = NSMenu()''')
        text = sub(text, '        window.center()', '''        if let pacing {
            scenes.selectedSegment = pacing.name == "room" ? 0 : 1
            sizes.selectedSegment = pacing.width == 1280 ? 0 : 1
            view.isHidden = false
        }
        window.center()''')
        text = sub(text, '1.0/30,target:', '(tour && pacing == nil ? 1.0/30 : 1.0/36),target:')
        text = sub(text, '        if tour { tourTick();', '''        if let pacing {
            if pacing.next == Pacing.slots { pacing.drain(); return }
            dirty = true
        } else if tour { tourTick();''')
        text = sub(text, '        let sample = tour &&', '        let sample = pacing == nil && tour &&')
        text = sub(text, '            try engine.encode(command,target:drawable.texture,camera:pilot.pose.scaled(w,h,zoom:pilot.zoom))',
                   '''            let got = CACurrentMediaTime()
            let camera = pacing.map { $0.pose($0.next) } ?? pilot.pose.scaled(w,h,zoom:pilot.zoom)
            try engine.encode(command,target:drawable.texture,camera:camera)
            pacing?.observe(drawable,command,engine,scene.name,camera,now,got,CACurrentMediaTime())''')
        text = sub(text, '        if tour && !tourDone {', '        if pacing == nil && tour && !tourDone {')
    if name == "build.sh":
        text = sub(text, "<string>0.6</string>", "<string>0.65</string>")
        text = sub(text, "<string>550</string>", "<string>600</string>")
    return text


def validator(text, pin, counts):
    # Preserve true source reads, even when the packager itself copies only prepared models.
    text = sub(text, '    check(digest(report) == pin,', f'    check(digest(report) == pin == "{pin}",')
    text = sub(text, 'row["raw_reads"] == row["dev_reads"] == row["final_reads"] == 0',
               f'type(row["raw_reads"]) is int and row["raw_reads"] == {counts!r}[row["scene"]] and row["dev_reads"] == row["final_reads"] == 0')
    return text


def sources(pin, counts):
    require({name:digest(BASE/name) for name in SOURCE} == SOURCE, "Frozen 0.6 inputs")
    result = {name:instrument(name,(BASE/name).read_text()) for name in SOURCE if name != "guard.py"}
    result["check.py"] = validator(result["check.py"], pin, counts)
    result["Pacing.swift"] = (HERE/"Pacing.swift").read_text()
    return result


PACK = "52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b"
CONTROL = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"


def build(report, pin, out, counts, preparation):
    summary = json.loads(report.read_bytes())
    require(all(summary.get(key,0) == 0 for key in ("dev_reads","final_reads")), "Training scope")
    if pin != CONTROL:
        require(preparation and digest(preparation) == PACK, "Phase 566 training-only receipt")
        p = json.loads(preparation.read_bytes())
        require(p["status"] == "PASS" and p["phase"] == 566 and p["dev_reads"] == p["final_reads"] == 0
                and summary.get("pack", PACK) == PACK and all(
                    p["scenes"][scene]["training_photo_reads"] == p["scenes"][scene]["anchor_matches"] == 255
                    and counts[scene] in (0,255) for scene in ("room","kitchen")), "Unsupported training provenance")
    require(not out.is_symlink() and not out.exists(), "Fresh root")
    require(digest(report) == pin and all(n >= 0 for n in counts.values()), "Training pin/counts")
    out.mkdir(mode=0o700)
    src, dest = out/"src", out/"Build"
    src.mkdir(mode=0o700)
    for name, text in sources(pin, counts).items():
        (src/name).write_text(text)
    subprocess.run([sys.executable,"-IB",src/"check.py","--report",report,"--report-sha256",pin,
                    "--pins-out",out/"Pins.swift"],check=True,timeout=60)
    model = {f"{s['scene']}.{ext}":s[field] for s in json.loads(report.read_bytes())["scenes"]
             for ext,field in [("bin","binary"),("json","cameras")]}
    with (out/"build.log").open("xb") as log:
        for argv in (["bash", src/"build.sh",report.parent,dest,out/"Pins.swift"],
                     [sys.executable,"-IB",src/"check.py","--report",report,"--report-sha256",pin,
                      "--build",dest,"--out",out/"check.json"]):
            subprocess.run(argv,check=True,timeout=120,stdout=log,stderr=subprocess.STDOUT)
    inv = json.loads((out/"check.json").read_bytes())["inventory"]
    require((inv["version"],inv["build"],inv["library"]) == ("0.65","600",model), "Package identity")
    receipt = dict(status="PASS", generator=digest(Path(__file__)), baseline=SOURCE, training=pin, preparation=PACK if pin != CONTROL else None, raw_reads=counts,
                   sources={name:digest(src/name) for name in sources(pin, counts)}, library=model,
                   binary=digest(dest/BIN), inventory=digest(dest/"Checks/sha256.txt"),
                   checks=digest(out/"check.json"), pins=digest(dest/"Checks/Pins.swift"))
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(receipt["binary"],digest(out/"receipt.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--report-sha256",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--raw-reads",type=int,nargs=2,metavar=("ROOM","KITCHEN"),required=True)
    parser.add_argument("--preparation",type=Path)
    a = parser.parse_args()
    build(a.report.resolve(strict=True),a.report_sha256,a.out.absolute(),dict(zip(("room","kitchen"),a.raw_reads)),a.preparation)

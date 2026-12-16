"""Generate the three-scene viewer. Use build, or tour/bench with the matching guard CLI."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import check as qa
import tourguard as tour
from tourguard import g
from guard import check, verified_file as digest

PARENT = "5d2f8414c83f82252afaf56a3b59e741b837e0c620248199e8c5706fa6a3026d"
MODEL = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"
ENGINE = "8536415b0f57470282b528f20c9f63a33fb09073e3ec4e17f285dcad7320625d"
HOME = 51  # Supported registered capture, zero based. Secondary capture uses a wider spread.
SCENES = ["room","kitchen","living-room"]
LIBRARY = {
    "room.bin":"57c20720939d72870155e97ea4d80d0f8b8474312d367a3dbebf4a11168f5d6c",
    "room.json":"2405415aa9274f1e7226bb374a83ca4b48544f56bb3856cf2f010a2e263e6678",
    "kitchen.bin":"0751e3a2fc216a0512310656560d990e0c6604a5dbfd8136f29fae4ff01f0ba4",
    "kitchen.json":"cbfd073016ca963924911f24059eab66a0f98c8890b2d9fbada03b7602672f52",
    "living-room.bin":"10143e04bea37541644ec7f5d34c258361ba9c2bb13d2cb529ccf1161587bb48",
    "living-room.json":"ba2f8ac83e0a7decbfbb8e52b8a5d34e6b38082c7961bb664fa7b3fd4ad343ea"
}
CONTROL = {"guard.py":"638f82a772cc37d8e3ef266dc7a7b4fca0beddf7fade135c9ecf96ffcf765c10",
           "tourguard.py":"7eae4e1383dd9a719371826539e14bc4a0bae898fb4818f8af076119e85fcb94",
           "check.py":"25e85935cd3535f3c28d3a47c45b612e292a5a51d43465cd448bf2206663f7c1"}


def sub(text,old,new,n=1):
    check(text.count(old)==n,"Source mismatch: "+old)
    return text.replace(old,new)


def sources(parent):
    check(digest(parent/"receipt.json")==PARENT,"RC4 source receipt")
    r=json.loads((parent/"receipt.json").read_bytes())
    files={p.name:digest(p) for p in (parent/"src").iterdir()}
    check(r["status"]=="PASS" and files==r["sources"] and files["Engine.swift"]==ENGINE,"Source drift")
    code={k:(parent/"src"/k).read_text() for k in files if k.endswith(".swift") or k=="build.sh"}
    s=sub(code["Scene.swift"],'struct Scene {','''struct Scene {
    static let names = ["room","kitchen","living-room"]
    static let labels = ["Room","Kitchen","Living Room"]
    var selection: Int { Self.names.firstIndex(of:name)! }
    var homeIndex: Int { [138,90,51][selection] }''')
    s=sub(s,'["room","kitchen"].contains(name)','Scene.names.contains(name)')
    code["Scene.swift"]=sub(s,'d.poses.count == 255','d.poses.count == (name == "living-room" ? 248 : 255)')
    code["Entry.swift"]=sub(code["Entry.swift"],'for name in ["room","kitchen"]','for name in Scene.names',2)
    s=sub(code["Navigation.swift"],'scene.name == "room" ? 138 : 90','scene.homeIndex',2)
    s=sub(s,'p.index == 254','p.index == scene.poses.count-1')
    code["Navigation.swift"]=sub(s,'p.go(255)','p.go(scene.poses.count)')
    s=sub(code["Bench.swift"],'["room","kitchen"].contains(args[1])','Scene.names.contains(args[1])')
    code["Bench.swift"]=sub(s,'[138,168] : [90,49,46,51,53,55]',
        '[138,168] : (scene.name == "kitchen" ? [90,49,46,51,53,55] : [51,146])')
    s=sub(code["Studio.swift"],'labels:["Room","Kitchen"]','labels:Scene.labels')
    s=sub(s,'let scenes =','let sceneMenu = NSMenu(title:"Scene")\n    let scenes =')
    s=sub(s,'NSApp.mainMenu = menu','''let section = NSMenuItem()
        menu.addItem(section)
        section.submenu = sceneMenu
        for (index,title) in Scene.labels.enumerated() {
            let choice = sceneMenu.addItem(withTitle:title,action:#selector(selectScene(_:)),keyEquivalent:"")
            choice.target = self
            choice.tag = index
        }
        NSApp.mainMenu = menu''')
    s=sub(s,'@objc func changeScene() {','''@objc func selectScene(_ item:NSMenuItem) {
        guard Scene.names.indices.contains(item.tag) else { return }
        scenes.selectedSegment = item.tag
        changeScene()
    }
    @objc func changeScene() {''')
    s=sub(s,'let name = scenes.selectedSegment == 0 ? "room" : "kitchen"',
          'guard Scene.names.indices.contains(scenes.selectedSegment) else { return }\n        let name = Scene.names[scenes.selectedSegment]')
    s=sub(s,'scene.name == "room" ? 0 : 1','scene.selection')
    s=sub(s,'1-scenes.selectedSegment','(scene.selection + 1) % Scene.names.count')
    s=sub(s,'let spacer = NSView()','scenes.setWidth(108,forSegment:2)\n        let spacer = NSView()')
    s=sub(s,'max(w,800)','max(w,904)',2)
    s=sub(s,'width:800,height:546','width:904,height:605')
    s=sub(s,'scene.name.capitalized','Scene.labels[scene.selection]',2)
    s=sub(s,'[0.0,0.0]','[0.0,0.0,0.0]',2)
    s=sub(s,'240','360',4)
    s=sub(s,'for start in [0,120]','for start in [0,120,240]')
    s=sub(s,'start == 0 ? "room" : "kitchen"','Scene.names[group]')
    s=sub(s,'scenes.selectedSegment = 0; changeScene()',r'''press("\t",false,[])
            guard scene.selection == 0 else { exit(4) }''')
    s=sub(s,'if tourStep == 120 { scenes.selectedSegment = 1; changeScene() }',r'''if tourStep == 120 { press("\t",false,[]) }
        if tourStep == 240 {
            sceneMenu.performActionForItem(at:2)
            guard scene.selection == 2 && pilot.index == scene.homeIndex else { exit(4) }
            press("w",false,[])
            pilot.advance(keys,dt:0.05,boost:false,slow:false)
            keys.removeAll()
            press(" ",false,[])
            press("f",false,[])
            guard pilot.orbit else { exit(4) }
            press("1",false,[.option])
            press("]",false,[])
            press("1",false,[])
        }
        if tourStep == 300 { press("r",false,[]) }''')
    s=sub(s,'sample == 0 || sample == 120','sample == 0 || sample == 120 || sample == 240')
    code["Studio.swift"]=sub(s,'(frame < 120 ? "room" : "kitchen")','Scene.names[frame/120]')
    s=sub(code["build.sh"],'kitchen.bin kitchen.json','kitchen.bin kitchen.json living-room.bin living-room.json')
    code["build.sh"]=sub(s,'<string>605</string>','<string>666</string>')
    return code


def build(a):
    root=a.out.absolute()
    root.mkdir(mode=0o700)
    src=root/"src"
    src.mkdir()
    for name,text in sources(a.parent).items():
        (src/name).write_text(text)
    check(digest(a.model/"report.json")==MODEL,"Model report")
    m=json.loads((a.model/"report.json").read_bytes())
    check(m["status"]=="PASS" and m["poses"]==m["prepared_reads"]==248 and
          m["flythrough_reads"]==0 and m["points"]==147442,"Model evidence")
    assets=root/"inputs"
    assets.mkdir()
    for name,pin in LIBRARY.items():
        p=a.parent/"Build/Library"/name
        if name.startswith("living-room"):
            p=a.model/("cameras.json" if name.endswith(".json") else name)
        check(digest(p)==pin,"Input mismatch")
        shutil.copyfile(p,assets/name)
    (root/"Pins.swift").write_bytes(qa.pin_source(LIBRARY))
    app=root/"Build"
    with (root/"build.log").open("xb") as log:
        subprocess.run(["bash",src/"build.sh",assets,app,root/"Pins.swift"],timeout=120,
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    # Run prior negative suite and an independent mutation of each added asset.
    args=argparse.Namespace(build=app,benchmark_only=False,report_sha256=MODEL)
    old=qa.mutate
    def mutate(folder,case):
        if case in LIBRARY:
            (folder/case).write_bytes(b"bad")
        else:
            old(folder,case)
    with patch.object(qa,"mutate",mutate),patch.object(qa,"NEGATIVES",qa.NEGATIVES+("living-room.bin","living-room.json")):
        result=qa.exercise(args,LIBRARY)
    inv=result["inventory"]
    check(inv["version"]=="0.66" and inv["build"]=="666" and
          result["before"]["--verify"]["stdout"].splitlines()==[
          "room 350000 255","kitchen 350000 255","living-room 147442 248","PASS verify"],"Verify output")
    result.update(parent=PARENT,model=MODEL,phase=666,generator=digest(Path(__file__)),home=HOME,
                  sources={p.name:digest(p) for p in src.iterdir()},binary=digest(app/g.BIN))
    with (root/"receipt.json").open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2)
    print(result["binary"],digest(root/"receipt.json"))


telemetry_pair=tour.telemetry
def telemetry(lines):
    # Reuse the two-scene timing verifier on adjacent pairs, retaining the shared middle scene.
    room,kitchen,living,marker=lines.splitlines()
    check(living.startswith("DISPLAY living-room "),"Tour missing Living Room")
    first=telemetry_pair("\n".join((room,kitchen,marker)))
    second=telemetry_pair("\n".join((kitchen.replace("DISPLAY kitchen ","DISPLAY room ",1),
                                     living.replace("DISPLAY living-room ","DISPLAY kitchen ",1),marker)))
    check(first["kitchen"]==second["room"],"Tour sequence")
    first["living-room"]=second["kitchen"]
    return first


original=g.inventory
def inventory(a):
    v=original(a)
    check(all(v["files"]["Library/"+k]==pin for k,pin in LIBRARY.items()) and
          v["pins"]==sha256(qa.pin_source(LIBRARY)).hexdigest(),"Three-scene library")
    v.update(phase=666,model=MODEL,parent=PARENT,scenes=SCENES)
    return v


if __name__=="__main__":
    os.umask(0o077)
    check(all(digest(HERE/name)==pin for name,pin in CONTROL.items()),"Guard changed")
    mode=sys.argv.pop(1)
    if mode=="build":
        cli=argparse.ArgumentParser()
        for key in ("parent","model","out"):
            cli.add_argument("--"+key,type=Path,required=True)
        build(cli.parse_args())
    else:
        with patch.dict(g.ANCHORS,{"living-room":[HOME,146]}),patch.object(g,"inventory",inventory),patch.object(tour,"telemetry",telemetry):
            if mode=="tour" and "--tour" in sys.argv:
                tour.main()
            elif mode=="bench" and "--bench" in sys.argv:
                g.main()
            else:
                raise ValueError("Expected build, tour --tour or bench --bench")

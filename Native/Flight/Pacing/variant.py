"""Build isolated opt-in direction variant from frozen Phase 571 corrections and 765 base."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import build
from clip import digest, require, sub, BIN

RECEIPTS = dict(room="4fe0a831b8b07e3dcec8c887ac72160eac06f903b5a4249fac874042e01889f2",
                kitchen="e6be70de79540254a487bb0de5f44afaf6ae95a1ad2f1cec8700ff7663557572")
SIDE = {"room.f32":"86eec80093444448b03d02dc138f5d8272b3790301490dd6c820b874931bb8ba",
        "kitchen.f32":"64d7703f0949ae50d16da3aab8ddc4860555b0c41752c096b5a97f831de4d5ac"}
BASE_GENERATOR = "ea4701c1f2997c1b6fff48db0f6083fe02140e27020abd33d7a4e7b506436739"
COUNTS = dict(room=0,kitchen=0)


def engine(text):
    text = sub(text,"constant float4 &viewport [[buffer(3)]])", """constant float4 &viewport [[buffer(3)]],
                        device const packed_float3 *coefficients [[buffer(4)]],
                        constant float4 &eye [[buffer(5)]])""")
    text = sub(text,"    v.color = scene[id].color;", """    v.color = scene[id].color;
    float3 d = eye.xyz - scene[id].center.xyz;
    float3 u = d * rsqrt(max(1.e-12f, dot(d,d)));
    uint k = 4u * id;
    float3 delta = float3(coefficients[k]) + u.x * float3(coefficients[k+1])
                 + u.y * float3(coefficients[k+2]) + u.z * float3(coefficients[k+3]);
    v.color.rgb = saturate(v.color.rgb + clamp(delta, float3(-0.16f), float3(0.16f)));""")
    text = sub(text,"private let scene, projections, order:", "private let corrections, scene, projections, order:")
    text = sub(text,"init(device: MTLDevice, points: [Splat]) throws {","""init(device: MTLDevice, points: [Splat], corrections: Data) throws {
        guard corrections.count == points.count*48,
              let buffer = corrections.withUnsafeBytes({ bytes in
                  device.makeBuffer(bytes:bytes.baseAddress!, length:bytes.count, options:.storageModeShared)
              }) else { throw EngineError.allocation }
        self.corrections = buffer""")
    return sub(text, "            encoder.drawPrimitives", """            var eye = SIMD4<Float>(camera.eye, 0)
            encoder.setVertexBuffer(corrections,offset:0,index:4)
            encoder.setVertexBytes(&eye,length:16,index:5)
            encoder.drawPrimitives""")


def sources():
    require(digest(HERE/"build.py")==BASE_GENERATOR, "Base generator")
    data = build.sources(build.CONTROL, COUNTS)
    data["Engine.swift"] = engine(data["Engine.swift"])
    s = sub(data["Scene.swift"],"    let points: [Splat]","    let corrections: Data\n    let points: [Splat]")
    data["Scene.swift"] = sub(s, "        for s in points {", """        guard let correctionPin = pins[name+".f32"] else { throw FlightError.invalidLibrary }
        let extra = try Scene.verified(root,name+".f32",correctionPin,limit:400000*48)
        guard extra.count == points.count*48,
              extra.withUnsafeBytes({ raw in
                  stride(from:0,to:raw.count,by:4).allSatisfy {
                      let x = raw.loadUnaligned(fromByteOffset:$0,as:Float.self)
                      return x.isFinite && abs(x) < 1e10
                  }
              }) else { throw FlightError.invalidLibrary }
        self.corrections = extra
        for s in points {""")
    for scene in ["scene","next"]:
        data["Studio.swift"] = sub(data["Studio.swift"],f"points:{scene}.points)",
                                   f"points:{scene}.points, corrections:{scene}.corrections)")
    b = sub(data["Bench.swift"],"init(_ points: [Splat], width:", "init(_ points: [Splat], _ corrections:Data, width:")
    b = sub(b,"Engine(device: gpu, points: points)","Engine(device: gpu, points: points, corrections: corrections)")
    b = sub(b,"Instrument(scene.points, width:", "Instrument(scene.points, scene.corrections, width:")
    data["Bench.swift"] = sub(b,"let worker = try Instrument(points, width:", """var fixture = [Float]()
        for i in points.indices {
            let n = Float(i+1)
            fixture += [0.02*n,-0.01*n,0.01*n, 0.12,0.14,-0.09,
                        0.11,-0.21,0.13, -0.05,0.14,-0.12]
        }
        let directions = fixture.withUnsafeBytes { Data($0) }
        let worker = try Instrument(points, directions, width:""")
    h = sub(data["build.sh"],"[[ $# == 3","[[ $# == 5")
    data["build.sh"] = sub(h,'cp "$3" "$dest/Checks/Pins.swift"', '''cp "$3" "$dest/Checks/Pins.swift"
cp -X "$4" "$dest/Library/room.f32"
cp -X "$5" "$dest/Library/kitchen.f32"
chmod 600 "$dest/Library/"*.f32''')
    # Keep the historical four-file checksum inventory. Supervised proof separately binds sidecars.
    data["build.sh"] = sub(data["build.sh"]," Library/* >"," Library/kitchen.bin Library/kitchen.json Library/room.bin Library/room.json >")
    c = sub(data["check.py"], "    return hashes", f"    hashes.update({SIDE!r})\n    return hashes")
    c = sub(c, '"swapped", "invalid-pose")','"swapped", "invalid-pose", "missing-sidecar", "bad-sidecar", "swapped-sidecar")')
    data["check.py"] = sub(c,'    if case == "missing":','''    if case == "missing-sidecar":
        (library/"room.f32").rename(library.parent/"withheld")
    elif case == "bad-sidecar":
        with (library/"kitchen.f32").open("ab") as out:
            out.write(b"x")
    elif case == "swapped-sidecar":
        shutil.copyfile(library/"room.f32",library/"kitchen.f32")
    elif case == "missing":''')
    return data


def build_candidate(report, dirs, root):
    require(digest(report)==build.CONTROL,"Base training")
    base = json.loads(report.read_bytes())
    model = {f"{s['scene']}.{ext}":s[field] for s in base["scenes"]
             for ext,field in [("bin","binary"),("json","cameras")]}
    for scene, path in dirs.items():
        require(digest(path/"report.json")==RECEIPTS[scene], "Directional receipt")
        record = json.loads((path/"report.json").read_bytes())
        require(record["scene"]==scene and record["stage"]=="direction" and record["status"]=="PASS"
                and record["model"]==model[scene+".bin"] and record["baseline"]==build.CONTROL
                and record["raw_reads"]==record["dev_reads"]==record["final_reads"]==0
                and record["training_reads"]==255 and record["candidate"]["sha256"]==SIDE[scene+".f32"]
                and digest(path/"candidate.f32")==SIDE[scene+".f32"]
                and (path/"candidate.f32").stat().st_size==350000*48,"Sidecar")
    model.update(SIDE)
    root.mkdir(mode=0o700)
    src, dest = root/"src",root/"Build"
    src.mkdir(mode=0o700)
    for name, text in sources().items():
        (src/name).write_text(text)
    check = [sys.executable,"-IB",src/"check.py","--report",report,"--report-sha256",build.CONTROL]
    with (root/"build.log").open("xb") as log:
        for argv in (check+["--pins-out",root/"Pins.swift"],
                     ["bash",src/"build.sh",report.parent,dest,root/"Pins.swift",
                      dirs["room"]/"candidate.f32",dirs["kitchen"]/"candidate.f32"],
                     check+["--build",dest,"--out",root/"check.json"]):
            subprocess.run(argv,check=True,timeout=120,stdout=log,stderr=subprocess.STDOUT)
    inv = json.loads((root/"check.json").read_bytes())
    require(inv["inventory"]["library"]==model and len(inv["rejections"])==9,"Candidate package")
    receipt = dict(status="PASS",generator=digest(Path(__file__)), baseline=build.SOURCE,
                   training=build.CONTROL, direction=RECEIPTS, raw_reads=COUNTS,
                   sources={n:digest(src/n) for n in sources()}, library=model,
                   binary=digest(dest/BIN), inventory=digest(dest/"Checks/sha256.txt"),
                   checks=digest(root/"check.json"), pins=digest(dest/"Checks/Pins.swift"))
    (root/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(receipt["binary"],digest(root/"receipt.json"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("room","kitchen","report","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a = p.parse_args()
    build_candidate(a.report,dict(room=a.room,kitchen=a.kitchen),a.out)

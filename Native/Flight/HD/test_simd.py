"""Release-optimized CPU-only comparison on the signed 605 package's two libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time
import simd

PINS = {
    "receipt.json":"6cfcb5459369b2192477fa7c82ed6ae5a0b0a6c6255637cf56b1955158ed668a",
    "src/Engine.swift":simd.ENGINE,
    "src/Scene.swift":"e63b2984c7d9ee5007b5dbbe8f38d22e83adee24447fe1060d4a8e4cd1bdb1b4",
    "Pins.swift":"7ece2c2a8e6d95335f6b038ea27dcc4e462433be2230c5755f40ede09d2c8e5c",
}
SIMD = "958b46b5b813e89b87585b4f0c99682bbf428926d1808715569e082c611562a6"
TRIAL = "7b06a3c3c242f769e79dddcd167877664bef56db875d38eea1c285ae3288fe78"


def require(ok):
    if not ok:
        raise ValueError("Qualification check failed")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root):
    require(digest(Path(simd.__file__))==SIMD and
            all(digest(root/file)==pin for file,pin in PINS.items()))
    text=(root/"src/Engine.swift").read_text()
    swift=simd.optimize(text)
    require(hashlib.sha256(swift.encode()).hexdigest()==TRIAL)
    try:
        simd.optimize(text+" ")
    except ValueError:
        pass
    else:
        raise ValueError("Source drift accepted")
    def planner(src):
        return src[src.index("struct FlightPlan"):src.index("final class Engine")]
    errors=text[text.index("private enum EngineError"):text.index("private let flightShader")]
    return "import Foundation\nimport simd\n"+errors+planner(text)+planner(swift).replace(
        "struct FlightPlan","struct TrialPlan")+DRIVER


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--count",type=int,choices=(28,255),default=255)
    args=parser.parse_args()
    out,root=args.out.resolve(),args.root.resolve(strict=True)
    out.mkdir(mode=0o700)
    src=out/"Timing.swift"
    src.write_text(generate(root))
    exe=out/"trial"
    sdk=subprocess.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
    command=["xcrun","swiftc","-module-cache-path",str(out/"cache"),"-O","-whole-module-optimization",
             "-parse-as-library","-target","arm64-apple-macosx14.0","-sdk",sdk,str(src),
             str(root/"src/Scene.swift"),str(root/"Pins.swift"),"-o",str(exe)]
    subprocess.run(command,check=True,timeout=120)
    log=out/"samples.txt"
    start=time.monotonic()
    with log.open("xb") as stream:
        subprocess.run([exe,root/"Build/Library",str(args.count)],stdout=stream,timeout=240,check=True)
    elapsed=time.monotonic()-start
    records=[line.split() for line in log.read_text().splitlines()]
    require(len(records)==8*args.count and src.read_text()==generate(root))
    rows=[]
    for scene in ("room","kitchen"):
        for w in (640,1280,1920,3840):
            samples=[r for r in records if r[0]==scene and int(r[1])==w]
            require([int(r[2]) for r in samples]==list(range(args.count)) and
                    [int(r[3]) for r in samples]==[i*97%255 for i in range(args.count)])
            values=[list(map(float,r[4:])) for r in samples]
            require(all(0<a<=350000 and 0<b<=48000000 and 0<c<=1 and min(t)>0
                        for a,b,c,*t in values))
            base=[x[3]+x[4] for x in values]
            trial=[x[5]+x[6] for x in values]
            ratios=[b/a for a,b in zip(base,trial)]
            rows.append(dict(scene=scene,width=w,n=args.count,median_fields=list(map(median,zip(*values))),
                             median_ms=[median(base),median(trial)],paired_ratio=median(ratios),
                             wins=sum(r<1 for r in ratios),base_first=median(ratios[::2]),
                             trial_first=median(ratios[1::2]),min_scale=min(x[2] for x in values)))
            print(scene,w,rows[-1]["median_ms"],median(ratios),rows[-1]["wins"],flush=True)
    with (out/"report.json").open("x") as f:
        json.dump(dict(status="PASS",scope="CPU planner only, alternating order, four warmups per size",
            source=digest(Path(__file__)),simd=SIMD,pins=PINS,trial=TRIAL,command=command,seconds=elapsed,
            swift=digest(src),executable=digest(exe),samples=digest(log),synthetic_sizes=13,exact=len(records),
            fields=["visible","area","scale","projection","sort","simd_projection","simd_sort"],rows=rows),f,
            allow_nan=False,indent=2)
    print(digest(out/"report.json"))


DRIVER = """
@main struct Harness {
 static func main() throws {
 let args=CommandLine.arguments
 let root=URL(fileURLWithPath:args[1],isDirectory:true)
 for n in [1,2,3,4,5,6,7,8,9,15,65,351,400000] {
 var rows=[Splat]()
 let xyz=[V4(0,0,1,0),V4(-2,0,0.01,0),V4(0,0,0.0100001,0),V4(0,0,-2,0),V4(0,5,0,0),V4(0,0,1,0),V4(2,1,1,0),V4(1,-1,1,0)]
 let opacity:[Float]=[1,1,1,1,1,0.8,1.0/255,0.0]
 for i in 0..<n {
 rows.append(Splat(center:xyz[i%8],color: V4(0,0,0,opacity[i%8]),diag:V4(0.001,0.023,0.04,0),cross:V4(0.0001,0,0,0)))
 }
 var a=try FlightPlan(capacity:n)
 var b=try TrialPlan(capacity:n)
 let ap=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2), bp=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2)
 let ak=UnsafeMutableBufferPointer<FlightPlan.Key>.allocate(capacity:n), bk=UnsafeMutableBufferPointer<FlightPlan.Key>.allocate(capacity:n)
 defer {ap.deallocate(); bp.deallocate(); ak.deallocate(); bk.deallocate()}
 ap.initialize(repeating:.zero); bp.initialize(repeating:.zero)
 ak.initialize(repeating:.zero); bk.initialize(repeating:.zero)
 try rows.withUnsafeBufferPointer { points in
 let pose=Pose(right:V3(1,0,0),down:V3(0,1,0),forward:V3(0,0,1),eye:.zero,lens:V4(40,40,31.5,17.5))
 try a.generate(points,pose,width:64,height:36,projections:ap,order:ak)
 try b.generate(points,pose,width:64,height:36,projections:bp,order:bk)
 guard a.visible==b.visible,a.area==b.area,a.scale==b.scale,memcmp(ak.baseAddress!,bk.baseAddress!,a.visible*8)==0,memcmp(ap.baseAddress!,bp.baseAddress!,n*32)==0 else {exit(2)}
 }
 }
 let count=Int(args[2])!
 for scene in ["room","kitchen"] {
 let lib=try Scene(scene,root:root)
 let n=lib.points.count
 var a=try FlightPlan(capacity:n)
 var b=try TrialPlan(capacity:n)
 let ap=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2)
 let bp=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2)
 let ak=UnsafeMutableBufferPointer<FlightPlan.Key>.allocate(capacity:n)
 let bk=UnsafeMutableBufferPointer<FlightPlan.Key>.allocate(capacity:n)
 defer {ap.deallocate(); bp.deallocate(); ak.deallocate(); bk.deallocate()}
 ap.initialize(repeating:.zero); bp.initialize(repeating:.zero)
 ak.initialize(repeating:.zero); bk.initialize(repeating:.zero)
 try lib.points.withUnsafeBufferPointer { points in
 for w in [640,1280,1920,3840] {
 let h=w*9/16
 for i in -4..<count {
 let j=(i+255)*97%255
 let pose=lib.poses[j].scaled(w,h)
 func base() throws {
 try a.generate(points,pose,width:w,height:h,projections:ap,order:ak)
 }
 func candidate() throws {
 try b.generate(points,pose,width:w,height:h,projections:bp,order:bk)
 }
 if i%2==0 {try base();try candidate()} else {try candidate();try base()}
 guard a.visible==b.visible, a.area==b.area, a.scale==b.scale,
 memcmp(ak.baseAddress!,bk.baseAddress!,a.visible*8)==0,
 memcmp(ap.baseAddress!,bp.baseAddress!,n*32)==0 else {
 print("FAIL",scene,w,i,a.visible,b.visible,a.scale,b.scale)
 exit(1)
 }
 if i>=0 {print(scene,w,i,j,a.visible,a.area,a.scale,a.projectionMS,a.sortMS,b.projectionMS,b.sortMS)}
 }
 }
 }
 }
 }
}
"""

if __name__=="__main__":
    main()

"""Compare the HD-only allocation against 605, including counted clipped pixel centers."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import clipped

SOURCE="b66d962094c88a82c27debdef8af039c6b4d859abd61a4628af418c292c0e2ef"
TRIAL="8536415b0f57470282b528f20c9f63a33fb09073e3ec4e17f285dcad7320625d"
PINS={"receipt.json":"6cfcb5459369b2192477fa7c82ed6ae5a0b0a6c6255637cf56b1955158ed668a",
      "src/Engine.swift":clipped.ENGINE,
      "src/Scene.swift":"e63b2984c7d9ee5007b5dbbe8f38d22e83adee24447fe1060d4a8e4cd1bdb1b4",
      "Pins.swift":"7ece2c2a8e6d95335f6b038ea27dcc4e462433be2230c5755f40ede09d2c8e5c"}

DRIVER="""
@main struct Check {
    static func centers(_ c: Float, _ e: Float, _ n: Int) -> Int {
        let hi=min(n-1,Int(floor(Double(c)+Double(e))))
        let lo=max(0,Int(ceil(Double(c)-Double(e))))
        return max(0,hi-lo+1)
    }

    static func compare(_ name:String, _ data:[Splat], _ poses:[Pose], _ w:Int) throws {
        let h=w*9/16, n=data.count
        var base=try FlightPlan(capacity:n), trial=try TrialPlan(capacity:n)
        let bp=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2)
        let tp=UnsafeMutableBufferPointer<V4>.allocate(capacity:n*2)
        let bk=UnsafeMutableBufferPointer<FlightPlan.Key>.allocate(capacity:n)
        let tk=UnsafeMutableBufferPointer<TrialPlan.Key>.allocate(capacity:n)
        defer {bp.deallocate();tp.deallocate();bk.deallocate();tk.deallocate()}
        bp.initialize(repeating:.zero);tp.initialize(repeating:.zero)
        bk.initialize(repeating:.zero);tk.initialize(repeating:.zero)
        try data.withUnsafeBufferPointer { d in
            for (i,pose) in poses.enumerated() {
                func a() throws {try base.generate(d,pose,width:w,height:h,projections:bp,order:bk)}
                func b() throws {try trial.generate(d,pose,width:w,height:h,projections:tp,order:tk)}
                if i%2==0 {try a();try b()} else {try b();try a()}
                precondition(trial.visible<=base.visible && trial.area<=48000000)
                precondition(trial.scale>0 && trial.scale<=1)
                if w<1920 {
                    precondition(trial.scale==base.scale && trial.visible==base.visible && trial.area==base.area)
                    precondition(memcmp(bp.baseAddress!,tp.baseAddress!,32*n)==0)
                    precondition(memcmp(bk.baseAddress!,tk.baseAddress!,base.visible*8)==0)
                }
                var next=0, bound=0, raw=0
                for j in 0..<base.visible {
                    let id=Int(bk[j].y)
                    let q=bp[id*2], e=bp[id*2+1]
                    let r=sqrt(max(0.0,2*log(255.0*Double(data[id].color.w))))
                    let dx=min(Double(e.x),r/Double(q.z))
                    let dy=min(Double(e.y),r/Double(q.w))
                    if next>=trial.visible || tk[next] != bk[j] {
                        precondition(Double(q.x)+dx<0 || Double(q.x)-dx>Double(w-1)
                                     || Double(q.y)+dy<0 || Double(q.y)-dy>Double(h-1))
                        continue
                    }
                    next+=1
                    let t=tp[id*2+1]
                    precondition(tp[id*2]==q && t.z==e.z && t.w==e.w)
                    precondition(t.x<=e.x && t.y<=e.y && t.x>0 && t.y>0)
                    precondition(Double(t.x)>=dx && Double(t.y)>=dy)
                    let x=t.x*trial.scale, y=t.y*trial.scale
                    raw += centers(q.x,x,w)*centers(q.y,y,h)
                    let slack:Float = w>=1920 ? 0.015625 : 0
                    bound += centers(q.x,x+slack,w)*centers(q.y,y+slack,h)
                }
                precondition(next==trial.visible && bound<=trial.area && raw<=bound)
                print(name,w,i,base.visible,trial.visible,trial.area,bound,raw,base.scale,trial.scale,
                      base.projectionMS,trial.projectionMS)
            }
        }
    }
    static func main() throws {
        let root=URL(fileURLWithPath:CommandLine.arguments[1],isDirectory:true)
        let count=Int(CommandLine.arguments[2])!
        for scene in ["room","kitchen"] {
            let lib=try Scene(scene,root:root)
            for w in [640,1280,1920,3840] {
                let anchors = scene=="room" ? [138,168] : [90,49]
                let ids=anchors + (0..<count).map { $0*97%255 }
                let poses=ids.map {lib.poses[$0].scaled(w,w*9/16)}
                try compare(scene,lib.points,poses,w)
            }
        }
        let pose=Pose(right:V3(1,0,0),down:V3(0,1,0),forward:V3(0,0,1),
                      eye:.zero,lens:V4(1,1,0,0))
        for offset:Float in [-127,-1,0,31,63,128,959,1919,1980] {
            let giant=Splat(center:V4(offset,31,1,0),color:V4(1,1,1,1),diag:V4(99999,99999,99999,0),cross:.zero)
            try compare("stress",[Splat](repeating:giant,count:400000),[pose],1920)
        }
        var small=[Splat]()
        for value:Float in [0,1.0/255,0.004,0.007,0.1,0.8,1] {
            for k in -128...2048 {
                small.append(Splat(center:V4(Float(k)+0.25,35,1,0),color:V4(1,1,1,value),
                             diag:V4(99999,99,0.000001,0),cross:.zero))
            }
        }
        try compare("stress",small,[pose],1920)
    }
}
"""


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("HD oracle refusal")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--count",type=int,choices=(8,28,255),default=28)
    args=ap.parse_args()
    os.umask(0o077)
    d,r=args.out,args.root
    d.mkdir(mode=0o700)
    check(digest(Path(clipped.__file__))==SOURCE and all(digest(r/k)==v for k,v in PINS.items()))
    base=(r/"src/Engine.swift").read_text()
    trial=clipped.optimize(base)
    check(sha256(trial.encode()).hexdigest()==TRIAL and trial==clipped.sources()["Engine.swift"])
    try:
        clipped.optimize(base+" ")
    except ValueError:
        pass
    else:
        raise ValueError("Unpinned planner")
    def plan(s):
        return s[s.index("struct FlightPlan"):s.index("final class Engine")]
    src=d/"Planner.swift"
    errors=base[base.index("private enum EngineError"):base.index("private let flightShader")]
    src.write_text("import Foundation\nimport simd\n"+errors+plan(base)+plan(trial).replace("struct FlightPlan","struct TrialPlan")+DRIVER)
    exe=d/"planner"
    command=["xcrun","swiftc","-module-cache-path",str(d/"cache"),"-O","-whole-module-optimization",
             "-parse-as-library","-target","arm64-apple-macosx14.0",str(src),str(r/"src/Scene.swift"),
             str(r/"Pins.swift"),"-o",str(exe)]
    subprocess.run(command,check=True,timeout=120)
    log=d/"samples.txt"
    with log.open("xb") as output:
        subprocess.run([exe,r/"Build/Library",str(args.count)],stdout=output,check=True,timeout=240)
    lines=[row.split() for row in log.read_text().splitlines()]
    check(len(lines)==8*(args.count+2)+10 and sum(row[0]=="stress" for row in lines)==10)
    results=[]
    for scene in ("room","kitchen"):
        for width in (640,1280,1920,3840):
            rows=[list(map(float,row[2:])) for row in lines if row[:2]==[scene,str(width)]]
            check([r[0] for r in rows]==list(range(args.count+2)))
            check(all(0<v<=n<=350000 and 0<raw<=bound<=area<=48000000 and
                      0<a<=1 and 0<b<=1 and ms>0 and t>0 for _,n,v,area,bound,raw,a,b,ms,t in rows))
            results.append(dict(scene=scene,width=width,max_bound=max(r[3] for r in rows),
                                max_counted=max(r[5] for r in rows),anchors=rows[:2],
                                median= list(map(statistics.median,zip(*rows[2:])))))
    with (d/"report.json").open("x") as f:
        json.dump(dict(status="PASS",planner=TRIAL,generated=digest(src),test=digest(Path(__file__)),pins=PINS,
                       binary=digest(exe),samples=digest(log),inputs=SOURCE,rows=results,stress=10,count=args.count,
                       fields="index visible0 visible area padded_integer exact_integer scale0 scale projection0_ms projection_ms"),
                  f,allow_nan=False)
    for r in results:
        print(r["scene"],r["width"],r["median"][-4:])
    print(digest(d/"report.json"))


if __name__=="__main__":
    main()


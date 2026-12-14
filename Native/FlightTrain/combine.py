"""Independent directional refit on a pinned P569/570 model, never reusing coefficients.
Only a research candidate. All 255 training cameras were seen by its base.
"""
import argparse
import os
from pathlib import Path
from time import monotonic

import variants as v
import transfer as t
from variants import check, digest, np, fit


def run(scene,folder,pin,out):
    start=monotonic()
    out.mkdir(mode=0o700)
    v.budget(out)
    src=v.sources()
    check(src["variants.py"]=="c2bc3b41a14b5cd399653e8bea1d45cda13f98f6122e4ba77e9bb46fe84e94fb"
          and src["moments.cpp"]=="7d3baf7b8365d8bc0c2fb3ed023b44a2f3f1a97114183f9def491945de32e252"
          and digest(Path(t.__file__))=="d5e7560d7cef5cec34c2f00c51140ddfb6c1608d40649e3ec9e26086367bcf3e",
          "Instrumentation changed")
    report=v.verified(folder/"report.json",pin)
    check(report["status"]=="PASS" and report["width"] in (384,640,1024) and
          report["steps"]==255 and report["pack"]==t.PACK_SHA and
          sorted(report["order"])==list(range(255)) and
          report["source"]=="7c502d3f053dc7e704ab6bdc63d0f988cdc06c50de7ffaf70154d2aed44b5f4a",
          "Progressive provenance")
    data,poses,frames,orig=v.load(scene)
    info,=[r for r in report["scenes"] if r["scene"]==scene]
    path=folder/(scene+".bin")
    check(digest(path)==info["binary"] and info["binary"]!=orig and
          digest(v.BASE/(scene+".json"))==info["cameras"],"Input changed")
    points=np.fromfile(path,"<f4").reshape(v.N,16)
    check(np.array_equal(data[:,:4],points[:,:4]) and np.isfinite(points).all() and
          (points[:,7]<1).all() and (points[:,7]>0).all(),"Invalid model")
    m,stats=v.stream(v.compile_cpp(out,True),points,poses,frames,v.FIT,out/"moments.bin",True)
    print(scene,"moments",stats,flush=True)
    const,linear,eligible=v.sidecars(m)
    models={"base":(points,None)}
    record=dict(parent=pin,scene=scene,model=info["binary"],pack=t.PACK_SHA,
                stats=stats,eligible=eligible,fit=v.FIT.tolist(),evaluation=v.HELD.tolist(),
                source=digest(Path(__file__)),transfer=digest(Path(t.__file__)),sources=src,
                train_reads=255,score_frames=51,raw_reads=0,dev_reads=0,final_reads=0,
                scope="Base trained on all 255 training images, 51 excluded from directional fit")
    for name,side in (("control",const),("candidate",linear)):
        file=out/(name+".f32")
        with file.open("xb") as f:
            side.tofile(f)
        record[name]=dict(file=file.name,sha256=digest(file))
        models[name]=(points,side)
    del data,frames,m
    optical,rgb,offset=t.grid(scene)
    scores=v.score(v.ablate.compile_checked(out),optical,rgb,models)
    check(src==v.sources() and "mlx.core" not in v.sys.modules,"Runtime")
    record.update(status="PASS",stage="combine",target_size=[1024,576],top=offset,
                  peak_rss=v.budget(out),seconds=monotonic()-start,scoring=scores)
    fit.write(out/"report.json",record)
    print(scene,scores["summary"],scores["tests"],digest(out/"report.json"),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene",required=True,choices=tuple(t.DIRECTION))
    cli.add_argument("--parent",required=True,type=Path)
    cli.add_argument("--pin",required=True)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    run(args.scene,args.parent.resolve(),args.pin,args.out.resolve())

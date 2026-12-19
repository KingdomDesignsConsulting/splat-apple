"""Independent CPU raster comparison on eight previously unused original refinement indices."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import signal

import ablate
import numpy as np
from PIL import Image


BASE = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"
SELECT = "912a71b36da2875bb601c83de4221f88f71f8f7d69e446ca96b039a139bb8a5a"
PREP = "af6dbee79b3580b3fb662d7d73b48f207c9f16922481e2b9639c82f0e42675a9"
INDICES = [16,47,78,109,140,171,202,233]
SIZE = (640,360)
SOURCES = {"ablate.py":"d128f303e829390fdd31105cd5cb2495f2ffa968659c6aabb7e76c13900eb38d",
           "cpu.cpp":"2732c053aed791f4685b090c8c9f26fc89656ea780c2d2361b5d5ebdef8f5326",
           "reference.py":"1f5634a869d40e98ce3f24dd0b146046a590f7d373e8e76401f0d4e5f9e7f019",
           "diagnose.py":"3b8796f7e11fe7ed1ca20b52757999ddfc22f5d885cc94dc97972b810a2a20ac"}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Regular input")
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path, pin):
    check(digest(path) == pin, "Frozen artifact")
    return json.loads(path.read_bytes())


def main(a):
    os.umask(0o077)
    signal.alarm(180)
    check(all(digest(Path(__file__).with_name(k)) == v for k,v in SOURCES.items()), "CPU source changed")
    base = read(a.base / "report.json", BASE)
    selection = read(a.candidate / "report.json", SELECT)
    prep = read(a.prepared / "report.json", PREP)
    staged = read(a.prepared / "staged.json", prep["staged"])
    check(base["flythrough_reads"] == selection["flythrough_reads"] == prep["test_reads"] == 0 and
          not selection["gpu"] and selection["phase"] == 689 and selection["chosen"] == 687 and
          selection["base"] == BASE and selection["roundtrip"], "Training-only source")
    cameras = read(a.base / "cameras.json", base["cameras"])
    photos = {r["name"]:r["sha256"] for r in staged["training_views"]}
    check(len(photos)==286 and len(cameras["names"])==248 and cameras["width"]==384 and cameras["height"]==216,
          "Exact original pose population")
    used = set(sum(selection["partition"].values(), []))
    unused = sorted(set(range(248))-used)
    check(len(unused)==128 and [unused[(2*i+1)*len(unused)//16] for i in range(8)] == INDICES, "Frozen unused indices")
    check(digest(a.base / "living-room.bin")==base["output"] and
          digest(a.candidate / "living-room.bin")==selection["model"], "Exact models")
    models = {"baseline":np.fromfile(a.base/"living-room.bin","<f4").reshape(-1,16),
              "candidate":np.fromfile(a.candidate/"living-room.bin","<f4").reshape(-1,16)}
    check(all(p.shape==(147442,16) for p in models.values()),"Point row identity")
    a.out.mkdir(mode=0o700)
    engine = ablate.compile_checked(a.out)
    scores = []
    scale = 640 / 384
    for index in INDICES:
        name = cameras["names"][index]
        check(name.startswith("LivingRoom_") and name.endswith(".jpg") and name in photos,
              "Non-training photo excluded")
        path = a.prepared / "images" / name
        check(digest(path)==photos[name], "Original target identity")
        with Image.open(path) as original:
            check(original.size==(3840,2160), "Target dimensions")
            target=np.asarray(original.convert("RGB").resize(SIZE,Image.Resampling.LANCZOS))
        pose=np.asarray(cameras["poses"][index],dtype="<f4").astype(float)
        lens=np.array([*pose[12:14]*scale,(pose[14]+.5)*scale-.5,(pose[15]+.5)*scale-.5])
        item=dict(index=index,photo=photos[name],arms={})
        for arm, model in models.items():
            rgb,proof=ablate.raster(engine,model,*SIZE,pose[:9].reshape(3,3),pose[9:12],lens)
            metric=ablate.ref.metrics(rgb,target)
            mse=np.mean(((rgb.astype(np.float64)-target)/255)**2)
            check(np.isclose(mse,metric["mse"],rtol=1e-7),"Independent MSE")
            item["arms"][arm]=dict(mse=float(mse),ssim=metric["ssim"],coverage_half=proof["coverage_half"],
                                   clip_scale=proof["clip_scale"])
        scores.append(item)
    metrics={}
    for arm in models:
        records=[r["arms"][arm] for r in scores]
        mean=lambda key:float(np.mean([r[key] for r in records]))
        metrics[arm]=dict(psnr=float(-10*np.log10(mean("mse"))),ssim=mean("ssim"),coverage_half=mean("coverage_half"))
    old,new=metrics["baseline"],metrics["candidate"]
    gate=new["psnr"]>=old["psnr"]+.05 and new["ssim"]>=old["ssim"]-.005 and new["coverage_half"]>=old["coverage_half"]-.01
    report=dict(status="PASS",phase=694,source=digest(Path(__file__)),model=selection["model"],base=BASE,
                source_receipts=[SELECT,PREP],indices=INDICES,metrics=metrics,rows=scores,
                gate=bool(gate),scope="Original train views outside new refinement; P665 historically used all original photos",
                gpu=False,flythrough_reads=0)
    out=a.out/"report.json"
    with out.open("x") as file:
        json.dump(report,file,sort_keys=True,indent=2); file.write("\n")
    print(digest(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("base","candidate","prepared","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())

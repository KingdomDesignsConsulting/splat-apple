"""Phase 566. Recover calibrated RGB pyramids from pinned training-only JPEG archives."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import sys

import fit
from fit import check, digest
import numpy as np
from PIL import Image, __version__ as pillow

ARCHIVES = {
    "room": ("phase326-room-20261209-203629", "72318c15909fc5566ab98ef8f731f6652456cdb87b5351d7d918d01070395d1c", (1557,1038)),
    "kitchen": ("phase329-kitchen-20261209-210225", "2cbbfdcef66762bbeebdd1bb4370c03e0486156ce60c55df81c42528dbd553e9", (1558,1039)),
}
BASE = fit.DATA / "phase501-refine-20261214-201332"
BASE_SHA = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"
WIDTHS = (384,640,1024)


def pin(path, expected):
    check(path.is_file() and not path.is_symlink() and digest(path)==expected, "Unverified " + path.name)


def level_size(size, width):
    return width,round(width*size[1]/size[0])


def calibrate(names, source, poses, size):
    w,h = source
    out = poses.copy()
    for i,name in enumerate(sorted(names)):
        intr,iw,ih = names[name][1]
        check((iw,ih)==source and size[0]<=iw and size[1]<=ih, "Unexpected aperture or upsampling")
        out[i,12:] = fit.raster_intrinsics(intr,source,size)
    check(np.isfinite(out).all() and np.all(out[:,12:14]>0), "Invalid calibration")
    return out


def train_rows(scene, names):
    folder, expected, source = ARCHIVES[scene]
    root = fit.DATA/folder
    staged = root/"staged.json"
    pin(staged, expected)
    rows = json.loads(staged.read_bytes())["training_views"]
    check([r["name"] for r in rows]==sorted(names) and len(rows)==255 and
          all(Path(n).name==n and n.endswith(".JPG") for n in names), "Manifest/map membership")
    photos = root/"train_images"
    check(not photos.is_symlink() and photos.is_dir() and {f.name for f in photos.iterdir()}==set(names),
          "Unexpected training inventory")
    return [(photos/r["name"],r["sha256"]) for r in rows]


def prepare(scene, out):
    original, sparse, *_ = fit.PINS[scene]
    _,_,poses,_,old = fit.load(scene,True)
    names = fit.read_map(fit.DATA/sparse/"sparse/0")[0]
    rows = train_rows(scene,names)
    _, manifest, source = ARCHIVES[scene]
    info, = [r for r in json.loads((BASE/"report.json").read_bytes())["scenes"] if r["scene"]==scene]
    camera = BASE/(scene+".json")
    pin(camera,info["cameras"])
    check(json.loads(camera.read_bytes())["poses"]==poses.tolist(), "Baseline calibration")
    streams,levels = {},{}
    with ExitStack() as stack:
        for width in WIDTHS:
            size = level_size(original,width)
            adjusted = calibrate(names,source,poses,size)
            scale = np.array(size)/original
            check(np.allclose(adjusted[:,12:14],poses[:,12:14]*scale,rtol=0,atol=1e-9) and
                  np.allclose(adjusted[:,14:],(poses[:,14:]+.5)*scale-.5,rtol=0,atol=1e-9),"Calibration mismatch")
            file = out/f"{scene}-{width}.npy"
            with file.open("xb") as handle:
                np.save(handle,adjusted,allow_pickle=False)
            levels[width] = dict(size=size,poses=digest(file),frames=[])
            streams[width] = stack.enter_context(file.with_suffix(".rgb").open("xb"))
        for i,(path,expected) in enumerate(rows):
            check(path.is_file() and not path.is_symlink() and path.stat().st_size<=16<<20, "JPEG file")
            blob = path.read_bytes()
            check(sha256(blob).hexdigest()==expected, "Source training JPEG changed")
            with Image.open(BytesIO(blob),formats=["JPEG"]) as photo:
                check(photo.size==source and photo.getexif().get(274,1)==1, "Source resolution or orientation")
                rgb = photo.convert("RGB")
            for width,level in levels.items():
                payload = rgb.resize(level["size"],Image.Resampling.LANCZOS).tobytes()
                if level["size"]==original:
                    check(payload==old[i].tobytes(), "Historical RGB mismatch")
                level["frames"].append(sha256(payload).hexdigest())
                streams[width].write(payload)
            if (i+1)%51==0:
                print(scene,i+1,flush=True)
    for width,level in levels.items():
        path = out/f"{scene}-{width}.rgb"
        n = 3*int(np.prod(level["size"]))
        with path.open("rb") as f:
            actual = sha256()
            for expected in level["frames"]:
                b = f.read(n)
                check(len(b)==n and sha256(b).hexdigest()==expected, "Target readback failure")
                actual.update(b)
            check(not f.read(1),"Trailing payload")
        level["rgb"] = actual.hexdigest()
    return dict(native_size=source,staged=manifest,anchor_size=original,manifest=fit.PINS[scene][3],
                anchor_matches=255,training_photo_reads=255,levels=levels)


def budget(out):
    check(shutil.disk_usage(out).free>=10<<30, "Require 10 GiB free")
    check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=13<<30, "RSS guard")
    check("mlx.core" not in sys.modules, "Unexpected MLX")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    out = cli.parse_args().out
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    pin(Path(fit.__file__),"7a4280f54bbcf5ec0760a1a0c0fa757130516397cb5c2a2316a3f9a22e97c3f0")
    pin(BASE/"report.json",BASE_SHA)
    with ThreadPoolExecutor(2) as pool:
        scenes = dict(zip(ARCHIVES,pool.map(lambda s:prepare(s,out),ARCHIVES),strict=True))
    total = sum(p.stat().st_size for p in out.iterdir())
    check(total<2<<30, "2 GiB target limit")
    budget(out)
    fit.write(out/"report.json",dict(status="PASS",phase=566,source=digest(Path(__file__)),baseline=BASE_SHA,
              scenes=scenes,pillow=pillow,numpy=np.__version__,bytes=total,dev_reads=0,final_reads=0,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


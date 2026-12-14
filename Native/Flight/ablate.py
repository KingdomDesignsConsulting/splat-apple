"""Matched CPU diagnostic, no live viewer or GPU. Reuse reference.py's training-only scoring."""
import os
for _key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import reference as ref
from diagnose import check, digest

SERIES = {
    "raw": ("phase501-raw-20261214-200610", "c627c473fbe6581ef5efc4a2ac8081fa567aa9a8aedcd9ed2fab91404beab9c8"),
    "color": ("phase501-color-20261214-200631", "23507f0e67fe78828b751dfd83bfcd972fd5235f3d04466a28da52ea7b918103"),
    "dense": ("phase501-dense-20261214-200642", "9dd4338029586a05d445dbacfed2dd28c36ad5d824abb88b6da9b633b2e540f6")
}


def raster(binary, data, width, height, rotation, eye, lens):
    # Float64 perspective and explicit projected covariance, then round each RGB blend.
    view = (data[:, :3] - eye) @ rotation.T
    selected = (view[:, 2] > .01) & (data[:, 7] >= 1/255)
    q, rows = view[selected], data[selected].astype(float)
    ndc = q[:, :2]/q[:, 2:3]
    uv = ndc*lens[:2]+lens[2:]
    j = (rotation[0]-ndc[:, :1]*rotation[2])*(lens[0]/q[:, 2:3])
    k = (rotation[1]-ndc[:, 1:2]*rotation[2])*(lens[1]/q[:, 2:3])

    def bilinear(a, b):
        return ((a*b*rows[:, 8:11]).sum(1) +
                ((a[:, [0,0,1]]*b[:, [1,2,2]] + b[:, [0,0,1]]*a[:, [1,2,2]])*rows[:, 12:15]).sum(1))

    cov = np.column_stack((bilinear(j,j)+.3, bilinear(j,k), bilinear(k,k)+.3))
    limit = np.minimum(128, 3.33*np.sqrt(cov[:, [0,2]]))
    visible = ((uv+limit >= 0) & (uv-limit <= (width-1,height-1))).all(1)
    idx = np.flatnonzero(visible)
    order = idx[np.argsort(-q[idx, 2], kind="stable")]
    ex, ey = limit[order].T
    a = 4*np.dot(ex, ey)
    b = 2*(ex+ey).sum()
    room = ref.LIMIT - len(order)
    scale = 1. if a+b <= room else 2*room/(b+np.sqrt(b*b+4*a*room))
    packet = np.column_stack((uv[order], cov[order], limit[order]*scale, rows[order, 4:8]))
    output = subprocess.run([str(binary), str(width), str(height)], input=packet.astype("<f8").tobytes(),
                            stdout=subprocess.PIPE, timeout=60, check=True).stdout
    n = width*height
    check(len(output) == 7*n, "Unexpected raster payload")
    rgb = np.frombuffer(output, np.uint8, count=n*3).reshape(height, width, 3)
    alpha = np.frombuffer(output, "<f4", offset=3*n)
    return rgb, dict(visible=len(order), clip_scale=float(scale), coverage=float(alpha.mean()),
                     coverage_half=float(np.mean(alpha >= .5)), uncovered=float(np.mean(alpha == 0)))


def compile_checked(directory):
    here = Path(__file__).resolve().parent
    binary = directory/"cpu"
    subprocess.run(["/usr/bin/clang++", "-std=c++17", "-O3", "-ffp-contract=off", str(here/"cpu.cpp"),
                    "-o", str(binary)], timeout=60, check=True)
    control = ref.fixture()
    observed, _ = raster(binary, control, *ref.SIZE, np.eye(3), np.zeros(3), ref.LENS)
    expected, _ = ref.render(control)
    check(np.array_equal(observed, expected), "Synthetic oracle differs")
    return binary


def evaluate(binary, directory, library, stage):
    name, pin = SERIES[stage]
    folder = ref.RESULTS/name
    report = json.loads(ref.preview.read_verified(folder/"report.json", pin, 32768))
    check(report["stage"] == stage and report["status"] == "PASS", "Changed fit provenance")
    records = []
    for scene in ("room", "kitchen"):
        info, = [s for s in report["scenes"] if s["scene"] == scene]
        read = ref.preview.read_verified
        points = np.frombuffer(read(folder/(scene+".bin"), info["binary"], 350000*64), "<f4").reshape(-1,16)
        cameras = json.loads(read(folder/(scene+".json"), info["cameras"], 1 << 20))
        for case, camera in zip((0, 2), ref.INPUTS[scene][3], strict=True):
            pose = np.array(cameras["poses"][camera])
            scale = 640 / cameras["width"]
            lens = np.array([*pose[12:14]*scale, (pose[14]+.5)*scale-.5,
                             (pose[15]+.5-cameras["height"]/2)*scale+179.5])
            rgb, proof = raster(binary, points, 640, 360, pose[:9].reshape(3,3), pose[9:12], lens)
            score = ref.score(scene, case, rgb, library)
            check(np.array_equal(lens, score["lens"]) and score["view"] == camera, "Changed optical target")
            name = f"{stage}-{scene}-{camera}.png"
            with (directory/name).open("xb") as f:
                Image.fromarray(rgb).save(f, format="PNG")
            records.append(dict(score, **proof, stage=stage, file=name, rgb_sha256=digest(rgb.tobytes())))
            print(name, score["old"]["psnr"], score["new"]["psnr"], score["new"]["ssim"], proof, flush=True)
    return records


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    engine = compile_checked(args.out)
    results = [item for stage in SERIES for item in evaluate(engine, args.out, args.library, stage)]
    check("mlx.core" not in sys.modules, "Unexpected MLX")
    sources = {p:digest(Path(__file__).with_name(p).read_bytes()) for p in
               ("ablate.py", "cpu.cpp", "reference.py", "diagnose.py")}
    with (args.out/"report.json").open("x") as f:
        json.dump(dict(status="PASS", scope="CPU training crop diagnostic", variants=SERIES, sources=sources,
                       synthetic_exact=True, dev_reads=0, final_reads=0, records=results), f, allow_nan=False)

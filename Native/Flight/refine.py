"""CPU-only visibility-residual update. Fit private RGB, opacity and radius in training cameras."""
import fit
import ablate
import subprocess
from pathlib import Path
import argparse
import sys
import os
import numpy as np
import json
from PIL import Image

def initialize(data, scene):
    # Suppress isolated large, weakly supported surfaces. Fill unrepresented
    # background directions with a trainable, low-frequency enclosing ellipsoid.
    n = 20000
    out = data.copy()
    local = out[:-n]
    radius = np.sqrt(local[:, 8:11].max(axis=1))
    scale = np.minimum(1, (.004 if scene == "kitchen" else .006) / radius)
    local[:, 8:] *= scale[:, None]**2
    local[:, 7] *= scale**.6
    idx = np.arange(n)
    z = (idx+.5)*2/n-1
    theta = idx*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    shell = out[-n:]
    shell[:] = 0
    shell[:, :3] = np.column_stack((r*np.cos(theta),r*np.sin(theta),z))*6
    shell[:, 4:7] = np.median(local[:, 4:7], axis=0)
    shell[:, 7] = .87
    shell[:, 8:11] = .18**2
    return out


def refine(scene, binary, out, steps, width):
    folder, pin = ablate.SERIES["dense"]
    root = fit.DATA / folder
    fit.check(fit.digest(root/"report.json") == pin, "Dense provenance")
    report = json.loads((root/"report.json").read_bytes())
    info, = [item for item in report["scenes"] if item["scene"] == scene]
    src, meta = root/(scene+".bin"), root/(scene+".json")
    fit.check(fit.digest(src)==info["binary"] and fit.digest(meta)==info["cameras"], "Dense identity")
    points = initialize(np.fromfile(src, "<f4").reshape(350000,16), scene)
    _, _, poses, _, frames = fit.load(scene, True)
    fit.check(poses.tolist() == json.loads(meta.read_bytes())["poses"], "Pose mismatch")
    h, w = frames.shape[1:3]
    height = round(h*width/w)
    poses[:, 12:14] *= [width/w, height/h]
    poses[:, 14:16] = (poses[:, 14:16]+.5)*[width/w,height/h]-.5
    # Uniform angular coverage in each shuffled pass, no special anchor treatment.
    rng = np.random.default_rng(20402)
    order = np.concatenate([rng.permutation(255) for _ in range(3)])[:steps]
    target = out/src.name
    with target.open("xb") as stream, subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=stream) as p:
        p.stdin.write(np.array([len(points),width,height,steps,5],"<i4").tobytes())
        p.stdin.write(points.tobytes())
        for pos, i in enumerate(order):
            rgb = Image.fromarray(frames[i]).resize((width,height), Image.Resampling.LANCZOS)
            p.stdin.write(poses[i].astype("<f4").tobytes())
            p.stdin.write((np.asarray(rgb,dtype="<f4")/255).tobytes())
            if (pos+1)%50 == 0:
                print(scene,pos+1,flush=True)
        p.stdin.close()
        fit.check(p.wait(timeout=120)==0,"Fit failed")
    raw = np.fromfile(target,"<f4").reshape(-1,16)
    fit.check(raw.shape == points.shape and np.isfinite(raw).all() and
              np.array_equal(raw[:,:3],points[:,:3]), "Output mismatch")
    with (out/meta.name).open("xb") as f:
        f.write(meta.read_bytes())
    print(scene,fit.digest(target),flush=True)
    return dict(scene=scene, rows=len(points), binary=fit.digest(target), cameras=info["cameras"],
                train_targets=255, raw_reads=0, training_reads=255, dev_reads=0, final_reads=0, order=order.tolist())


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--steps",type=int,default=255,choices=range(1,766))
    cli.add_argument("--width",type=int,default=256,choices=(192,256,384))
    cli.add_argument("--library",required=True,type=Path)
    args=cli.parse_args()
    out=args.out
    out.mkdir(mode=0o700)
    exe=out/"learn"
    src=Path(__file__).with_name("learn.cpp")
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3",str(src),"-o",str(exe)],check=True,timeout=60)
    records=[refine(s,exe,out,args.steps,args.width) for s in ("room","kitchen")]
    receipt=out/"report.json"
    fit.write(receipt,dict(status="PASS",stage="refine",script=fit.digest(Path(__file__)),
              learner=fit.digest(src),source=ablate.SERIES["dense"],width=args.width,steps=args.steps,scenes=records))
    ablate.SERIES["refine"]=(out.resolve(),fit.digest(receipt))
    renderer=ablate.compile_checked(out)
    scores=ablate.evaluate(renderer,out,args.library,"refine")
    fit.check("mlx.core" not in sys.modules,"Unexpected GPU library")
    fit.write(out/"scores.json",dict(status="PASS",report=fit.digest(receipt),records=scores))

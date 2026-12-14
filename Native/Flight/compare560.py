"""Compare two signed Flight builds on the same scene and camera path."""
import argparse
import base64
import json
import os
from pathlib import Path
from hashlib import sha256

import numpy as np

import reference

def read(path):
    return json.loads(path.read_bytes()), sha256(path.read_bytes()).hexdigest()

def run(root):
    record, pin = read(root / "receipt.json")
    stats, stats_pin = read(root / "frames/stats.json")
    if not (record["status"] == "PASS" and record["lock_events"][-1]["event"] == "owner_closed"
            and stats_pin == record["stats_sha256"] and stats["width"] == 1280 and stats["height"] == 720
            and len(stats["poses"]) == len(stats["ms"]) == 180
            and len(stats["centerBGRA"]) == 24
            and stats["hashes"] == record["outputs"]["hashes"]):
        raise ValueError("Invalid signed motion evidence")
    return stats, pin

def pair(a, b, library):
    x, pin_a = run(a)
    y, pin_b = run(b)
    if (x["arm"],y["arm"]) != ("control","candidate") or any(
        x[k] != y[k] for k in ("scene","route","anchors","poses","points","width","height")
    ):
        raise ValueError("Unmatched scenes or trajectories")
    scores = []
    frames = {}
    for root, stats in ((a,x),(b,y)):
        for case, index in zip((0,2),stats["anchors"],strict=True):
            name = f"{index}.bgra"
            rgb = reference.decode(root / "frames" / name,stats["hashes"][name],(1280,720))
            # Exact two-by-two averaging aligns the sample centers at 640 × 360.
            small = rgb.reshape(360,2,640,2,3).mean(axis=(1,3))
            row = reference.score(stats["scene"],case,small,library)
            scores.append(dict(arm=stats["arm"],case=case,psnr=row["new"]["psnr"],ssim=row["new"]["ssim"]))
        motion = []
        for blob in stats["centerBGRA"]:
            image = np.frombuffer(base64.b64decode(blob,validate=True),np.uint8).reshape(180,320,4)
            if not (image[:,:,3] == 255).all():
                raise ValueError("Invalid alpha")
            motion.append(image[:,:,:3].astype(np.float32))
        frames[stats["arm"]] = np.stack(motion)
    da, db = [np.diff(frames[arm],axis=0) for arm in ("control","candidate")]
    return dict(scene=x["scene"],route=x["route"],records=[pin_a,pin_b],anchors=scores,
                crops_rgb_mae=float(np.abs(frames["control"]-frames["candidate"]).mean()/255),
                motion_step_rgb_mae=[float(np.abs(d).mean()/255) for d in (da,db)],
                budgets=[dict(arm=s["arm"],p95_ms=s["p95_ms"],p99_ms=s["p99_ms"],wall_fps=s["fps"],
                              worst_ms=s["max_ms"],area=max(s["area"]),min_scale=min(s["attenuation"]),
                              allocated=max(s["allocated"]),rss=max(s["rss"])) for s in (x,y)])

if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    results = [pair(*p,args.library) for p in args.pair]
    with args.out.open("x") as stream:
        json.dump(dict(status="PASS",results=results),stream,allow_nan=False,indent=2)

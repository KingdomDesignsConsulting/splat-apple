"""Check actual prepared training cameras against COLMAP's CPU projection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse", type=Path, required=True)
    parser.add_argument("bundles", type=Path, nargs="+")
    args = parser.parse_args()
    recon = pycolmap.Reconstruction(str(args.sparse))
    train = {image.name: image for image in recon.images.values()}
    map_hash = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.sparse.glob("*.bin")
                if p.name in {"points3D.bin", "images.bin", "cameras.bin"}}
    for folder in args.bundles:
        report = json.loads((folder/"receipt.json").read_text())
        path = folder/"initial_state.npz"
        if report["map_sha256"] != map_hash or report["initial_state_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Input identity mismatch")
        with np.load(path,allow_pickle=False) as bundle:
            xyz = np.array([recon.point3D(int(pid)).xyz for pid in bundle["landmark_ids"]])
            normalized = bundle["means"].astype(np.float64)
            observed = set()
            worst = 0.
            total = 0
            for name, role, transform, k in zip(report["camera_order"],report["role_order"],
                                                bundle["W2C"],bundle["intrinsics"],strict=True):
                if role != "train":
                    continue
                image = train[name]
                observed.add(name)
                camera = recon.camera(image.camera_id)
                raw = image.cam_from_world() * xyz
                near = raw[:,2] > .1 * report["radius"]
                xy = camera.img_from_cam(raw[near])
                correct = xy * ([256/camera.width,192/camera.height]) - .5
                inside = (correct >= -.5).all(axis=1) & (correct < [255.5,191.5]).all(axis=1)
                predicted = normalized[near] @ transform[:3,:3].T + transform[:3,3]
                predicted = predicted[:,:2] / predicted[:,2,None] * k[:2] + k[2:]
                err = np.abs(predicted[inside] - correct[inside])
                if err.size:
                    worst = max(worst, float(err.max()))
                total += int(inside.sum())
            if observed != set(train) or total < 1000 or worst > 2e-4:
                raise ValueError(f"Real prepared camera gate failed: samples={total}, max-axis px={worst}")
            print(json.dumps(dict(seed=report["seed"],cameras=len(observed),projected_in_frame=total,
                                  max_axis_error_px=worst,gate_px=.0002)))
    

if __name__ == "__main__":
    main()

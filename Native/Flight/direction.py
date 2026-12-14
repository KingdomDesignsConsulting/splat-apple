"""CPU-only, training-split angular color predictability diagnostic, no image renderer."""
import fit
import argparse
import os
from pathlib import Path
import sys
import numpy as np

RIDGE = .25
MIN_FIT = 6


def estimates(points, poses, tracks, frames):
    # Predeclare the split before sampling. Both regressors use the same observations.
    n = len(points)
    h, w = frames.shape[1:3]
    gram = np.zeros((n, 4, 4))
    rhs = np.zeros((n, 4, 3))
    count = 0

    def samples(i):
        ix = tracks[i]
        pose = poses[i]
        uv, z = fit.project(points[ix], pose)
        good = (z > .01) & ((uv >= -.5) & (uv < (w-.5,h-.5))).all(axis=1)
        ix = ix[good]
        delta = pose[9:12] - points[ix]
        direction = delta / np.linalg.norm(delta,axis=1,keepdims=True)
        return ix, np.column_stack((np.ones(len(ix)), direction)), fit.sample(frames[i], uv[good])/255.

    withheld = list(range(2,255,5))
    for i in range(255):
        if i not in withheld:
            ix, design, color = samples(i)
            fit.check(len(ix)==len(np.unique(ix)), "Duplicated camera track")
            gram[ix] += design[:,:,None]*design[:,None,:]
            rhs[ix] += design[:,:,None]*color[:,None,:]
            count += len(ix)
    eligible = gram[:,0,0] >= MIN_FIT
    baseline = rhs[eligible,0,:] / gram[eligible,0,:1]
    prior = np.diag([0.,RIDGE,RIDGE,RIDGE])
    coefficients = np.linalg.solve(gram[eligible]+prior, rhs[eligible])
    lookup = np.cumsum(eligible)-1
    error = []
    per_view = []
    excluded = 0
    for i in withheld:
        ix, design, color = samples(i)
        mask = eligible[ix]
        excluded += int((~mask).sum())
        rows = lookup[ix[mask]]
        estimate = np.einsum("ni,nij->nj", design[mask],coefficients[rows])
        truth = color[mask]
        residual = np.stack((baseline[rows]-truth,np.clip(estimate,0,1)-truth),axis=1)
        fit.check(len(rows)>0 and np.isfinite(residual).all(), "Invalid evaluation")
        error.append(residual)
        per_view.append(dict(camera=i, samples=len(rows), **stats(residual)))
    fit.check(len(withheld)==len(per_view)==51, "Wrong split")
    return dict(fit_count=count, fit_cameras=204, withheld=51, eligible_points=int(eligible.sum()),
                excluded_test_samples=excluded, evaluated_samples=sum(map(len,error)), views=per_view,
                pooled=stats(np.concatenate(error)), wins=sum(x["gain_db"]>0 for x in per_view),
                mean_camera_gain_db=float(np.mean([x["gain_db"] for x in per_view])))


def stats(error):
    mse = np.square(error).mean(axis=(0,2))
    mae = np.abs(error).mean(axis=(0,2))
    psnr = -10*np.log10(np.maximum(1e-10,mse))
    return dict(mean_rgb_mae=mae.tolist(), mse=mse.tolist(), psnr=psnr.tolist(), gain_db=float(psnr[1]-psnr[0]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reports = {}
    for scene in fit.PINS:
        xyz, _, cameras, tracks, frames = fit.load(scene, True)
        reports[scene] = estimates(xyz,cameras,tracks,frames)
        print(scene, reports[scene]["pooled"],reports[scene]["wins"],flush=True)
        del frames
    fit.check("mlx.core" not in sys.modules, "Unexpected MLX")
    fit.write(args.out, dict(phase=543,status="PASS",script=fit.digest(Path(__file__)),
              inputs=fit.PINS, loader=fit.digest(Path(fit.__file__)), ridge=RIDGE,minimum_fit=MIN_FIT,
              training_targets=510,raw_reads=0,dev_reads=0,final_reads=0,scenes=reports,
              model_order=["constant","linear_unit_direction"],
              scope="Held-back training observations only. Geometry and tracks used all training cameras."))

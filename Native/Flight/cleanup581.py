"""Audit local geometry and test bounded cleanup against matched training crops."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import ablate
import fit
import reference

BASE_REPORT = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"
LOCAL_COUNT = 330000


def covariance(rows):
    diagonal = rows[:, 8:11]
    cross = rows[:, 12:15]
    a,b,c = diagonal.T
    d,e,f = cross.T
    return np.stack([a,d,e,d,b,f,e,f,c],axis=-1).reshape(-1,3,3).astype(float)


def write_cov(rows, cov):
    fit.check(np.isfinite(cov).all() and (np.linalg.eigvalsh(cov)[:,0] > 0).all(), "Invalid covariance")
    rows[:,8:11] = cov[:,(0,1,2),(0,1,2)]
    rows[:,12:15] = cov[:,(0,0,1),(1,2,2)]
    fit.check((np.linalg.eigvalsh(covariance(rows))[:,0] > 0).all(), "Float32 covariance lost definiteness")


def cleanup(rows, xyz, tracks):
    local = rows[:LOCAL_COUNT]
    track_count = np.bincount(np.concatenate(tracks),minlength=len(xyz))
    fit.check(len(track_count)==len(xyz) and np.min(track_count)>=2, "Inconsistent sparse tracks")
    nearest, linked = cKDTree(xyz).query(local[:,:3],k=6,workers=2)
    isolation = nearest[:,0]
    observed = track_count[linked]
    largest = np.sqrt(np.linalg.eigvalsh(covariance(local))[:,-1])
    # A proposal must be isolated, large relative to its neighboring landmarks,
    # and weakly supported by the observed landmark tracks.
    risk = (isolation > 0.008) & (isolation > .6*nearest[:,5]) & (np.max(observed,axis=1)<6)
    risk &= (largest > 0.004) & (local[:,7] > 0.025)
    suspects = np.flatnonzero(risk)
    order = np.argsort(-(isolation*largest*local[:,7])[suspects],kind="stable")
    suspects = suspects[order[:6000]]
    robust = rows.copy()
    robust[suspects,7] *= np.float32(.25)
    # For well-observed broad rows with a planar neighborhood, contract
    # just the covariance component along the least-variance surface normal.
    selected = np.flatnonzero((np.min(observed,axis=1)>=4) &
                              (isolation < 0.003) & (largest > 0.004))
    neighbors = xyz[linked[selected]]
    offsets = neighbors-np.mean(neighbors,axis=1,keepdims=True)
    values,vectors = np.linalg.eigh(np.swapaxes(offsets,1,2) @ offsets)
    planar = (values[:,0] < .045*values[:,1]) & (values[:,1] > 1e-8)
    selected = selected[planar][:12000]
    normals = vectors[planar][:12000,:,0]
    old_cov = covariance(rows[selected])
    normal_var = np.einsum("ni,nij,nj->n",normals,old_cov,normals)
    max_var = np.linalg.eigvalsh(old_cov)[:,-1]
    apply = normal_var > .5*max_var
    selected,normals,old_cov = selected[apply],normals[apply],old_cov[apply]
    shrink = np.eye(3)[None] - .25*normals[:,:,None]*normals[:,None,:]
    orient = rows.copy()
    block = orient[selected].copy()
    write_cov(block,shrink @ old_cov @ shrink)
    orient[selected] = block
    return robust,orient,dict(suspects=len(suspects),contracted=len(selected),
                              nearest_quantiles=np.quantile(isolation,[.5,.95,.99]).tolist(),
                              scale_quantiles=np.quantile(largest,[.5,.95,.99]).tolist())


def run_scene(scene, model, info, renderer, library):
    points = np.frombuffer(reference.preview.read_verified(
        model/(scene+".bin"),info["binary"],350000*64),"<f4").reshape(350000,16)
    raw = reference.preview.read_verified(model/(scene+".json"),info["cameras"],1<<20)
    camera = json.loads(raw)
    xyz,_,poses,tracks,_ = fit.load(scene,False)
    fit.check(np.array_equal(poses,camera["poses"]), "Camera calibration mismatch")
    robust,orient,summary = cleanup(points,xyz,tracks)
    shell = points.copy()
    shell[LOCAL_COUNT:,7] *= np.float32(.85)
    from PIL import Image
    measurements = []
    for arm,rows in (("control",points),("support",robust),("normal",orient),("shell",shell)):
        for case,i in zip((0,2),reference.INPUTS[scene][3],strict=True):
            p=poses[i].copy()
            adjusted=np.array([p[12]*640/camera["width"],p[13]*640/camera["width"],319.5,179.5])
            p[14:16] = (p[14:16]+.5-np.array([camera["width"],camera["height"]])/2)*640/camera["width"]+adjusted[2:4]
            adjusted[2:4]=p[14:16]
            rgb,proof=ablate.raster(renderer,rows,640,360,p[:9].reshape(3,3),p[9:12],adjusted)
            score=reference.score(scene,case,rgb,library)["new"]
            with (renderer.parent/f"{scene}-{arm}-{case}.png").open("xb") as f:
                Image.fromarray(rgb).save(f,format="PNG")
            measurements.append(dict(arm=arm,case=case,psnr=score["psnr"],ssim=score["ssim"],**proof))
    return dict(scene=scene,domain="authenticated training anchors",stats=summary,measurements=measurements)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--library",type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(mode=0o700)
    model=fit.DATA/"phase501-refine-20261214-201332"
    report=json.loads(reference.preview.read_verified(model/"report.json",BASE_REPORT,1<<20))
    fit.check(report["status"]=="PASS","Invalid baseline")
    renderer=ablate.compile_checked(args.out)
    rows=[run_scene(info["scene"],model,info,renderer,args.library) for info in report["scenes"]]
    fit.write(args.out/"report.json",dict(status="PASS",source=fit.digest(Path(__file__)),baseline=BASE_REPORT,
                                         train_only=True,rows=rows))


if __name__=="__main__":
    main()

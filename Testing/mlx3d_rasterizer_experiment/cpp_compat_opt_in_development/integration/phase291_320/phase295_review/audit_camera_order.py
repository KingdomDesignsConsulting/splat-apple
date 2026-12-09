"""CPU geometric and trajectory diagnostics on an ordered Bonsai development control."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def geometry(views):
    centers, axes = [], []
    for v in views:
        w,x,y,z = np.array(v["qvec"])/np.linalg.norm(v["qvec"])
        rotation = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                             [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                             [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        centers.append(-rotation.T@np.array(v["tvec"]))
        axes.append(rotation[2])
    return np.array(centers),np.array(axes)


def stats(order,centers,axes,radius):
    a,b=order[:-1],order[1:]
    angles=np.rad2deg(np.arccos(np.clip(np.sum(axes[a]*axes[b],axis=1),-1,1)))
    distances=np.linalg.norm(centers[a]-centers[b],axis=1)/radius
    contiguous=[len(list(g))+1 for flag,g in itertools.groupby(angles<=10) if flag]
    return dict(edges=len(a),median_angle_deg=float(np.median(angles)),p90_angle_deg=float(np.quantile(angles,.9)),
                median_center_distance_over_radius=float(np.median(distances)),fraction_edges_at_most_10deg=float(np.mean(angles<=10)),
                longest_run_views_edge_at_most_10deg=max([1]+contiguous))


def audit(protocol,folder):
    records=json.loads(protocol.read_text())["views"]
    train=sorted((r for r in records if r["role"]=="train"),key=lambda v:v["name"])
    dev=sorted((r for r in records if r["role"]=="dev"),key=lambda v:v["name"])
    names=[v["name"] for v in train]
    dev_names=[v["name"] for v in dev]
    centers,axes=geometry(train)
    _,dev_axes=geometry(dev)
    dev_train_angle=np.rad2deg(np.arccos(np.clip(dev_axes@axes.T,-1,1)))
    radius=np.linalg.norm(centers-centers.mean(axis=0),axis=1).max()
    order=np.arange(600)%len(train)
    out=dict(protocol_sha256=sha(protocol),sorted=stats(order,centers,axes,radius),runs=[])
    for f in sorted(folder.glob("*_dynamic-frozen.json")):
        data=json.loads(f.read_text())
        seed=data["job"]["seed"];result=data["result"]
        assert data["status"]=="PASS"
        assert [r["view"] for r in result["steps"]]==[names[i] for i in order]
        rng=np.random.default_rng(seed)
        perm=np.r_[rng.permutation(90),90,rng.permutation(np.arange(91,255))]
        shuffled=perm[order]
        assert perm[90]==90 and np.array_equal(np.bincount(shuffled),np.bincount(order))
        losses=np.array([s["loss"] for s in result["steps"]])
        e=[r["step"] for r in result["events"] if r["step"]<600]
        differences=[float(losses[t:t+5].mean()-losses[t-5:t].mean()) for t in e]
        rows=[]; previous=result["initial"]["per_view"]
        for point in result["curve"]:
            step=point["step"]
            now=point["metrics"]["per_view"]
            assert [r["name"] for r in now]==[r["name"] for r in previous]==dev_names
            dpsnr=np.array([a["psnr"]-b["psnr"] for a,b in zip(now,previous)])
            dssim=np.array([a["ssim"]-b["ssim"] for a,b in zip(now,previous)])
            near=dev_train_angle[:,order[step-60:step]].min(axis=1)
            rank=np.argsort(near)
            rows.append(dict(step=step,loss_mean=float(losses[step-60:step].mean()),
                             dev_psnr=point["metrics"]["psnr"],dev_ssim=point["metrics"]["ssim"],
                             dev_improved=int(np.sum(dpsnr>0)),dev_ssim_improved=int(np.sum(dssim>0)),
                             recent_near5_minus_far5_db=float(dpsnr[rank[:5]].mean()-dpsnr[rank[-5:]].mean()),
                             recent_angle_vs_delta_pearson=float(np.corrcoef(near,dpsnr)[0,1])))
            previous=now
        out["runs"].append(dict(seed=seed,report_sha256=sha(f),shuffled=stats(shuffled,centers,axes,radius),
                                endpoint_db_range=[min(v["psnr"] for v in previous),max(v["psnr"] for v in previous)],
                                five_step_loss_difference_after_edit=dict(zip(map(str,e),differences)),
                                cycle_mean_loss=[float(losses[k:k+255].mean()) for k in [0,255,510]],
                                cycle_prefix90_loss=[float(losses[k:k+90].mean()) for k in [0,255,510]],windows=rows))
    assert len(out["runs"])==3
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("protocol",type=Path);p.add_argument("artifacts",type=Path)
    args=p.parse_args();print(json.dumps(audit(args.protocol,args.artifacts),indent=2,allow_nan=False))

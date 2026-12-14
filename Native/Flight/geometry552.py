"""Phase 552 independent, sealed, training geometry only. Writes aggregate grids only."""
import argparse
from collections import defaultdict,Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import struct
import sys

for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

DOC = Path(__file__).resolve().parents[2] / (
    "Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320")
sys.path.insert(0, str(DOC))
import audit_phase475_room as audit
from audit_phase475_room import check,digest,verified_json

PINS = ("9ecfdd86a7cf34e3b48d907fbf77bfc9821dc166f88c4d8d34bdd3a01ee94be3",
        "faa5b7b6e9005488f6181976eed77d418e373cc9ace84956b0fb02eb9fb67114")
P496 = "34f6d93a40193e1baf557cae2841e9430de4edd54d28971ac3f5d861d715809e"



def grids(points, a, b, f, c):
    labels = []
    for w in (.25,.5,.75):
        eye = -(1-w)*a[0].T@a[1] - w*b[0].T@b[1]
        u,_,vt = np.linalg.svd((1-w)*a[0]+w*b[0])
        rotation = u@vt
        check(np.linalg.det(rotation)>0,"Rotation")
        view = (points-eye)@rotation.T
        xy = f*view[:,:2]/view[:,2:]+c
        rc = np.floor(4*xy/[1557,1038]).astype(int)
        visible = ((rc>=0)&(rc<4)).all(axis=1)&(view[:,2]>0)
        labels.append(np.where(visible,rc[:,0]+4*rc[:,1],-1))
    labels.append(np.where((labels[0]==labels[1]) & (labels[2]==labels[1]),labels[1],-1))
    result = {}
    for name,row in zip(("25","50","75","stable"),labels,strict=True):
        grid = np.bincount(row[row>=0],minlength=16)
        outside = int(grid[:-1].sum())
        breadth = int((grid[:-1]>=5).sum())
        result[name] = dict(grid=grid.reshape(4,4).tolist(),outside_cell_15=outside,other_cells_ge5=breadth,
                            passed=outside>=29 and breadth>=3)
    return result


def test(folder,receipt,pin,db,names,counts):
    ctl = verified_json(receipt,pin)
    ref = ctl["candidate"]
    model = folder/"sparse/0"
    check(ctl["status"]=="PASS" and all(ctl["gates"].values()) and ctl["scope"]=="serialized_geometry"
          and ctl["database_sha256"]==audit.DB and ctl["split_sha256"]==audit.SPLIT
          and ref["registered"]==255 and ref["phase"]=="475F" and ref["points"]==76919,"Map lineage")
    def seal():
        check(digest(model.parent.parent/"receipt.json")==ref["receipt_sha256"] and
              {k:digest(model/(k+".bin")) for k in audit.FILES}==ref["sha256"],"Map changed")
    seal()
    poses,obs = audit.observations(model,db,names,counts)
    xyz,tracks,_,rows = audit.points(model,obs)
    check(len(poses)==255 and len(xyz)==ref["points"] and len(obs)==ref["observations"],"Map cardinality")
    metadata = verified_json(audit.HERE/"phase325_room_metadata_split.json",audit.SPLIT)["views"]
    check(metadata[300]["role"]=="dev" and metadata[300]["name"] not in names.values(),"Unexpected role")
    ids = {n:i for i,n in names.items()}
    a,b = [ids[metadata[k]["name"]] for k in (299,301)]
    common = sorted(p for p,t in tracks.items() if {a,b}<=t)
    n,_,camera,w,h,*k = struct.unpack("<QiiQQ4d",(model/"cameras.bin").read_bytes())
    check((n,camera,w,h)==(1,1,1557,1038) and k==ref["intrinsics"],"Camera")
    f,c = np.split(np.array(k),2)
    good,rays = defaultdict(set),defaultdict(list)
    shared = set(common)
    for i,pairs in rows.items():
        choices = [(p,j) for p,j in pairs if p in shared]
        if not choices:
            continue
        cols,buf = db.execute("SELECT cols,data FROM keypoints WHERE image_id=?",(i,)).fetchone()
        measured = np.frombuffer(buf,"<f4").reshape(-1,cols)[[j for _,j in choices],:2].astype(float)
        R,t = poses[i]
        cam = np.array([xyz[p] for p,_ in choices])@R.T+t
        residual = np.linalg.norm(f*cam[:,:2]/cam[:,2:]+c-measured,axis=1)
        for j in np.flatnonzero((cam[:,2]>0)&(residual<=2)):
            pid = choices[j][0]
            good[pid].add(i)
            if i in (a,b):
                ray = R.T@np.r_[(measured[j]-c)/f,1.]
                rays[i,pid].append(ray/np.linalg.norm(ray))
    rejected = Counter(dict(no_third=0,pair_projection=0,parallax=0,third_projection=0))
    accepted = []
    for pid in common:
        if len(tracks[pid])<3:
            rejected["no_third"]+=1
        elif not {a,b}<=good[pid]:
            rejected["pair_projection"]+=1
        elif all(abs(u@v)>np.cos(np.deg2rad(1.5)) for u in rays[a,pid] for v in rays[b,pid]):
            rejected["parallax"]+=1
        elif len(good[pid])<3:
            rejected["third_projection"]+=1
        else:
            accepted.append(pid)
    def profile(pids):
        return grids(np.array([xyz[p] for p in pids]).reshape(-1,3),poses[a],poses[b],f,c)
    actual = profile(accepted)
    seal()
    return dict(audit=pin,shared=len(common),qualifying=len(accepted),rejected=dict(rejected),grids=actual,
                upper_bound_all_shared=profile(common),
                status="PASS" if all(v["passed"] for v in actual.values()) else "INSUFFICIENT")


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="Original immutable training database directory")
    parser.add_argument("--models", nargs=2, type=Path, required=True, help="First and repeat F refinement roots")
    parser.add_argument("--audits", nargs=2, type=Path, required=True, help="Matching independent geometry audits")
    parser.add_argument("--control", type=Path, required=True, help="Original 496 support receipt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ORIGINAL = args.original.resolve(strict=True)
    DB = ORIGINAL / "training.db"
    MAPS = zip(args.models, args.audits, PINS, strict=True)
    check(digest(Path(audit.__file__))=="129a890696bbe6eafc728a2d7f6b8d34e2cbb33662c453b82029f47cc7116256",
          "Audit reader")
    prior = verified_json(args.control,P496)
    check(digest(DB)==audit.DB and prior["database_sha256"]==audit.DB,"Database identity")
    with closing(sqlite3.connect(DB.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        names,counts = audit.inputs(ORIGINAL,db)
        reports = [test(*record,db,names,counts) for record in MAPS]
    check(digest(DB)==audit.DB and all(reports[0][k]==prior[k] for k in
          ("shared","qualifying","rejected","grids","status")),"P496 replay")
    for entry in reports:
        for key in ("grids","upper_bound_all_shared"):
            print(key,[(k,v["outside_cell_15"],v["other_cells_ge5"]) for k,v in entry[key].items()])
    with args.out.open("x") as stream:
        json.dump(dict(phase=552,status="PASS",eligibility="DEFER" if all(
                  row["status"] == "INSUFFICIENT" for row in reports) else "REQUIRES_REVIEW",script=digest(Path(__file__)),database=audit.DB,
                  split=audit.SPLIT,control=P496,maps=reports,image_reads=0,development_reads=0,
                  final_reads=0,scope="Each training map evaluated separately. Upper bounds confer no eligibility."),
                  stream,indent=2,allow_nan=False)

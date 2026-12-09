"""Audit a locally archived map without loading private model weights or running training."""
import argparse
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pycolmap

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def verify(condition, message):
    if not condition:
        raise ValueError(message)

def audit(archive,scene):
    raw=archive/"dec04_reconstruction_v2"
    sparse=raw/"sparse/0"
    split_path=archive/"dec04_split_v1/split.json"
    split=read(split_path)
    summary=read(raw/"summary.json")
    protocol=read(raw/"protocol.json")
    poses=read(archive/"dec04_localization_v1/poses.json")
    train={r["name"] for r in split["images"] if r["split"]=="train"}
    held={r["name"] for r in split["images"] if r["split"]=="final"}
    hashes={name:sha(sparse/name) for name in summary["model_hashes"]}
    verify(hashes==summary["model_hashes"]==poses["frozen_map"],"Map hashes")
    verify(sha(split_path)==poses["split_sha256"]==protocol["split_sha256"],"Split hash")
    verify(set(protocol["training_only"])==train and set(poses["poses"])==held,"Split roles")
    verify(set(p.name for p in (raw/"images_2").iterdir() if not p.name.startswith("."))==train,"Staged train registry")
    for r in split["images"]:
        verify(sha(scene/"images_2"/r["name"])==r["sha256"],"Photo identity")
        if r["name"] in train:
            verify(sha(raw/"images_2"/r["name"])==r["sha256"],"Staged photo identity")
    db=raw/"training.db"
    verify(sha(db)==summary["database_sha256"],"Database hash")
    rec=pycolmap.Reconstruction(str(sparse))
    names={i:image.name for i,image in rec.images.items()}
    verify(set(names.values())==train,"Map registry")
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as con:
        verify(dict(con.execute("SELECT image_id,name FROM images"))==names,"Database registry")
        pairs={}
        for table in ("matches","two_view_geometries"):
            pair_ids=[r[0] for r in con.execute("SELECT pair_id FROM "+table)]
            verify(all(a in names and b in names for a,b in (divmod(pid,2147483647) for pid in pair_ids)),"Pair registry")
            pairs[table]=len(pair_ids)
        keypoints=dict(con.execute("SELECT image_id,rows FROM keypoints"))
        verify(set(keypoints)==set(names),"Keypoint registry")
        descriptors=dict(con.execute("SELECT image_id,rows FROM descriptors"))
        verify(descriptors==keypoints,"Descriptor registry")
    camera=rec.camera(next(iter(rec.cameras)))
    verify(camera.model.name=="PINHOLE","Unexpected distortion")
    for pose in poses["poses"].values():
        verify((pose["width"],pose["height"])==(camera.width,camera.height) and np.array_equal(camera.params,pose["params"]) and pose["model"]=="PINHOLE","Inconsistent localization intrinsics")
        verify(np.isfinite(pose["tvec"]).all() and abs(np.linalg.norm(pose["qvec"])-1)<1e-10,"Localization pose")
    features={}
    for i,image in rec.images.items():
        verify(len(image.points2D)==keypoints[i],"Keypoint row count mismatch")
        features[i]=np.array([int(p.point3D_id) if p.has_point3D() else -1 for p in image.points2D])
    observations=0
    with (sparse/"points3D.bin").open("rb") as f:
        n,=struct.unpack("<Q",f.read(8))
        for j in range(n):
            pid,=struct.unpack("<Q",f.read(8)); f.seek(35,1)
            length,=struct.unpack("<Q",f.read(8))
            track=np.frombuffer(f.read(length*8),"<i4").reshape(-1,2)
            for i,k in track:
                verify(i in features and 0<=k<len(features[i]) and features[i][k]==pid,"Invalid track backlink")
                features[i][k]=-2
            observations+=length
        verify(not f.read(1) and not any(np.any(a>=0) for a in features.values()),"Unvisited observations")
    original_centered_k=[camera.params[0],camera.params[1],camera.width/2,camera.height/2]
    verify(np.allclose(camera.params,original_centered_k,rtol=0,atol=1e-12),"Off-center camera")
    return dict(registered=len(names), map_points=n, observations=observations, reserved=len(held),
                reserved_in_map=len(held&set(names.values())), db_pair_rows=pairs, photo_hashes_checked=len(split["images"]),
                staged_training_hashes_checked=len(train), intrinsics=camera.params.tolist(), dimensions=[camera.width,camera.height],
                pnp_inlier_range=[min(p["inliers"] for p in poses["poses"].values()),max(p["inliers"] for p in poses["poses"].values())],
                split_sha256=sha(split_path), db_sha256=summary["database_sha256"], map_sha256=hashes, poses_sha256=sha(archive/"dec04_localization_v1/poses.json"))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("scene",type=Path)
    args=p.parse_args();print(json.dumps(audit(args.archive,args.scene),indent=2))

"""Rebuild Gaussian evaluation metadata and audit an optional local triangle study."""
import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from phase166_scene_inputs import view
from qualification_common import HERE, command, digest, write_report
from run_phase231_foundation import frame_identity, selected


def gaussian():
    fixtures=[]
    for count,w,h in ((12,128,96),(20,256,192)):
        for i,scene in enumerate(("fern","bonsai")):
            cfg,_,rows,_=selected(scene,count)
            identity,files,_=frame_identity(scene,count)
            views=[]
            for index,row in enumerate(rows):
                cam=view(row,cfg,w,h,SimpleNamespace(array=np.asarray),np)
                views.append(dict(id=row["id"],name=row["name"],split="held" if index%4==3 else "train",
                                  intrinsics=[cam.fx,cam.fy,cam.cx,cam.cy],w2c=cam.W2C.tolist(),
                                  original_intrinsic=row["intr"],sha256=files[row["name"]]))
            fixtures.append(dict(scene=scene,width=w,height=h,seed=20401+i,views=views,asset_sha=identity,
                                 sparse_sha={k:files[k] for k in ("cameras.bin","images.bin","points3D.bin")},
                                 normalization=dict(centroid=cfg["centroid"],scale=cfg["scale"]),
                                 camera_policy="centered pinhole using original fx/fy",
                                 map_policy="supplied COLMAP map with no audited train-only reconstruction",
                                 sampler="selected training rows in recorded order, cycling",
                                 resize="Pillow RGB Lanczos",background=[0,0,0],mask=None))
    return dict(fixtures=fixtures,initial_log_scale=-2.9,initial_opacity_logit=-.25,sh=0,
                objective="0.8 L1 + 0.2 DSSIM",metrics="unmasked RGB mean per-view PSNR and frozen zero-padded SSIM",
                baseline="543c2c1698e558f93693e7033cae28abcce5ee32",
                fixture_config_sha=digest(HERE/"phase166_scene_manifest.json"))


def colmap_names(path):
    with path.open("rb") as stream:
        count=struct.unpack("<Q",stream.read(8))[0]
        names=set()
        for _ in range(count):
            if len(stream.read(64))!=64:
                raise ValueError("Short COLMAP image record")
            name=bytearray()
            while (c:=stream.read(1))!=b"\0":
                if not c or len(name)>1024:
                    raise ValueError("Malformed COLMAP image name")
                name.extend(c)
            names.add(name.decode())
            n=struct.unpack("<Q",stream.read(8))[0]
            stream.seek(24*n,1)
        if len(names)!=count or stream.read(1):
            raise ValueError("COLMAP map inventory mismatch")
        return names


def triangle(root,zstd):
    d=root/"pruning_diagnostics"
    source=root/"diagnostics/dec04_heldout"
    def read(name):
        return json.loads((d/name).read_text())
    split_path=d/"dec04_split_v1/split.json"
    split=read("dec04_split_v1/split.json")
    data={v["name"]:v for v in split["images"]}
    train={n for n,row in data.items() if row["split"]=="train"}
    final={n for n,row in data.items() if row["split"]=="final"}
    if (len(train),len(final))!=(255,37) or len(data)!=292 or train & final:
        raise ValueError("Unexpected split")
    dataset=read("dec04_dataset_v2/summary.json")
    reconstruction=read("dec04_reconstruction_v2/summary.json")
    pose_path=d/"dec04_localization_v1/poses.json"
    poses=read("dec04_localization_v1/poses.json")
    sparse=d/"dec04_dataset_v2/sparse/0"
    if colmap_names(sparse/"images.bin")!=train or set(poses["poses"])!=final:
        raise ValueError("Training map or PnP view identities differ")
    if poses["split_sha256"]!=digest(split_path):
        raise ValueError("Localization belongs to a different split")
    actual_model={k:digest(sparse/k) for k in dataset["model_hashes"]}
    if actual_model!=dataset["model_hashes"]:
        raise ValueError("Actual sparse map differs")

    sampler=[]
    sampler_sha={}
    for run in ("dec04_train_smoke_half_v1","dec04_train_smoke_resume_v1","dec04_train_main_v1",
                "dec04_train_main_v2","dec04_train_main_v3"):
        path=d/run/"steps_complete.json"
        if path.exists():
            records=json.loads(path.read_text())
        else:
            path=d/run/"steps.jsonl"
            records=[json.loads(x) for x in path.read_text().splitlines() if x]
        sampler_sha[run]=digest(path)
        sampler.extend(records)
    train_stems={Path(n).stem for n in train}
    if ([r["iteration"] for r in sampler]!=list(range(1,3001))
            or {r["camera"] for r in sampler}!=train_stems
            or not all({r["camera"] for r in sampler[i:i+255]}==train_stems for i in range(0,2746,255))):
        raise ValueError("Training sampler included wrong views or iterations")

    base=d/"dec04_train_main_v3/resume_3000.pt"
    evaluation=d/"dec04_train_main_v3/preprune_3000.pt"
    delta=d/"dec04_checkpoint_delta_v1/preprune_3000.from_resume.zst"
    expected=(
        "4aaddefebd1e23ef708835eb9b23e263e43f25418922ad18dee8ee577f3c0af3",
        "547d7543178115bd0f8b21545b9004fa73940198ec346db70193db7c45475763",
        "f5c405bfdfe192a8c14bf1c8eef83ba1ab4b41703e87aedefc6e61c90f1cd2f8",
    )
    if tuple(digest(p) for p in (base,delta,evaluation))!=expected:
        raise ValueError("A checkpoint source identity differs")
    with TemporaryDirectory(prefix="splat-triangle-recovery-231-") as tmp:
        restored=Path(tmp)/"preprune_3000.pt"
        if command([zstd,"-d","--long=27","--patch-from="+str(base),delta,"-o",restored],cwd=root)[0]:
            raise RuntimeError("Checkpoint reconstruction failed")
        if digest(restored)!=expected[-1]:
            raise ValueError("Reconstructed evaluation checkpoint bytes differ")

    first=read("dec04_eval_v1/summary.json")
    repeat=read("dec04_eval_repeat_v1/summary.json")
    if first!=repeat or first["checkpoint_sha256"]!=expected[-1]:
        raise ValueError("Existing evaluation outputs disagree")
    panels={p.name:digest(p) for p in (d/"dec04_eval_v1").glob("*.png")}
    repeat_panels={p.name:digest(p) for p in (d/"dec04_eval_repeat_v1").glob("*.png")}
    groups=first["results"]
    diagnostics=set(groups["train_fixed_12"]["per_camera"])
    if (len(panels)!=6 or panels!=repeat_panels or len(diagnostics)!=12 or not diagnostics<=train
            or set(groups["final"]["per_camera"])!=final):
        raise ValueError("Existing evaluation images or view coverage differ")
    return dict(status="PASS",split_sha=digest(split_path),poses_sha=digest(pose_path),
                evaluator_sha=digest(source/"evaluate.py"),sampler_source_sha=digest(source/"sampler_audit.py"),
                seed=0,split_seed=split["seed"],camera_schedule_sha=sampler_sha,
                groups={key:dict(ids=[data[n]["image_id"] for n in sorted(names)],
                    photos_sha={n:data[n]["sha256"] for n in sorted(names)})
                    for key,names in (("train",train),("diagnostic_train",diagnostics),("final",final))},
                final_pose_records=poses["poses"],sparse_sha=actual_model,
                reconstruction_map_sha=reconstruction["model_hashes"],database_sha=reconstruction["database_sha256"],
                images_sha=panels,metrics={k:{m:v["mean"][m] for m in ("psnr","ssim","lpips")} for k,v in groups.items()},
                checkpoints=dict(resume=expected[0],patch=expected[1],evaluation=expected[2]),
                evaluation_sha=digest(d/"dec04_eval_v1/summary.json"),
                evaluator_settings="PINHOLE, black background, full-frame clamped RGB, half-size supplied images, LPIPS VGG v0.1",
                scope="Same acquisition. Independent PnP uses final photo pixels against a frozen training-only map.",
                promotion_comparison="BLOCKED: no matched 37-view production evaluation in located records")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--triangle-root",type=Path)
    parser.add_argument("--zstd",default="zstd")
    args=parser.parse_args()
    result=dict(gaussian=gaussian())
    if args.triangle_root:
        result["triangle_bonsai"]=triangle(args.triangle_root.resolve(),args.zstd)
    write_report(args.out,result)
    print("WROTE",args.out,flush=True)

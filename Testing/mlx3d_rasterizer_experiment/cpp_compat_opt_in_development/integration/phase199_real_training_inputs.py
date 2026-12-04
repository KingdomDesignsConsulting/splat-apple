"""Bounded COLMAP source-image training fixtures. Raw assets stay local."""
import hashlib
from pathlib import Path
import struct

from phase166_scene_inputs import asset_root, colmap, load_manifest, view
from qualification_common import digest


DATA_ROOT = {"fern":"splat-apple/data/nerf_llff_data/fern","bonsai":"Scenes/360_v2/bonsai"}


def registered_files(name):
    root=asset_root()/DATA_ROOT[name]
    cfg=load_manifest()[name]
    sparse=root/"sparse/0"
    chosen=[cfg["trajectory"][i] for i in (0,1,5)]
    poses={row["id"]:row for row in colmap(sparse)}
    local={p.stem.lower():p for p in (root/"images").iterdir() if p.is_file()}
    images=[local[Path(poses[i]["name"]).stem.lower()] for i in chosen]
    return cfg,sparse,[poses[i] for i in chosen],images


def asset_identity(name):
    _,sparse,poses,images=registered_files(name)
    paths=[sparse/f"{stem}.bin" for stem in ("points3D","images","cameras")]+images
    hashes={p.name:digest(p) for p in paths}
    identity=hashlib.sha256(repr(sorted(hashes.items())).encode()).hexdigest()
    return identity,hashes,[row["id"] for row in poses]


def fixture(mx,np,name,seed):
    from PIL import Image
    from mlx_gs.core.gaussians import init_gaussians_from_pcd

    cfg,sparse,poses,images=registered_files(name)
    points=[]
    format="<QdddBBBdQ"
    with (sparse/"points3D.bin").open("rb") as handle:
        total=struct.unpack("<Q",handle.read(8))[0]
        if total>1_000_000:
            raise ValueError("Source fixture exceeds the bounded COLMAP reader")
        for _ in range(total):
            _,x,y,z,r,g,b,_,track=struct.unpack(format,handle.read(struct.calcsize(format)))
            points.append((x,y,z,r,g,b))
            handle.seek(8*track,1)
    values=np.asarray(points,dtype=np.float32)
    xyz=((values[:,:3]-np.asarray(cfg["centroid"]))*cfg["scale"]).astype(np.float32)
    w,h=48,36
    cameras=[view(row,cfg,w,h,mx,np) for row in poses]
    camera=cameras[0]
    pose=np.asarray(camera.W2C)
    p=xyz@pose[:3,:3].T+pose[:3,3]
    z=np.maximum(p[:,2],.01)
    x=camera.fx*p[:,0]/z+camera.cx
    y=camera.fy*p[:,1]/z+camera.cy
    visible=np.flatnonzero((p[:,2]>.1)&(x>=2)&(x<w-2)&(y>=2)&(y<h-2)&np.isfinite(p).all(axis=1))
    if len(visible)<64:
        raise ValueError("Too few initial source points in the first registered view")
    ids=np.sort(np.random.default_rng(seed).choice(visible,64,replace=False))
    original=init_gaussians_from_pcd(xyz[ids],np.clip(values[ids,3:]/255,.02,.98))
    params=dict(vars(original))
    params["scales"]=mx.full((64,3),-2.9,dtype=mx.float32)
    params["opacities"]=mx.full((64,1),-.25,dtype=mx.float32)
    targets=[]
    for path in images:
        with Image.open(path) as image:
            rgb=np.asarray(image.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),np.float32)/255
        targets.append(mx.array(rgb))
    return params,cameras,targets

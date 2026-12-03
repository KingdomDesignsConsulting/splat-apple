"""Read project Gaussian exports and calibrated COLMAP views without Torch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace

from qualification_common import ROOT, HERE, digest

MANIFEST = HERE/"phase166_scene_manifest.json"
FIELDS = {"means":("x","y","z"),"scales":("scale_0","scale_1","scale_2"),
          "quaternions":("rot_0","rot_1","rot_2","rot_3"),"opacities":("opacity",),
          "sh_coeffs":("f_dc_0","f_dc_1","f_dc_2")}


def asset_root():
    return Path(os.environ.get("SPLAT_SCENE_ROOT",ROOT.parent)).resolve()


def exact(stream, form):
    return struct.unpack(form,stream.read(struct.calcsize(form)))


def colmap(root):
    intrinsics={}
    with (root/"cameras.bin").open("rb") as stream:
        for _ in range(exact(stream,"<Q")[0]):
            identity,model,w,h=exact(stream,"<iiQQ")
            params=exact(stream,"<"+{0:"3d",1:"4d",2:"4d"}[model])
            fx,fy=params[:2] if model==1 else (params[0],params[0])
            intrinsics[identity]=(w,h,fx,fy,model)
    views=[]
    with (root/"images.bin").open("rb") as stream:
        for _ in range(exact(stream,"<Q")[0]):
            identity,*raw,camera=exact(stream,"<i7di")
            name=bytearray()
            for value in iter(lambda:stream.read(1),b"\0"):
                if not value:
                    raise EOFError("Truncated COLMAP image")
                name.extend(value)
            stream.seek(exact(stream,"<Q")[0]*24,1)
            views.append(dict(id=identity, q=raw[:4],t=raw[4:], name=name.decode(),intr=intrinsics[camera]))
    return sorted(views,key=lambda row:row["name"])


def ply_header(stream):
    if stream.readline().strip()!=b"ply" or stream.readline().strip()!=b"format binary_little_endian 1.0":
        raise ValueError("Expected a binary little-endian PLY export")
    count=None
    types=[]
    for _ in range(256):
        words=stream.readline().decode("ascii").split()
        if not words:
            raise ValueError("Truncated PLY header")
        if words[0]=="end_header":
            if not count or not set(sum(FIELDS.values(),())).issubset(types) or len(set(types))!=len(types):
                raise ValueError("Incomplete Gaussian vertex fields")
            return count,types
        if words[0]=="element":
            if words[1]!="vertex" or count is not None:
                raise ValueError("Only pure vertex exports are supported")
            count=int(words[2])
        if words[0]=="property":
            if count is None or len(words)!=3 or words[1] not in ("float","float32"):
                raise ValueError("Expected scalar float vertex fields")
            types.append(words[2])
    raise ValueError("PLY header too large")


def load_manifest():
    return json.loads(MANIFEST.read_text())


def read_scene(config,mx,np):
    root=asset_root()
    for relative,sha in config["sha256"].items():
        if digest(root/relative)!=sha:
            raise ValueError(f"Asset digest mismatch: {relative}")
    with (root/config["ply"]).open("rb") as stream:
        count,names=ply_header(stream)
        rows=np.fromfile(stream,dtype=[(name,"<f4") for name in names],count=count)
        if len(rows)!=count or count!=config["gaussians"] or stream.read(1):
            raise ValueError("Unexpected Gaussian PLY body length")
    data={}
    for dest,names in FIELDS.items():
        values=np.column_stack([rows[name] for name in names])
        data[dest]=mx.array(values[:,None,:] if dest=="sh_coeffs" else values)
    selected={r["id"]:r for r in colmap(root/config["colmap"])}
    return data,[selected[i] for i in config["trajectory"]]


def view(row, config, w, h, mx, np):
    s,x,y,z=row["q"]
    r=np.array([[1-2*(y*y+z*z),2*(x*y-s*z),2*(x*z+s*y)],
                [2*(x*y+s*z),1-2*(x*x+z*z),2*(y*z-s*x)],
                [2*(x*z-s*y),2*(y*z+s*x),1-2*(x*x+y*y)]])
    result=np.eye(4,dtype=np.float32)
    result[:3,:3]=r
    result[:3,3]=(r @ np.asarray(config["centroid"])+np.asarray(row["t"]))*config["scale"]
    ow,oh,fx,fy,_=row["intr"]
    if not np.isfinite(result).all() or not np.allclose(r @ r.T,np.eye(3),atol=1e-5):
        raise ValueError("Invalid COLMAP pose")
    return SimpleNamespace(W=w,H=h,fx=fx*w/ow,fy=fy*h/oh,cx=w/2,cy=h/2,
                           W2C=mx.array(result))


def inventory(root,config):
    result=dict(config)
    folder=root/config["colmap"]
    cameras=colmap(folder)
    if len(cameras)<12:
        raise ValueError("Insufficient registered cameras")
    offset=len(cameras)//4
    result["camera_count"]=len(cameras)
    result["trajectory"]=[cameras[i]["id"] for i in (*range(offset,offset+5),3*len(cameras)//4)]
    result["intrinsic_models"]=sorted({r["intr"][-1] for r in cameras})
    with (root/config["ply"]).open("rb") as stream:
        result["gaussians"]=ply_header(stream)[0]
    result["sha256"]={str(path.relative_to(root)):digest(path) for path in
                      (root/config["ply"],folder/"cameras.bin",folder/"images.bin")}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    configs=json.loads(args.config.read_text())
    result={name:inventory(asset_root(),config) for name,config in configs.items()}
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,sort_keys=True)
        stream.write("\n")

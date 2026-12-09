"""CPU input preparation only. The output manifest and NPZ are private."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unpack(f, fmt):
    record = struct.Struct("<" + fmt)
    return record.unpack(f.read(record.size))


def count(f, maximum):
    n, = unpack(f, "Q")
    require(0 < n <= maximum, "COLMAP count outside supported input size")
    return n


def pose(qvec, tvec):
    q = np.asarray(qvec, dtype=np.float64)
    t = np.asarray(tvec, dtype=np.float64)
    require(q.shape == (4,) and t.shape == (3,) and np.isfinite(t).all()
            and abs(np.linalg.norm(q) - 1) <= 1e-6, "Invalid W2C pose")
    a, b, c, d = q / np.linalg.norm(q)
    r = np.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)],
                  [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)],
                  [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])
    return r, t


def read_map(folder):
    cameras = {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(count(f, 4096)):
            key, model, w, h = unpack(f, "iiQQ")
            require(model == 1 and min(w,h) > 0 and key not in cameras, "Require unique PINHOLE cameras")
            cameras[key] = (np.array(unpack(f, "4d")), w, h)
        require(not f.read(1), "Trailing camera bytes")
    images = {}
    names = {}
    seen = {}
    xy_type = np.dtype([("xy","<f8",(2,)),("pid","<i8")])
    with (folder / "images.bin").open("rb") as f:
        for _ in range(count(f, 8192)):
            key, *qt, cam = unpack(f, "i7di")
            name = bytearray()
            while len(name) < 4096:
                byte = f.read(1)
                require(byte, "Truncated image name")
                if byte == b"\x00":
                    break
                name.extend(byte)
            else:
                raise ValueError("Oversize image name")
            name = name.decode()
            require(key not in images and name not in names and cam in cameras, "Invalid image identity")
            size, = unpack(f, "Q")
            require(size <= 1000000, "Oversize keypoint table")
            rows = np.fromfile(f, xy_type, count=size)
            require(len(rows) == size, "Truncated keypoints")
            images[key] = rows["pid"].copy()
            seen[key] = np.zeros(size, dtype=bool)
            names[name] = (pose(qt[:4],qt[4:]), cameras[cam])
        require(not f.read(1), "Trailing image bytes")
    point_ids = set()
    repeated_camera_observations = 0
    single_camera_tracks = 0
    with (folder / "points3D.bin").open("rb") as f:
        n = count(f, 1000000)
        xyz = np.empty((n,3),np.float64)
        rgb = np.empty((n,3),np.uint8)
        ids = np.empty(n,np.uint64)
        for j in range(n):
            key, x,y,z, r,g,b, error, length = unpack(f,"QdddBBBdQ")
            require(key not in point_ids and 1 <= length <= 1000000, "Invalid landmark or track")
            point_ids.add(key)
            xyz[j] = (x,y,z)
            rgb[j] = (r,g,b)
            ids[j] = key
            track = f.read(8*length)
            require(len(track) == 8*length, "Truncated track")
            track_views = set()
            for image, pixel in struct.iter_unpack("<ii",track):
                require(image in images and 0 <= pixel < len(images[image])
                        and images[image][pixel] == key and not seen[image][pixel], "Inconsistent track/keypoint mapping")
                repeated_camera_observations += image in track_views
                track_views.add(image)
                seen[image][pixel] = True
            single_camera_tracks += len(track_views) < 2
        require(not f.read(1) and np.isfinite(xyz).all(), "Invalid landmark table")
    require(all(np.array_equal(seen[k], v >= 0) for k,v in images.items()), "Unpaired image observations")
    return names, xyz, rgb, ids, repeated_camera_observations, single_camera_tracks


def raster_intrinsics(intrinsics, image_size, output_size):
    """Convert COLMAP corner coordinates to the renderer's integer pixel centers."""
    iw, ih = image_size
    ow, oh = output_size
    require(min(iw,ih,ow,oh) > 0, "Invalid image dimensions")
    k = np.array(intrinsics, dtype=np.float64)
    require(k.shape == (4,) and np.isfinite(k).all() and np.min(k[:2]) > 0, "Invalid intrinsics")
    k *= [ow/iw,oh/ih,ow/iw,oh/ih]
    k[2:] -= 0.5
    return k


def prepare(args, output):
    protocol = json.loads(args.protocol.read_text())
    require(protocol["protocol_version"] == 1, "Unsupported evaluation protocol")
    hashes = {f: digest(args.sparse / f) for f in ("cameras.bin","images.bin","points3D.bin")}
    require(hashes == protocol["map_sha256"], "Map identity mismatch")
    settings = protocol["settings"]
    require(settings["size"] == [256,192] and settings["seeds"] == [20402,20403,20404]
            and settings["sampler"] == "cycle training records in filename order"
            and settings["objective_reference"] == "2aed0f9d5977ec06f3000fa606b9ffd6970b0906",
            "Unsupported benchmark settings")
    names, xyz, rgb, ids, repeats, single = read_map(args.sparse)
    require(single == 0, "Untriangulated single-camera landmark")
    views = protocol["views"]
    listed = [v["name"] for v in views]
    require(len(listed) == len(set(listed)) and all(Path(n).name == n and n not in ("",".","..") for n in listed),
            "Require unique base filenames")
    train = [v for v in views if v["role"] == "train"]
    dev = [v for v in views if v["role"] == "dev"]
    final = [v for v in views if v["role"] == "final"]
    require(train and dev and final and len(train)+len(dev)+len(final) == len(views), "Incomplete split")
    require([v["name"] for v in train] == sorted(v["name"] for v in train), "Unsorted training sampler")
    require(set(names) == {v["name"] for v in train}, "Sparse registration differs from training set")
    centers = []
    for v in train:
        name = v["name"]
        (r,t), (intr,w,h) = names[name]
        mr, mt = pose(v["qvec"], v["tvec"])
        require(np.allclose(mr,r,rtol=0,atol=1e-7) and np.allclose(mt,t,rtol=0,atol=1e-7),
                "Training pose differs from map")
        iw, ih = v["image_size"]
        require(np.allclose(intr * [iw/w,ih/h,iw/w,ih/h],v["intrinsics"],rtol=1e-7,atol=1e-6),
                "Training intrinsics differ from map")
        centers.append(-r.T @ t)
    center = np.mean(centers,axis=0)
    radius = np.max(np.linalg.norm(np.array(centers)-center,axis=1))
    require(np.isfinite(radius) and radius > 1e-8, "Degenerate training camera normalization")
    xyz = ((xyz-center)/radius).astype(np.float32)
    valid = np.zeros(len(xyz),dtype=bool)
    camera_matrices, intrinsics = [], []
    target_w, target_h = 256,192
    for v in train+dev:
        p = args.images / v["name"]
        require(digest(p) == v["sha256"], "Image identity mismatch")
        with Image.open(p) as image:
            require(list(image.size) == list(v["image_size"]), "Image dimensions differ")
        intr = raster_intrinsics(v["intrinsics"],v["image_size"],(target_w,target_h))
        r,t = pose(v["qvec"],v["tvec"])
        m = np.eye(4,dtype=np.float32)
        m[:3,:3] = r
        m[:3,3] = (r@center+t)/radius
        if v["role"] == "train":
            cam_xyz = xyz @ m[:3,:3].T + m[:3,3]
            z = np.maximum(cam_xyz[:,2],.01)
            x = intr[0]*cam_xyz[:,0]/z+intr[2]
            y = intr[1]*cam_xyz[:,1]/z+intr[3]
            valid |= (cam_xyz[:,2]>.1)&(x>=-.5)&(x<target_w-.5)&(y>=-.5)&(y<target_h-.5)
        camera_matrices.append(m)
        intrinsics.append(intr)
    candidates = np.flatnonzero(valid)
    require(len(candidates) >= 4096, "Insufficient training-visible landmarks")
    chosen = np.sort(np.random.default_rng(args.seed).choice(candidates,4096,replace=False))
    q = np.zeros((4096,4),np.float32)
    q[:,0] = 1
    out = output / "initial_state.npz"
    np.savez(out, means=xyz[chosen],scales=np.full((4096,3),-2.9,np.float32),
             opacities=np.full((4096,1),-.25,np.float32),quaternions=q,
             sh_coeffs=((np.clip(rgb[chosen].astype(np.float32)/255,.02,.98)-.5)/.28209479177387814)[:,None,:],
             landmark_ids=ids[chosen],W2C=np.stack(camera_matrices),intrinsics=np.array(intrinsics))
    record = dict(protocol_sha256=digest(args.protocol),map_sha256=hashes,seed=args.seed,
                  rows=len(xyz),eligible=len(candidates),selected=4096,train=len(train),dev=len(dev),
                  repeated_camera_observations=repeats, single_camera_tracks=single,
                  pixel_convention="COLMAP corner to integer raster center at output",
                  final_reads=0,normalization="train camera center mean and max radius",center=center.tolist(),
                  radius=float(radius),size=[target_w,target_h],initial_state_sha256=digest(out),
                  camera_order=[v["name"] for v in train+dev],role_order=["train"]*len(train)+["dev"]*len(dev),
                  sampler="cyclic training manifest order", numpy=np.__version__,
                  scope="CPU input preparation; physical execution and convergence pending")
    (output/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sparse","images","protocol","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(20402,20403,20404),required=True)
    args = p.parse_args()
    # The unique destination serves as the writer reservation. Only complete
    # bundles have a receipt, which is written last.
    args.output.mkdir()
    try:
        prepare(args,args.output)
    except BaseException:
        for name in ("initial_state.npz","receipt.json"):
            (args.output/name).unlink(missing_ok=True)
        args.output.rmdir()
        raise


if __name__ == "__main__":
    main()

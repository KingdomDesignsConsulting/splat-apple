"""Audit a training-only Room map and localize only the 15 frozen development poses."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

# Match the explicitly bounded CPU SIFT worker with bounded CPU BLAS.
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["VECLIB_MAXIMUM_THREADS"] = "3"
os.environ["OMP_NUM_THREADS"] = "3"

import numpy as np
import pycolmap

SPLIT_SHA = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
WHEEL_SHA = "6f1c0e6c7594caaa5fd3f556a01a349ddeb41f1c5b06579eeb51acb14395f606"
NEIGHBORS = 24
LOWE_RATIO_SQUARED = .64
QUERY_BLOCK = 192
MAX_ERROR = 4.
MIN_INLIERS = 50
MIN_INLIER_RATIO = .25
MIN_CELLS = 4
MIN_AXIS_SPAN = .15
SEED = 326


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def open_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def database_records(connection):
    return {name: (image_id, camera) for image_id, name, camera in
            connection.execute("select image_id, name, camera_id from images order by image_id")}


def table_array(connection, table, image_id, dtype, columns):
    row = connection.execute(f"select rows, cols, data from {table} where image_id=?", (image_id,)).fetchone()
    require(row is not None and 0 < row[0] <= 100000 and row[1] in columns,
            "Invalid feature dimensions")
    count, width, data = row
    values = np.frombuffer(data, dtype=dtype)
    require(values.size == count*width, "Feature blob dimensions differ")
    return values.reshape(count, width)


def verify_bindings(root, metadata, receipt_path):
    receipt = read(receipt_path)
    model = root/"sparse"/"0"
    db = root/"training.db"
    train = sorted(r["name"] for r in metadata["views"] if r["role"] == "train")
    expected = receipt["model_files_sha256"]
    require(str(receipt["phase"]) == "326" and receipt["status"] == "PASS" and
            receipt["phase325_manifest_sha256"] == SPLIT_SHA and
            [r["name"] for r in receipt["training_views"]] == train and
            receipt["registered_names"] == train and receipt["source_map_reads"] == 0
            and not receipt["source_pose_seed"] and receipt["heldout_image_reads"] == 0 and
            not db.with_name(db.name+"-wal").exists(), "Incomplete train-only map")
    require(db.is_file() and not db.is_symlink() and digest(db) == receipt["database_sha256"],
            "Frozen train database identity differs")
    require(set(expected) >= {"cameras.bin", "images.bin", "points3D.bin"} and
            set(expected) == {p.name for p in model.iterdir() if p.suffix == ".bin"} and
            all(Path(name).name == name and not (model/name).is_symlink()
                and digest(model/name) == sha for name, sha in expected.items()), "Frozen model identity differs")
    safe = root/"train_images"
    require({p.name for p in safe.iterdir()} == set(train) and
            all(not (safe/r["name"]).is_symlink() and digest(safe/r["name"]) == r["sha256"]
                for r in receipt["training_views"]), "Train staging bytes or cohort differs")
    return receipt, model, db


def audit_geometry(recon, connection, expected_names, expected_camera):
    entries = database_records(connection)
    require(set(entries) == set(expected_names) and len(entries) == 255, "DB contains held-out or missing views")
    images = {image.image_id: image for image in recon.images.values()}
    require(sorted(i.name for i in images.values()) == expected_names and
            all(i.has_pose and entries[i.name] == (i.image_id, i.camera_id) for i in images.values()),
            "Registered model/DB correspondence differs")
    require(len(recon.cameras) == 1, "Expected one trained calibration")
    camera = next(iter(recon.cameras.values()))
    require(camera.model.name == "PINHOLE" and np.isfinite(camera.params).all()
            and len(camera.params) == 4 and min(camera.params[:2]) > 0 and
            expected_camera == dict(id=camera.camera_id, model="PINHOLE", size=[camera.width,camera.height],
                                    params=camera.params.tolist()), "Trained calibration differs")

    # Validate raw pair IDs independently and include even pairs with zero matches.
    image_ids = set(images)
    pair_sizes = {}
    for table in ("matches", "two_view_geometries"):
        pairs = [row[0] for row in connection.execute(f"select pair_id from {table}")]
        require(all(0 < a < b and a in image_ids and b in image_ids
                    for a,b in (divmod(key, 2147483647) for key in pairs)),
                "Pair references held-out/invalid image")
        pair_sizes[table] = len(pairs)
    for table in ("keypoints", "descriptors"):
        require({row[0] for row in connection.execute(f"select image_id from {table}")} == image_ids,
                "Feature table image set differs")

    observed = {}
    expected_track = 0
    for identifier, image in images.items():
        rows = list(image.points2D)
        keypoint_count = connection.execute("select rows from keypoints where image_id=?", (identifier,)).fetchone()[0]
        descriptor_count = connection.execute("select rows from descriptors where image_id=?", (identifier,)).fetchone()[0]
        require(len(rows) == keypoint_count == descriptor_count, "Triangulation and feature index counts differ")
        for index, point in enumerate(rows):
            if point.has_point3D():
                observed[identifier, index] = point.point3D_id
                expected_track += 1
    distinct_cameras, used_observations = 0, 0
    for point_id, point in recon.points3D.items():
        require(np.isfinite(point.xyz).all() and math.isfinite(point.error), "Invalid triangulated point")
        cameras = set()
        for row in point.track.elements:
            key = row.image_id, row.point2D_idx
            require(observed.pop(key, None) == point_id, "Invalid or duplicate track backlink")
            cameras.add(row.image_id)
            used_observations += 1
        require(len(cameras) >= 2, "Landmark track has fewer than two training cameras")
        distinct_cameras += len(cameras)
    require(not observed and used_observations == expected_track and distinct_cameras > 0,
            "Unpaired landmarks in train model")
    return camera, dict(registered_images=len(images), points=len(recon.points3D),
                        observations=used_observations, distinct_camera_track_entries=distinct_cameras,
                        pair_rows=pair_sizes)


def descriptor_candidates(query, train):
    """Exact squared-L2 ratio and mutual rank with bounded matrix workspace."""
    query = query.astype(np.float32)
    train = train.astype(np.float32)
    if len(query) < 2 or len(train) < 2:
        return []
    query_norm, train_norm = (np.einsum("ij,ij->i", x,x) for x in (query,train))
    forward, reverse_q = [], np.full(len(train), -1)
    reverse_d = np.full(len(train), np.inf, dtype=np.float32)
    targets = np.arange(len(train))
    for start in range(0,len(query),QUERY_BLOCK):
        group = query[start:start+QUERY_BLOCK]
        distance = query_norm[start:start+len(group),None] + train_norm[None,:] - 2*(group@train.T)
        choices = np.argpartition(distance, 1, axis=1)[:,:2]
        idx = np.arange(len(group))
        d1, d2 = distance[idx,choices[:,0]], distance[idx,choices[:,1]]
        use = d1 < LOWE_RATIO_SQUARED * d2
        forward.extend(zip(start+idx[use],choices[use,0],d1[use],strict=True))
        reverse = np.argmin(distance, axis=0)
        best = distance[reverse,targets]
        better = best < reverse_d
        reverse_d[better] = best[better]
        reverse_q[better] = start+reverse[better]
    return [(int(q), int(t), float(d)) for q,t,d in forward if reverse_q[t] == q]


def triangulated(train, image):
    full = table_array(train, "descriptors", image.image_id, np.uint8, {128})
    rows = [(index,point.point3D_id) for index,point in enumerate(image.points2D) if point.has_point3D()]
    if len(rows) < 2:
        return np.empty((0,128),np.uint8), np.empty(0,np.uint64)
    indices, points = zip(*rows, strict=True)
    return full[np.array(indices)], np.asarray(points,dtype=np.uint64)


def assemble(train_db, query_descriptors, neighbors):
    votes = defaultdict(list)
    for image in neighbors:
        references, points = triangulated(train_db, image)
        for query, reference, distance in descriptor_candidates(query_descriptors,references):
            votes[query,int(points[reference])].append(distance)
    rankings = sorted(votes,key=lambda k:(-len(votes[k]),min(votes[k]),*k))
    queries, points = set(), set()
    matches = []
    for q, point in rankings:
        if q not in queries and point not in points:
            queries.add(q)
            points.add(point)
            matches.append((q,point))
    return matches


def localize(camera, xy, xyz):
    if len(xy) < MIN_INLIERS:
        return None, dict(reason="insufficient_unique_matches", matches=len(xy))
    original = np.array(camera.params, copy=True)
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = MAX_ERROR
    options.ransac.random_seed = SEED
    refined = pycolmap.estimate_and_refine_absolute_pose(
        xy,xyz,camera,options,pycolmap.AbsolutePoseRefinementOptions())
    require(np.array_equal(original,camera.params),"Dev localization altered calibration")
    if refined is None:
        return None, dict(reason="pnp_failed", matches=len(xy))
    mask = np.asarray(refined["inlier_mask"],dtype=bool)
    require(mask.shape == (len(xy),) and int(mask.sum()) == refined["num_inliers"],"Invalid PnP mask")
    if not mask.any():
        return None, dict(reason="zero_inliers",matches=len(xy))
    pose = refined["cam_from_world"]
    transform = np.asarray(pose.matrix())
    coordinates = xyz[mask] @ transform[:,:3].T + transform[:,3]
    if np.any(coordinates[:,2] <= 0):
        return None, dict(reason="nonpositive_inlier_depth",matches=len(xy),inliers=int(mask.sum()))
    k = camera.params
    projection = coordinates[:,:2]/coordinates[:,2,None] * k[:2] + k[2:]
    errors = np.linalg.norm(xy[mask]-projection,axis=1)
    dimension = np.array([camera.width,camera.height])
    regions = np.clip(np.floor(4 * xy[mask] / dimension).astype(int),0,3)
    spread = np.ptp(xy[mask],axis=0)/dimension
    occupied = len(set(map(tuple,regions)))
    quality = dict(matches=len(xy), inliers=int(mask.sum()), inlier_ratio=float(mask.mean()),
                   median_error_px=float(np.median(errors)), p95_error_px=float(np.quantile(errors,.95)),
                   image_span=spread.tolist(), occupied_cells=occupied)
    valid = (quality["inliers"] >= MIN_INLIERS and quality["inlier_ratio"] >= MIN_INLIER_RATIO
             and quality["p95_error_px"] <= MAX_ERROR and occupied >= MIN_CELLS and np.min(spread) >= MIN_AXIS_SPAN)
    return pose if valid else None, quality


def extract_dev(stage, database, names, camera):
    opts = pycolmap.FeatureExtractionOptions()
    opts.num_threads = 3
    opts.use_gpu = False
    reader = pycolmap.ImageReaderOptions(camera_model="PINHOLE",
                                        camera_params=",".join(format(v,".17g") for v in camera.params))
    pycolmap.extract_features(str(database),str(stage),image_names=names,
                              camera_mode=pycolmap.CameraMode.SINGLE,camera_model="PINHOLE",
                              reader_options=reader,extraction_options=opts,device=pycolmap.Device.cpu)


def build(root, image_directory, metadata, receipt_path, wheel):
    require(pycolmap.__version__ == "3.13.0" and digest(wheel) == WHEEL_SHA, "Expected pinned CPU PyCOLMAP wheel")
    binary = Path(pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        require(sha256(archive.read("pycolmap/" + binary.name)).hexdigest() == digest(binary),
                "Imported PyCOLMAP binary differs from the pinned wheel")
    receipt, model, db = verify_bindings(root, metadata, receipt_path)
    pre_receipt = digest(receipt_path)
    train_names = sorted(r["name"] for r in metadata["views"] if r["role"] == "train")
    dev_names = sorted(r["name"] for r in metadata["views"] if r["role"] == "dev")
    require(len(train_names) == 255 and len(dev_names) == len(set(dev_names)) == 15, "Invalid frozen roles")
    recon = pycolmap.Reconstruction(str(model))
    by_name = {image.name:image for image in recon.images.values()}
    positions = {row["name"]:i for i,row in enumerate(metadata["views"])}
    poses, rejected = {}, {}
    with closing(open_db(db)) as train_db, TemporaryDirectory(prefix="phase326-room-dev-") as working:
        camera, map_audit = audit_geometry(recon,train_db,train_names,receipt["camera"])
        work = Path(working)
        stage, database = work/"dev", work/"dev.db"
        stage.mkdir()
        raw_shas = {}
        for name in dev_names:
            path = image_directory/name
            require(Path(name).name == name and path.is_file() and not path.is_symlink(),
                    "Invalid development image path")
            raw_shas[name] = digest(path)
            copy = stage/name
            shutil.copyfile(path,copy)
            require(digest(copy) == raw_shas[name],"Staged development bytes differ")
        extract_dev(stage,database,dev_names,camera)
        require(not database.with_name(database.name + "-wal").exists(), "Unclosed dev feature database")
        with closing(open_db(database)) as dev_db:
            entries = database_records(dev_db)
            require(set(entries) == set(dev_names),"Dev extraction read a foreign image")
            for name in dev_names:
                image_id, camera_id = entries[name]
                width,height = dev_db.execute("select width, height from cameras where camera_id=?",
                                              (camera_id,)).fetchone()
                require((width,height) == (camera.width,camera.height),"Dev decode and trained calibration differ")
                keypoints = table_array(dev_db,"keypoints",image_id,"<f4",{2,4,6})
                descriptors = table_array(dev_db,"descriptors",image_id,np.uint8,{128})
                require(len(keypoints) == len(descriptors),"Dev keypoints and descriptor counts differ")
                around = sorted(train_names,key=lambda n:(abs(positions[n]-positions[name]),n))[:NEIGHBORS]
                pairs = assemble(train_db,descriptors,[by_name[n] for n in around])
                xy = np.array([keypoints[q,:2] for q,_ in pairs],dtype=np.float64).reshape(-1,2)
                xyz = np.array([recon.points3D[point].xyz for _,point in pairs]).reshape(-1,3)
                pose, evidence = localize(camera,xy,xyz)
                common = dict(name=name, role="dev", sha256=raw_shas[name], image_size=[width,height],
                              model="PINHOLE", intrinsics=camera.params.tolist(), quality=evidence)
                if pose is None:
                    rejected[name] = common
                else:
                    quaternion = np.asarray(pose.rotation.quat)
                    if quaternion[3] < 0:
                        quaternion = -quaternion
                    poses[name] = {**common,"qvec": quaternion[[3,0,1,2]].tolist(),
                                   "tvec": np.asarray(pose.translation).tolist()}
    require(digest(receipt_path) == pre_receipt and digest(db) == receipt["database_sha256"]
            and all(digest(model/n) == h for n,h in receipt["model_files_sha256"].items()),
            "Frozen map or database changed during dev localization")
    return dict(phase=326,status="PASS" if len(poses)==15 and not rejected else "FAIL",
                phase325_manifest_sha256=SPLIT_SHA,map_receipt_sha256=pre_receipt,
                map_files_sha256=receipt["model_files_sha256"],database_sha256=receipt["database_sha256"],
                pycolmap=pycolmap.__version__,numpy=np.__version__,pycolmap_wheel_sha256=WHEEL_SHA,
                map_audit=map_audit,camera_coordinate_convention="COLMAP pixel corners; W2C qvec wxyz",
                dev_reads=len(dev_names),final_reads=0,legacy_pose_or_calibration_seed=False,
                calibration_refined=False,train_database_changed=False,
                thresholds=dict(temporal_neighbors=NEIGHBORS,lowe_ratio_squared=LOWE_RATIO_SQUARED,
                                max_error_px=MAX_ERROR,min_inliers=MIN_INLIERS,min_inlier_ratio=MIN_INLIER_RATIO,
                                min_cells=MIN_CELLS,min_axis_span=MIN_AXIS_SPAN,ransac_seed=SEED),
                poses=poses,rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work","images","manifest","wheel","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    require(digest(args.manifest) == SPLIT_SHA and not args.out.exists(),"Invalid manifest or output path")
    result = build(args.work,args.images,read(args.manifest),args.work/"receipt.json",args.wheel)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
